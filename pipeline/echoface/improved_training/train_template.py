"""EchoFace 现代训练基础设施。

组件:
- ModelEMA              指数移动平均 (推理用 ema_model, 训练用原 model)
- save_full_checkpoint  完整状态 ckpt (model/optimizer/scaler/scheduler/ema/epoch)
- resume_if_any         完整状态断点续训
- TrainingLogger        CSV 训练日志
- build_optimizer       Adam (默认) / AdamW (opt-in) + weight_decay
- build_cosine_scheduler CosineAnnealingWarmRestarts (T_0=10, T_mult=2, eta_min=lr*1%)
- backward_step         AMP + grad_clip 的反向步 (scaler.unscale_ → clip → step → update)

学习率调度使用 CosineAnnealingWarmRestarts（按 epoch step），原版固定 LR 的
train_328.py 仍保留作 baseline；本组件供现代训练入口使用。
"""

from __future__ import annotations

import copy
import csv
import os

import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts


class ModelEMA:
    """指数移动平均模型。推理用 ema_model,训练仍用原始 model。"""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    def update(self, model: nn.Module):
        with torch.no_grad():
            for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
                ema_p.mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)

    def state_dict(self) -> dict:
        return self.ema_model.state_dict()

    def load_state_dict(self, sd: dict):
        self.ema_model.load_state_dict(sd)


def save_full_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    scheduler,
    ema: ModelEMA | None,
    epoch: int,
):
    ckpt = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    if scheduler is not None:
        ckpt["scheduler"] = scheduler.state_dict()
    if ema is not None:
        ckpt["ema"] = ema.state_dict()
    torch.save(ckpt, path)


def resume_if_any(
    resume_path: str,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    scheduler,
    ema: ModelEMA | None,
    device: torch.device,
) -> int:
    """返回起始 epoch。空路径表示从头训练。支持完整 ckpt 与纯 state_dict（如 last_ema.pth）。"""
    if not resume_path:
        return 0
    if not os.path.isfile(resume_path):
        raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
    ckpt = torch.load(resume_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        if scheduler is not None and "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if ema is not None and "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"[resume] loaded full ckpt from {resume_path}, start_epoch={start_epoch}")
        return start_epoch

    # 纯 state_dict（例如 last_ema.pth 或旧权重）
    state = ckpt["ema"] if isinstance(ckpt, dict) and "ema" in ckpt else ckpt
    model.load_state_dict(state)
    if ema is not None:
        ema.load_state_dict(model.state_dict())
    print(f"[resume] loaded raw weights from {resume_path}, start_epoch=0")
    return 0


class TrainingLogger:
    """简易 CSV 训练日志 (epoch, loss, lr)。"""

    def __init__(self, save_dir: str):
        self.csv_path = os.path.join(save_dir, "training_log.csv")
        self._write_header()

    def _write_header(self):
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["epoch", "loss", "lr"])

    def log(self, epoch: int, loss: float, lr: float):
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, f"{loss:.6f}", f"{lr:.2e}"])


def build_optimizer(
    params,
    lr: float,
    optim_name: str = "adam",
    weight_decay: float = 0.0,
) -> optim.Optimizer:
    """默认 Adam (对齐现有所有脚本); 'adamw' 为 opt-in。

    ⚠️ memory 偏好原版 Adam + 固定 LR。AdamW/weight_decay 为可选,默认关闭。
    注意: 参数名用 optim_name 以免遮蔽 torch.optim 模块。
    """
    if optim_name == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if optim_name == "adam":
        return optim.Adam(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optim: {optim_name}. Expected 'adam' or 'adamw'.")


def build_cosine_scheduler(
    optimizer: optim.Optimizer,
    lr: float,
    t_max: int = 10,
    t_mult: int = 2,
) -> CosineAnnealingWarmRestarts:
    """CosineAnnealingWarmRestarts, per-epoch step (不在 per-batch step)。"""
    return CosineAnnealingWarmRestarts(optimizer, T_0=t_max, T_mult=t_mult, eta_min=lr * 0.01)


def backward_step(
    loss: torch.Tensor,
    optimizer: optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    net: nn.Module,
    grad_clip: float,
):
    """AMP 反向 + 梯度裁剪 + optimizer step。

    scaler.unscale_ 必须在 clip 之前,以便 clip 看到真实梯度幅度。
    支持 CPU 模式 (scaler=None) 降级到普通反向。
    """
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
        optimizer.step()
