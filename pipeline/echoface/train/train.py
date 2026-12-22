"""UNet 168 训练入口（损失配方已与 328 现代线同步）。

配方（与 `train_328_modern.py` 对齐）：
  total = L1(pixel) + 4.0*嘴部 ROI L1 + 4.0*嘴部时序 delta
        + 0.5*全帧时序 delta + 0.5*嘴部一阶梯度
        + 0.01*VGG19(conv3_3) 感知
  基础设施：AMP + 梯度裁剪 + Adam + CosineAnnealingWarmRestarts
            + EMA(含 BN buffer) + 完整 ckpt + CSV 分项指标

与旧版 168 训练的区别：
1. 数据集改为 `TemporalMouthRoi168Dataset`：返回相邻帧对 + 嘴部 mask
2. 损失从 `L1 + 感知` 升级为 328 同款分项损失
3. `training_log.csv` 扩展为 12 列（loss/pixel/mouth/mouth_grad/percep/
   temp/temp_mouth/lr/epoch_time/max_alloc/max_reserved），工作台可直接绘图
4. 采样图改为「预测 | 真值」拼图，文件名 `epoch_N_pred_real.jpg`

兼容性：旧 checkpoint 可直接 `--resume`；旧 3 列 CSV 会自动改名保留。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

# ── sys.path 注入 ──
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))             # echoface/ (face_utils + improved_training)
sys.path.insert(0, os.path.join(_HERE, "..", "models"))   # echoface/models/ (unet)
sys.path.insert(0, os.path.join(_HERE, "..", "datasets"))  # echoface/datasets/ (datasetsss_168_roi)

from datasetsss_168_roi import (  # noqa: E402
    MouthRoi168Dataset,
    TemporalMouthRoi168Dataset,
    read_landmarks,
)
from unet import Model  # noqa: E402

from improved_training import (  # noqa: E402
    ModelEMA,
    MultiLayerPerceptualLoss,
    PerceptualLoss,
    EchoFaceLoss,
    backward_step,
    resume_if_any,
    save_full_checkpoint,
    temporal_delta_losses,
)

CSV_HEADER = [
    "epoch", "loss", "pixel", "mouth", "mouth_grad", "percep",
    "temp", "temp_mouth", "lr", "epoch_time_s", "max_alloc_MB", "max_reserved_MB",
]


class ModelEMAWithBuffers(ModelEMA):
    """EMA 同时平滑 BN running_mean/var；否则 EMA 权重推理会糊成常量。"""

    def update(self, model: nn.Module):
        super().update(model)
        with torch.no_grad():
            for eb, b in zip(self.ema_model.buffers(), model.buffers()):
                if eb.dtype.is_floating_point:
                    eb.mul_(self.decay).add_(b.detach().to(eb.dtype),
                                             alpha=1.0 - self.decay)
                else:
                    eb.copy_(b)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train EchoFace 168-pipeline (328-synced loss recipe)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--asr", type=str, default="wav2lip",
                        choices=["wenet", "hubert", "duix_bnf", "wav2lip"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batchsize", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--t_max", type=int, default=10,
                        help="CosineAnnealingWarmRestarts T_0")
    parser.add_argument("--mouth_weight", type=float, default=4.0,
                        help="嘴部 ROI L1 权重（0=关闭）")
    parser.add_argument("--temporal_weight", type=float, default=0.5,
                        help="全帧相邻帧 delta 权重")
    parser.add_argument("--temporal_mouth_weight", type=float, default=4.0,
                        help="嘴部相邻帧 delta 权重")
    parser.add_argument("--mouth_gradient_weight", type=float, default=0.5,
                        help="嘴部一阶梯度 L1 权重")
    parser.add_argument("--temporal_lowpass_kernel", type=int, default=5,
                        help="帧间 delta 前均值模糊核（1=关闭）")
    parser.add_argument("--temporal_stride", type=int, default=1,
                        help="相邻帧对间隔（1=严格相邻）")
    parser.add_argument("--close_boost", type=float, default=0.0,
                        help="闭口帧加权强度（0=关闭，1=闭口帧权重最高×2）")
    parser.add_argument("--perceptual_weight", type=float, default=0.01,
                        help="VGG19 感知损失权重（0=关闭）")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--sample_every", type=int, default=1,
                        help="采样预览输出间隔（epoch；0=关闭，需搭配 --see_res）")
    parser.add_argument("--ema_decay", type=float, default=0.999,
                        help="EMA decay；0=关闭")
    parser.add_argument("--optim", type=str, default="adam", choices=["adam", "adamw"])
    parser.add_argument("--weight_decay", type=float, default=0.0,
                        help="仅 --optim adamw 时生效")
    parser.add_argument("--multilayer_perceptual", action="store_true",
                        help="opt-in 多层感知损失（可能发散，默认关）")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--see_res", action="store_true",
                        help="每个 epoch 输出一张预测/真值采样图")
    parser.add_argument("--see_res_dir", type=str, default="./train_tmp_img")
    return parser.parse_args()


def _make_scaler():
    if not torch.cuda.is_available():
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except Exception:  # noqa: BLE001
        return torch.cuda.amp.GradScaler()


def _autocast():
    try:
        return torch.amp.autocast("cuda", enabled=torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return torch.cuda.amp.autocast(enabled=torch.cuda.is_available())


def build_close_boost_sampler(dataset, boost: float):
    """按嘴部开合比对闭口帧加权（与 328 配方一致，兼容跳过缺失关键点帧）。"""
    n = len(dataset)
    if n == 0:
        return None
    lms_dir = os.path.join(dataset.dataset_dir, "landmarks")
    ratios: dict[int, float] = {}

    def ratio_of(frame_idx: int) -> float:
        if frame_idx not in ratios:
            m = read_landmarks(os.path.join(lms_dir, f"{frame_idx}.lms"))[90:110]
            ratios[frame_idx] = float(
                (m[:, 1].max() - m[:, 1].min()) / max(m[:, 0].max() - m[:, 0].min(), 1e-6)
            )
        return ratios[frame_idx]

    if hasattr(dataset, "valid_pairs"):
        r = np.array([0.5 * (ratio_of(i0) + ratio_of(i1)) for i0, i1 in dataset.valid_pairs],
                     dtype=np.float32)
    else:
        r = np.array([ratio_of(i) for i in dataset.valid_indices], dtype=np.float32)
    w = 1.0 + boost * np.clip((0.55 - r) / 0.20, 0.0, 1.0)
    closed = (r <= 0.35).mean()
    print(f"[sampler] close_boost={boost} 闭口占比(r<=0.35)={closed:.3f} "
          f"开合比中位={np.median(r):.3f} 权重=[{w.min():.2f},{w.max():.2f}]")
    return WeightedRandomSampler(torch.DoubleTensor(w), num_samples=n, replacement=True)


def train_one_epoch(
    net: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    scaler,
    loss_fn: EchoFaceLoss,
    perceptual_loss,
    pixel_criterion: nn.Module,
    device: torch.device,
    desc: str,
    temporal_weight: float,
    temporal_mouth_weight: float,
    temporal_lowpass: int,
    grad_clip: float,
    ema,
) -> tuple[float, dict[str, float]]:
    net.train()
    total, n = 0.0, 0
    part_totals: dict[str, float] = {}
    with tqdm(total=len(loader.dataset), desc=desc, unit="pair") as p:
        for imgs, labels, audio, mouth_masks in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            audio = audio.to(device, non_blocking=True)
            mouth_masks = mouth_masks.to(device, non_blocking=True)

            b, pair = imgs.shape[:2]
            flat_imgs = imgs.reshape(b * pair, *imgs.shape[2:])
            flat_audio = audio.reshape(b * pair, *audio.shape[2:])

            optimizer.zero_grad(set_to_none=True)
            with _autocast():
                flat_preds = net(flat_imgs, flat_audio)
                preds = flat_preds.reshape(b, pair, *flat_preds.shape[1:])

                loss_temp, loss_temp_mouth = temporal_delta_losses(
                    preds, labels, mouth_masks, pixel_criterion,
                    lowpass_kernel=temporal_lowpass)

                flat_labels = labels.reshape(b * pair, *labels.shape[2:])
                flat_masks = mouth_masks.reshape(b * pair, *mouth_masks.shape[2:])
                extra = {
                    "temp": (loss_temp, temporal_weight),
                    "temp_mouth": (loss_temp_mouth, temporal_mouth_weight),
                }
                loss, parts = loss_fn(
                    flat_preds, flat_labels,
                    mouth_masks=flat_masks,
                    perceptual_loss=perceptual_loss,
                    extra=extra,
                )

            backward_step(loss, optimizer, scaler, net, grad_clip)
            if ema is not None:
                ema.update(net)

            total += parts["total"]
            for k, v in parts.items():
                part_totals[k] = part_totals.get(k, 0.0) + v
            n += 1
            postfix = {
                "loss": f"{parts['total']:.4f}",
                "pixel": f"{parts['pixel']:.4f}",
                "mouth": f"{parts.get('mouth', 0):.4f}",
                "temp": f"{parts['temp']:.4f}",
            }
            p.set_postfix(postfix)
            p.update(b)
    return total / max(n, 1), {k: v / max(n, 1) for k, v in part_totals.items()}


def dump_sample(net: nn.Module, dataset, save_dir: str, epoch: int,
                device: torch.device):
    if len(dataset) == 0:
        return
    net.eval()
    idx = random.randint(0, len(dataset) - 1)
    imgs, labels, audio, _masks = dataset[idx]
    if imgs.dim() == 4:  # 时序数据集单样本 [2, 6, H, W]: 取第一帧
        imgs, labels, audio = imgs[0], labels[0], audio[0]
    with torch.no_grad():
        pred = net(imgs[None].to(device), audio[None].to(device))[0]
    pred_img = (pred.float().cpu().numpy().transpose(1, 2, 0)
                * 255).clip(0, 255).astype(np.uint8)
    real_img = (labels.cpu().numpy().transpose(1, 2, 0)
                * 255).clip(0, 255).astype(np.uint8)
    os.makedirs(save_dir, exist_ok=True)
    cv2.imwrite(os.path.join(save_dir, f"epoch_{epoch}_pred_real.jpg"),
                np.concatenate([pred_img, real_img], axis=1))


def _prepare_csv(save_dir: str) -> str:
    path = os.path.join(save_dir, "training_log.csv")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
        except Exception:  # noqa: BLE001
            header = []
        if header and header != CSV_HEADER:
            legacy = os.path.join(save_dir, "training_log_legacy.csv")
            os.replace(path, legacy)
            print(f"[log] 旧 CSV 已保留为 {legacy}")
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADER)
    return path


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device={device} recipe=328-synced")

    os.makedirs(args.save_dir, exist_ok=True)
    if args.see_res:
        os.makedirs(args.see_res_dir, exist_ok=True)

    # Dataset + DataLoader
    has_cuda = torch.cuda.is_available()
    dataset = TemporalMouthRoi168Dataset(
        args.dataset_dir, args.asr, temporal_stride=args.temporal_stride)
    if len(dataset) == 0:
        raise RuntimeError(f"数据集无可用相邻帧对（请检查 frames/landmarks/audio）：{args.dataset_dir}")
    drop_last = len(dataset) >= args.batchsize
    if not drop_last:
        print(f"[warn] 样本对数 ({len(dataset)}) 小于 batchsize ({args.batchsize})，已自动关闭 drop_last")
    sampler = None
    if args.close_boost > 0:
        sampler = build_close_boost_sampler(dataset, args.close_boost)
    loader = DataLoader(
        dataset, batch_size=args.batchsize,
        shuffle=sampler is None, sampler=sampler,
        drop_last=drop_last, num_workers=args.num_workers, pin_memory=has_cuda,
        persistent_workers=args.num_workers > 0,
    )
    sample_ds = MouthRoi168Dataset(args.dataset_dir, args.asr)
    print(f"[data] {len(dataset)} pairs · {len(sample_ds)} frames · "
          f"stride={args.temporal_stride}")

    # Model / optimizer / AMP
    net = Model(6, args.asr).to(device)
    if args.optim == "adamw":
        optimizer = optim.AdamW(net.parameters(), lr=args.lr,
                                weight_decay=args.weight_decay)
    else:
        optimizer = optim.Adam(net.parameters(), lr=args.lr)
    scaler = _make_scaler()

    pixel_criterion = nn.L1Loss()
    if args.multilayer_perceptual:
        perceptual_loss = MultiLayerPerceptualLoss(
            nn.MSELoss(), device=device, input_bgr=True)
        print("[WARN] multilayer_perceptual 启用 — 改感知层可能发散, 请监控 loss")
    else:
        perceptual_loss = PerceptualLoss(nn.MSELoss(), device=device, input_bgr=True)
    loss_fn = EchoFaceLoss(
        mouth_weight=args.mouth_weight,
        perceptual_weight=args.perceptual_weight,
        mouth_gradient_weight=args.mouth_gradient_weight,
    )

    scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=args.t_max, T_mult=2, eta_min=args.lr * 0.01)
    ema = ModelEMAWithBuffers(net, args.ema_decay) if args.ema_decay > 0 else None

    start_epoch = resume_if_any(
        args.resume, net, optimizer, scaler, scheduler, ema, device)

    csv_path = _prepare_csv(args.save_dir)
    t_start = time.time()
    peak_alloc = peak_reserved = 0.0
    epoch_times: list[float] = []
    parts_avg: dict[str, float] = {}
    avg_loss = 0.0
    has_cuda = torch.cuda.is_available()

    for epoch in range(start_epoch, args.epochs):
        t_epoch = time.time()
        lr_now = optimizer.param_groups[0]["lr"]
        if has_cuda:
            torch.cuda.reset_peak_memory_stats()
        avg_loss, parts_avg = train_one_epoch(
            net, loader, optimizer, scaler, loss_fn, perceptual_loss,
            pixel_criterion, device, f"Epoch {epoch + 1}/{args.epochs}",
            args.temporal_weight, args.temporal_mouth_weight,
            args.temporal_lowpass_kernel, args.grad_clip, ema,
        )
        scheduler.step()

        epoch_s = time.time() - t_epoch
        epoch_times.append(epoch_s)
        alloc = reserved = 0.0
        if has_cuda:
            alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
            reserved = torch.cuda.max_memory_reserved() / 1024 ** 2
            peak_alloc = max(peak_alloc, alloc)
            peak_reserved = max(peak_reserved, reserved)

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, f"{avg_loss:.6f}",
                f"{parts_avg.get('pixel', 0):.6f}",
                f"{parts_avg.get('mouth', 0):.6f}",
                f"{parts_avg.get('mouth_grad', 0):.6f}",
                f"{parts_avg.get('percep', 0):.4f}",
                f"{parts_avg.get('temp', 0):.6f}",
                f"{parts_avg.get('temp_mouth', 0):.6f}",
                f"{lr_now:.2e}", f"{epoch_s:.2f}",
                f"{alloc:.1f}", f"{reserved:.1f}",
            ])
        print(f"[epoch {epoch}] loss={avg_loss:.5f} lr={lr_now:.2e} "
              f"time={epoch_s:.1f}s alloc={alloc:.0f}MB", flush=True)

        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            save_full_checkpoint(os.path.join(args.save_dir, f"{epoch}.pth"),
                                 net, optimizer, scaler, scheduler, ema, epoch)
            save_full_checkpoint(os.path.join(args.save_dir, "last.pth"),
                                 net, optimizer, scaler, scheduler, ema, epoch)
            if ema is not None:
                torch.save(ema.state_dict(),
                           os.path.join(args.save_dir, "last_ema.pth"))
        if args.see_res and args.sample_every > 0 and (
                (epoch + 1) % args.sample_every == 0 or epoch == args.epochs - 1):
            dump_sample(net, sample_ds, args.see_res_dir, epoch, device)

    total_s = time.time() - t_start
    summary_path = os.path.join(args.save_dir, "train_summary.json")
    prev_total_s = 0.0
    if start_epoch > 0 and os.path.isfile(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                prev_total_s = float(json.load(f).get("total_train_s", 0) or 0)
        except Exception:  # noqa: BLE001
            prev_total_s = 0.0
    total_all_s = prev_total_s + total_s
    epochs_all = start_epoch + len(epoch_times)
    median_epoch_s = float(np.median(epoch_times)) if epoch_times else 0.0
    n_pairs = len(loader.dataset) if 'loader' in locals() else 0
    summary = {
        "dataset": args.dataset_dir,
        "save_dir": args.save_dir,
        "variant": "168",
        "recipe": "328_synced",
        "resumed_from": args.resume or "",
        "config": vars(args),
        "total_train_s": round(total_all_s, 1),
        "total_train_min": round(total_all_s / 60, 1),
        "epochs_done": epochs_all,
        "mean_epoch_s": round(float(total_all_s / epochs_all), 2) if epochs_all else 0,
        "median_epoch_s": round(median_epoch_s, 2),
        "pairs_per_s": round(n_pairs / median_epoch_s, 2) if median_epoch_s else 0,
        "img_per_s": round(2 * n_pairs / median_epoch_s, 2) if median_epoch_s else 0,
        "peak_alloc_MB": round(peak_alloc, 1),
        "peak_reserved_MB": round(peak_reserved, 1),
        "final_loss": round(avg_loss, 6) if epoch_times else None,
        "final_parts": {k: round(v, 6) for k, v in parts_avg.items()},
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[done] {summary}")


if __name__ == "__main__":
    main()
