"""EchoFace 256 现代训练入口（264 方形裁剪 / 256 inner，328 同款损失配方）。

在 datasetsss_256_roi.py 的 256 管线基础上补齐现代训练栈：
  - 损失：L1 + 嘴部 ROI L1(4.0) + 相邻帧 delta(0.5/4.0) + VGG19 conv3_3 感知(0.01, ImageNet 归一化)
  - 基础设施：AMP + 梯度裁剪 + Adam + CosineAnnealingWarmRestarts + EMA + 完整 ckpt
  - 记录：CSV（loss/lr/epoch 耗时/显存峰值）+ summary.json

与 EchoFace 168 现代入口 (train.py) 保持一致的组件，分辨率 264/256。

用法：
  python train_328_modern.py --dataset_dir dataset/vid_xxx --save_dir checkpoint/vid_xxx_328 \
      --epochs 100 --batchsize 8 --lr 5e-4
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))            # echoface/
sys.path.insert(0, os.path.join(_HERE, "..", "models"))  # echoface/models/
sys.path.insert(0, os.path.join(_HERE, "..", "datasets"))  # echoface/datasets/

from train_syncnet_328 import SyncDisc, cosine_loss  # noqa: E402

from datasetsss_256_roi import (  # noqa: E402
    MouthRoi256Dataset,
    MouthRoiConfig,
    TemporalMouthRoi256Dataset,
    read_landmarks,
)
from unet_256 import Model  # noqa: E402

from improved_training import (  # noqa: E402
    ModelEMA,
    PerceptualLoss,
    EchoFaceLoss,
    backward_step,
    build_cosine_scheduler,
    build_optimizer,
    resume_if_any,
    save_full_checkpoint,
    temporal_delta_losses,
)


class ModelEMAWithBuffers(ModelEMA):
    """ModelEMA + BN buffer EMA。

    原版 ModelEMA 只更新参数，BN 的 running_mean/var 永远停留在初始化值，
    用 EMA 权重推理会得到糊掉的常量输出。这里把浮点 buffer 一并做 EMA，
    整型 buffer（num_batches_tracked）直接复制。
    """

    def update(self, model: nn.Module):
        super().update(model)
        with torch.no_grad():
            for eb, b in zip(self.ema_model.buffers(), model.buffers()):
                if eb.dtype.is_floating_point:
                    eb.mul_(self.decay).add_(b.detach().to(eb.dtype), alpha=1.0 - self.decay)
                else:
                    eb.copy_(b)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Train EchoFace 256 modern")
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batchsize", type=int, default=12)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--t_max", type=int, default=10)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--mouth_weight", type=float, default=4.0)
    p.add_argument("--temporal_weight", type=float, default=0.5)
    p.add_argument("--temporal_mouth_weight", type=float, default=4.0)
    p.add_argument("--perceptual_weight", type=float, default=0.01)
    p.add_argument("--mouth_gradient_weight", type=float, default=0.5,
                   help="嘴部一阶梯度 L1 权重（默认 0.5）")
    p.add_argument("--temporal_lowpass_kernel", type=int, default=5,
                   help="帧间 delta 前先做均值模糊的核大小（默认 5，1=关闭）")
    p.add_argument("--temporal_stride", type=int, default=1)
    p.add_argument("--close_boost", type=float, default=0.0,
                   help="闭口帧加权强度（0=关闭，1=闭口帧曝光×2）")
    p.add_argument("--sync_weight", type=float, default=0.0,
                   help="SyncNet 音画同步 BCE 权重（0=关闭，0.1=推荐）")
    p.add_argument("--syncnet_ckpt", type=str, default="",
                   help="冻结的 SyncNet 权重路径（--sync_weight>0 时必填）")
    p.add_argument("--sync_face_size", type=int, default=160,
                   help="喂给 SyncNet 的人脸边长，需与 SyncNet 训练时一致")
    p.add_argument("--gan_weight", type=float, default=0.0,
                   help="嘴部 PatchGAN 对抗权重（0=关闭，0.1=微调推荐）")
    p.add_argument("--gan_lr", type=float, default=1e-4)
    p.add_argument("--gan_base", type=int, default=32, help="判别器首层通道数")
    p.add_argument("--init_ckpt", type=str, default="",
                   help="只加载生成器权重做微调起点（不含优化器/EMA 状态）")
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--sample_every", type=int, default=10)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--reset_ema", action="store_true",
                   help="resume 时用当前权重重置 EMA（修复旧版 BN buffer 未同步问题）")
    return p.parse_args()


def _make_scaler():
    if not torch.cuda.is_available():
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except Exception:  # noqa: BLE001
        return torch.cuda.amp.GradScaler()


def _autocast(enabled: bool | None = None):
    use = torch.cuda.is_available() if enabled is None else (enabled and torch.cuda.is_available())
    try:
        return torch.amp.autocast("cuda", enabled=use)
    except Exception:  # noqa: BLE001
        return torch.cuda.amp.autocast(enabled=use)


def build_close_boost_sampler(dataset, dataset_dir: str, boost: float):
    """闭口帧加权采样（兼容跳过缺失关键点帧）。

    训练集里"闭合"状态样本偏少，且存在大量"音频安静但嘴半张"的换气帧，
    L1 会回归到条件中位数 → 静音时嘴合不上（实测生成 0.59 / 目标 0.45）。
    这里按嘴部开合比对闭口帧加权暴露，让模型见过足够多的"完全闭合"样本。

    注：按分位数分箱时各箱等频、逆频率权重恒为 1（实测已验证），
    故改用绝对开合比连续加权：r<=0.35 → 权重 1+boost，r>=0.55 → 权重 1。
    """
    n = len(dataset)
    if n == 0:
        return None
    lms_dir = os.path.join(dataset_dir, "landmarks")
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
          f"开合比 p10={np.percentile(r, 10):.3f} 中位={np.median(r):.3f} "
          f"权重=[{w.min():.2f},{w.max():.2f}] 均值={w.mean():.3f}")
    return WeightedRandomSampler(torch.DoubleTensor(w), num_samples=n, replacement=True)


def _to_img(t: torch.Tensor) -> np.ndarray:
    return (t.detach().cpu().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)


def sync_bce_loss(syncnet, faces: torch.Tensor, audio: torch.Tensor,
                  face_size: int) -> torch.Tensor:
    """音画同步 BCE：把生成帧缩到 SyncNet 训练分辨率后与音频特征做余弦判别。

    y=1（只推"更像真人同步对"），与 Wav2Lip 的同步项一致。
    """
    x = torch.nn.functional.interpolate(
        faces, size=(face_size, face_size), mode="bilinear", align_corners=False)
    a, v = syncnet(x, audio)
    y = torch.ones((a.shape[0], 1), device=a.device, dtype=a.dtype)
    return cosine_loss(a, v, y)


class MouthDisc(nn.Module):
    """嘴部 ROI PatchGAN 判别器（输入 3x128x128，输出 15x15 patch 真假）。

    L1 只能回归条件均值，嘴在静音时停在"半开"；对抗项负责把分布推离均值。
    """

    def __init__(self, base: int = 32):
        super().__init__()

        def blk(cin, cout, norm=True):
            layers = [nn.Conv2d(cin, cout, 4, 2, 1)]
            if norm:
                layers.append(nn.InstanceNorm2d(cout, affine=True))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *blk(3, base, norm=False),
            *blk(base, base * 2),
            *blk(base * 2, base * 4),
            nn.Conv2d(base * 4, 1, 4, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def mouth_roi(img: torch.Tensor, masks: torch.Tensor, size: int = 128,
              expand: float = 0.3) -> torch.Tensor:
    """按 batch 内嘴部 mask 的并集框裁 ROI 并缩放到 size（真假样本同框）。"""
    m = masks.amax(dim=0)[0] > 0.5
    ys, xs = torch.nonzero(m, as_tuple=True)
    if ys.numel() == 0:
        return F.interpolate(img, size=(size, size), mode="bilinear", align_corners=False)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    py, px = int((y1 - y0) * expand), int((x1 - x0) * expand)
    y0, y1 = max(0, y0 - py), min(img.shape[-2], y1 + py)
    x0, x1 = max(0, x0 - px), min(img.shape[-1], x1 + px)
    crop = img[:, :, y0:y1, x0:x1]
    return F.interpolate(crop, size=(size, size), mode="bilinear", align_corners=False)


def train_one_epoch(net, loader, optimizer, scaler, pixel_criterion, perceptual_loss,
                    loss_fn, device, desc, temporal_weight, temporal_mouth_weight,
                    grad_clip, ema, syncnet=None, sync_weight=0.0,
                    sync_face_size=160, disc=None, disc_optimizer=None,
                    gan_weight=0.0, gan_size=128, temporal_lowpass=1) -> tuple[float, dict[str, float]]:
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

                loss_temporal, loss_temporal_mouth = temporal_delta_losses(
                    preds, labels, mouth_masks, pixel_criterion,
                    lowpass_kernel=temporal_lowpass)

                flat_labels = labels.reshape(b * pair, *labels.shape[2:])
                flat_masks = mouth_masks.reshape(b * pair, *mouth_masks.shape[2:])
                extra = {"temp": (loss_temporal, temporal_weight),
                         "temp_mouth": (loss_temporal_mouth, temporal_mouth_weight)}
                if syncnet is not None and sync_weight > 0:
                    # BCE 在 autocast 下不安全，单独关掉 autocast 用 fp32 计算
                    with _autocast(enabled=False):
                        extra["sync"] = (
                            sync_bce_loss(syncnet, flat_preds.float(), flat_audio.float(),
                                          sync_face_size),
                            sync_weight)
                loss, parts = loss_fn(
                    flat_preds, flat_labels,
                    mouth_masks=flat_masks,
                    perceptual_loss=perceptual_loss,
                    extra=extra,
                )

                g_adv = None
                d_loss = None
                if disc is not None and gan_weight > 0:
                    real = mouth_roi(flat_labels, flat_masks, gan_size)
                    fake = mouth_roi(flat_preds.float(), flat_masks, gan_size)
                    with _autocast(enabled=False):
                        d_real, d_fake = disc(real), disc(fake.detach())
                        d_loss = (F.relu(1.0 - d_real).mean()
                                  + F.relu(1.0 + d_fake).mean())
                    disc_optimizer.zero_grad(set_to_none=True)
                    d_loss.backward()
                    nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                    disc_optimizer.step()
                    # 生成器这一步不让梯度落进判别器参数
                    for q in disc.parameters():
                        q.requires_grad_(False)
                    with _autocast(enabled=False):
                        g_adv = -disc(fake).mean()
                    for q in disc.parameters():
                        q.requires_grad_(True)
                    loss = loss + gan_weight * g_adv
                    parts["g_adv"] = float(g_adv.detach().cpu())
                    parts["d_loss"] = float(d_loss.detach().cpu())
                    parts["total"] = float(loss.detach().cpu())

            backward_step(loss, optimizer, scaler, net, grad_clip)
            if ema is not None:
                ema.update(net)

            total += parts["total"]
            for k, v in parts.items():
                part_totals[k] = part_totals.get(k, 0.0) + v
            n += 1
            postfix = {"loss": f"{parts['total']:.4f}", "pixel": f"{parts['pixel']:.4f}",
                       "mouth": f"{parts.get('mouth', 0):.4f}",
                       "temp": f"{parts['temp']:.4f}",
                       "temp_m": f"{parts['temp_mouth']:.4f}"}
            if "sync" in parts:
                postfix["sync"] = f"{parts['sync']:.4f}"
            if g_adv is not None:
                postfix["D(fake)"] = f"{-float(g_adv.detach()):+.3f}"
                postfix["d_loss"] = f"{float(d_loss.detach()):.3f}"
            p.set_postfix(postfix)
            p.update(b)
    avg_parts = {k: v / max(n, 1) for k, v in part_totals.items()}
    return total / max(n, 1), avg_parts


def dump_sample(net, dataset: MouthRoi256Dataset, save_dir: str, epoch: int, device):
    if len(dataset) == 0:
        return
    net.eval()
    idx = random.randint(0, len(dataset) - 1)
    imgs, labels, audio, _ = dataset[idx]
    with torch.no_grad():
        pred = net(imgs[None].to(device), audio[None].to(device))[0]
    panels = [_to_img(pred), _to_img(labels)]
    cv2.imwrite(os.path.join(save_dir, f"epoch_{epoch}_pred_real.jpg"),
                np.concatenate(panels, axis=1))


def main():
    args = parse_args()
    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"[cfg] {vars(args)}")

    dataset = TemporalMouthRoi256Dataset(
        args.dataset_dir, "wav2lip",
        mouth_config=MouthRoiConfig(), temporal_stride=args.temporal_stride)
    if len(dataset) == 0:
        raise RuntimeError(f"数据集无可用相邻帧对（请检查 frames/landmarks/audio）：{args.dataset_dir}")
    drop_last = len(dataset) >= args.batchsize
    if not drop_last:
        print(f"[warn] 样本对数 ({len(dataset)}) 小于 batchsize ({args.batchsize})，已自动关闭 drop_last")
    sampler = None
    if args.close_boost > 0:
        sampler = build_close_boost_sampler(dataset, args.dataset_dir, args.close_boost)
    loader = DataLoader(
        dataset, batch_size=args.batchsize, shuffle=sampler is None, sampler=sampler,
        drop_last=drop_last, num_workers=args.num_workers, pin_memory=has_cuda,
        persistent_workers=args.num_workers > 0,
    )
    sample_ds = MouthRoi256Dataset(args.dataset_dir, "wav2lip")
    print(f"[data] {len(dataset)} pairs, {len(sample_ds)} frames")

    net = Model(6, mode="wav2lip").to(device)
    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        net.load_state_dict(sd)
        print(f"[init] generator <- {args.init_ckpt}")
    optimizer = build_optimizer(net.parameters(), args.lr, "adam", 0.0)
    scaler = _make_scaler()
    scheduler = build_cosine_scheduler(optimizer, args.lr, args.t_max)
    ema = ModelEMAWithBuffers(net, args.ema_decay) if args.ema_decay > 0 else None

    pixel_criterion = nn.L1Loss()
    perceptual_loss = PerceptualLoss(nn.MSELoss(), device=device, input_bgr=True)
    loss_fn = EchoFaceLoss(mouth_weight=args.mouth_weight,
                              perceptual_weight=args.perceptual_weight,
                              mouth_gradient_weight=args.mouth_gradient_weight)

    syncnet = None
    if args.sync_weight > 0:
        if not args.syncnet_ckpt or not os.path.exists(args.syncnet_ckpt):
            raise ValueError("--sync_weight>0 需要有效的 --syncnet_ckpt")
        syncnet = SyncDisc().to(device)
        syncnet.load_state_dict(
            torch.load(args.syncnet_ckpt, map_location=device, weights_only=False))
        syncnet.eval()
        for q in syncnet.parameters():
            q.requires_grad_(False)
        print(f"[sync] frozen SyncNet <- {args.syncnet_ckpt} "
              f"weight={args.sync_weight} face={args.sync_face_size}")

    disc, disc_optimizer = None, None
    if args.gan_weight > 0:
        disc = MouthDisc(args.gan_base).to(device)
        disc_optimizer = torch.optim.Adam(disc.parameters(), lr=args.gan_lr,
                                          betas=(0.5, 0.999))
        print(f"[gan] MouthDisc base={args.gan_base} weight={args.gan_weight} "
              f"lr={args.gan_lr}")

    start_epoch = resume_if_any(args.resume, net, optimizer, scaler, scheduler,
                                None if args.reset_ema else ema, device)
    if args.reset_ema and ema is not None:
        # 用当前权重整体重置 EMA（含 BN buffer），避免沿用旧版只 EMA 参数的损坏 EMA
        for ep, p in zip(ema.ema_model.parameters(), net.parameters()):
            ep.data.copy_(p.data)
        for eb, b in zip(ema.ema_model.buffers(), net.buffers()):
            eb.copy_(b)
        print("[ema] reset from current model weights (incl. buffers)")

    csv_path = os.path.join(args.save_dir, "train_log.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("epoch,loss,pixel,mouth,mouth_grad,percep,temp,temp_mouth,"
                    "lr,epoch_time_s,max_alloc_MB,max_reserved_MB\n")

    t_start = time.time()
    peak_alloc, peak_reserved = 0.0, 0.0
    epoch_times = []
    parts_avg: dict[str, float] = {}
    avg_loss = 0.0

    for epoch in range(start_epoch, args.epochs):
        t_epoch = time.time()
        lr_now = optimizer.param_groups[0]["lr"]
        if has_cuda:
            torch.cuda.reset_peak_memory_stats()
        avg_loss, parts_avg = train_one_epoch(
            net, loader, optimizer, scaler, pixel_criterion, perceptual_loss, loss_fn,
            device, f"Epoch {epoch + 1}/{args.epochs}",
            args.temporal_weight, args.temporal_mouth_weight, args.grad_clip, ema,
            syncnet=syncnet, sync_weight=args.sync_weight,
            sync_face_size=args.sync_face_size,
            disc=disc, disc_optimizer=disc_optimizer, gan_weight=args.gan_weight,
            temporal_lowpass=args.temporal_lowpass_kernel)
        scheduler.step()

        epoch_s = time.time() - t_epoch
        epoch_times.append(round(epoch_s, 2))
        alloc = reserved = 0.0
        if has_cuda:
            alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
            reserved = torch.cuda.max_memory_reserved() / 1024 ** 2
            peak_alloc = max(peak_alloc, alloc)
            peak_reserved = max(peak_reserved, reserved)

        with open(csv_path, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{avg_loss:.6f},{parts_avg.get('pixel', 0.0):.6f},"
                    f"{parts_avg.get('mouth', 0.0):.6f},{parts_avg.get('mouth_grad', 0.0):.6f},"
                    f"{parts_avg.get('percep', 0.0):.4f},{parts_avg.get('temp', 0.0):.6f},"
                    f"{parts_avg.get('temp_mouth', 0.0):.6f},{lr_now:.2e},{epoch_s:.2f},"
                    f"{alloc:.1f},{reserved:.1f}\n")

        is_save = (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1
        if is_save:
            save_full_checkpoint(os.path.join(args.save_dir, f"{epoch}.pth"),
                                 net, optimizer, scaler, scheduler, ema, epoch)
            save_full_checkpoint(os.path.join(args.save_dir, "last.pth"),
                                 net, optimizer, scaler, scheduler, ema, epoch)
            if ema is not None:
                torch.save(ema.state_dict(), os.path.join(args.save_dir, "last_ema.pth"))

        if args.sample_every > 0 and ((epoch + 1) % args.sample_every == 0
                                      or epoch == args.epochs - 1):
            dump_sample(net, sample_ds, args.save_dir, epoch, device)

        print(f"[epoch {epoch}] loss={avg_loss:.5f} lr={lr_now:.2e} "
              f"time={epoch_s:.1f}s alloc={alloc:.0f}MB reserved={reserved:.0f}MB")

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
        "variant": "256",
        "recipe": "256_modern_roi",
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
        "final_parts": ({k: round(v, 6) for k, v in parts_avg.items()}
                        if epoch_times else None),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[done] {summary}")


if __name__ == "__main__":
    main()
