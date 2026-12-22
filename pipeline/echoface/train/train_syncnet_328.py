"""为 EchoFace 328 管线训练音画同步判别器 (SyncDisc)。

为什么不直接用现成的基于 Hubert 特征的 SyncNet：
  它的 audio_encoder 按 hubert 的 (32,32,32) 训练，而本管线音频是 wav2lip512
  的 (32,16,16)，特征域完全不同，直接套用得到的 embedding 无意义。

为什么不用 SyncNet_color 的 audio_encoder：
  本管线音频 (32,16,16) 的内存布局其实是 16 帧 x 512 维（wav2lip 音频编码器
  输出），reshape 成 (32,16,16) 后"空间轴"是 embedding 维度、不是时间。
  原版 audio_encoder 的 3x3 卷积会跨无关的 embedding 维度混合，实测 60 epoch
  仍停在 ln2=0.693（完全学不动）。因此这里把音频按真实结构还原成
  (B,16,512) 走 Conv1d 时间卷积；人脸分支保留 SyncNet 的 face_encoder
  (160x160 -> 512)。

训练目标：
  正样本 人脸 + 对齐音频      y=1
  负样本 人脸 + 随机错位音频  y=0 (p=0.5)
  损失   BCE(cos(a, v), y)
  只加正样本在小数据上会塌成 cos≈1（零梯度），只加负样本会塌成 cos≈0，
  必须正负混合。

用法：
  python train_syncnet_328.py \
      --dataset_dirs dataset/vid_45f0,dataset/vid_5fd1 \
      --save_dir checkpoint/syncnet_328 --epochs 30
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, ".."),
           os.path.join(_HERE, "..", "datasets"),
           os.path.join(_HERE, "..", "models")):
    if _p not in sys.path:
        sys.path.append(_p)

from datasetsss_328_roi import MouthRoi328Dataset  # noqa: E402
from syncnet_328 import SyncNet_color  # noqa: E402

FACE_SIZE = 160
AUDIO_FRAMES = 16
AUDIO_DIM = 512
NEG_MIN_GAP = 12  # 负样本音频至少错位 12 帧 (约 0.5s @25fps)

logloss = nn.BCELoss()


class SyncDisc(nn.Module):
    """人脸分支复用 SyncNet face_encoder，音频分支按 (帧, 维度) 结构做时间卷积。"""

    def __init__(self):
        super().__init__()
        self.face_encoder = SyncNet_color("hubert").face_encoder
        self.audio_encoder = nn.Sequential(
            nn.Conv1d(AUDIO_DIM, 512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv1d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv1d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512), nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, face, audio):
        v = self.face_encoder(face).flatten(1)
        # (B,32,16,16) 的内存布局是 16 帧 x 512 维 -> 还原成 (B,512,16) 供 Conv1d 用
        a = audio.reshape(audio.shape[0], AUDIO_FRAMES, AUDIO_DIM).transpose(1, 2)
        a = self.audio_encoder(a).mean(dim=2)
        return F.normalize(a, p=2, dim=1), F.normalize(v, p=2, dim=1)


def cosine_loss(a, v, y):
    # cosine_similarity 输出 [-1, 1]，映射到 [0, 1] 并 clamp 防 BCELoss NaN/越界崩溃
    prob = ((F.cosine_similarity(a, v) + 1.0) * 0.5).clamp(1e-6, 1.0 - 1e-6)
    return logloss(prob.unsqueeze(1), y)


class SyncPairDataset(Dataset):
    """预加载目标人脸 + 音频特征，按需生成正/负样本。"""

    def __init__(self, dataset_dirs: list[str], neg_prob: float = 0.5):
        self.faces: list[np.ndarray] = []
        self.audios: list[torch.Tensor] = []
        self.groups: list[tuple[int, int]] = []  # 每帧所属 (组起始, 组长度)
        for d in dataset_dirs:
            ds = MouthRoi328Dataset(d, "wav2lip")
            start, n = len(self.faces), len(ds)
            for i in range(n):
                _, target, audio, _ = ds[i]
                self.faces.append(
                    (target.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8))
                self.audios.append(audio)
                self.groups.append((start, n))
            print(f"[data] {d}: {n} frames")
        self.neg_prob = neg_prob
        print(f"[data] total {len(self.faces)} frames, neg_prob={neg_prob}")

    def __len__(self) -> int:
        return len(self.faces)

    def _neg_index(self, idx: int) -> int:
        start, n = self.groups[idx]
        for _ in range(32):
            j = random.randrange(start, start + n)
            if abs(j - idx) >= NEG_MIN_GAP:
                return j
        return start + (idx - start + NEG_MIN_GAP) % n

    def face(self, idx: int) -> torch.Tensor:
        face = torch.from_numpy(self.faces[idx].transpose(2, 0, 1).astype(np.float32) / 255.0)
        return F.interpolate(face[None], size=(FACE_SIZE, FACE_SIZE),
                             mode="bilinear", align_corners=False)[0]

    def __getitem__(self, idx: int):
        audio = self.audios[idx]
        if random.random() < self.neg_prob:
            audio = self.audios[self._neg_index(idx)]
            y = 0.0
        else:
            y = 1.0
        return self.face(idx), audio, torch.tensor([y], dtype=torch.float32)


def parse_args():
    p = argparse.ArgumentParser("Train SyncDisc for EchoFace 328")
    p.add_argument("--dataset_dirs", required=True, help="逗号分隔，多个数据集合并训练")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batchsize", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--neg_prob", type=float, default=0.5)
    p.add_argument("--val_ratio", type=float, default=0.12)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


@torch.no_grad()
def evaluate(model: SyncDisc, dataset: SyncPairDataset, device,
             indices: list[int] | None = None, max_items: int = 512) -> dict:
    """在验证集帧上评估判别力：正样本 cos 应显著高于错位音频的 cos。"""
    model.eval()
    pool = list(indices) if indices is not None else list(range(len(dataset)))
    if not pool:
        model.train()
        return {"cos_pos": 0.0, "cos_neg": 0.0, "margin": 0.0}
    step = max(1, len(pool) // max_items)
    idxs = pool[::step]
    faces = torch.stack([dataset.face(i) for i in idxs]).to(device)
    audios = torch.stack([dataset.audios[i] for i in idxs]).to(device)
    audios_neg = torch.stack([dataset.audios[dataset._neg_index(i)] for i in idxs]).to(device)

    a, v = model(faces, audios)
    cos_pos = F.cosine_similarity(a, v).mean().item()
    a_neg, _ = model(faces, audios_neg)
    cos_neg = F.cosine_similarity(a_neg, v).mean().item()
    model.train()
    return {"cos_pos": cos_pos, "cos_neg": cos_neg, "margin": cos_pos - cos_neg}


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    torch.manual_seed(0)
    random.seed(0)

    dirs = [d.strip() for d in args.dataset_dirs.split(",") if d.strip()]
    full = SyncPairDataset(dirs, neg_prob=args.neg_prob)
    n_val = max(1, int(len(full) * args.val_ratio)) if args.val_ratio > 0 else 0
    train_ds, val_ds = torch.utils.data.random_split(
        full, [len(full) - n_val, n_val], generator=torch.Generator().manual_seed(0))
    print(f"[split] train={len(train_ds)} val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batchsize, shuffle=True,
                              drop_last=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batchsize, shuffle=False,
                            num_workers=args.num_workers)

    model = SyncDisc().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_margin, t_start = -1.0, time.time()
    for epoch in range(args.epochs):
        model.train()
        total, n = 0.0, 0
        with tqdm(total=len(train_ds), desc=f"Epoch {epoch + 1}/{args.epochs}", unit="img") as p:
            for face, audio, y in train_loader:
                face, audio, y = face.to(device), audio.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                a, v = model(face, audio)
                loss = cosine_loss(a, v, y)
                loss.backward()
                optimizer.step()
                total += loss.item() * face.shape[0]
                n += face.shape[0]
                p.set_postfix({"loss": f"{loss.item():.4f}"})
                p.update(face.shape[0])
        scheduler.step()

        model.eval()
        vtotal, vn = 0.0, 0
        with torch.no_grad():
            for face, audio, y in val_loader:
                face, audio, y = face.to(device), audio.to(device), y.to(device)
                a, v = model(face, audio)
                vtotal += cosine_loss(a, v, y).item() * face.shape[0]
                vn += face.shape[0]
        val_loss = vtotal / max(vn, 1)
        eval_indices = list(val_ds.indices) if len(val_ds) > 0 else None
        stats = evaluate(model, full, device, indices=eval_indices)
        print(f"[epoch {epoch + 1}] train={total / max(n, 1):.5f} val={val_loss:.5f} "
              f"cos_pos={stats['cos_pos']:.4f} cos_neg={stats['cos_neg']:.4f} "
              f"margin={stats['margin']:.4f}")
        if stats["margin"] > best_margin:
            best_margin = stats["margin"]
            torch.save(model.state_dict(), os.path.join(args.save_dir, "best.pth"))
    torch.save(model.state_dict(), os.path.join(args.save_dir, "last.pth"))

    print(f"[done] {time.time() - t_start:.0f}s best_margin={best_margin:.4f} -> {args.save_dir}")
    if best_margin < 0.08:
        print("[warn] 判别间隔偏小，SyncNet 作为弱监督可能收益有限")


if __name__ == "__main__":
    main()
