"""168 管线数据集：嘴部 ROI mask + 相邻帧对（对齐 328 现代损失配方）。

与 `datasetsss.py` 的区别：
- 额外返回 `mouth_mask`（PFLD 90..110 点投影到 160 inner 空间并外扩）
- `TemporalMouthRoi168Dataset` 返回相邻帧对，供 temporal delta 损失使用
- 可选读取预处理阶段生成的 `face_crop_168/`，避免每 item 重复读 4K 原帧

几何与训练/推理一致：
  bbox = face_utils.compute_face_bbox（PFLD 1/31/52，72% 缩窄居中）
  crop 168 -> inner 160，border 4；嘴部遮罩使用 face_utils.MASK_RECT
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from face_utils import (
    AUDIO_HALF_WINDOW,
    FACE_BORDER,
    FACE_CROP_SIZE,
    FACE_INNER_SIZE,
    compute_face_bbox,
    count_jpgs,
    crop_face,
    extract_inner,
    gather_audio_window,
    hwc_to_chw_tensor,
    mask_mouth,
    read_landmarks,
    reshape_audio_feat,
)

_AUDIO_FEAT_FILE = {
    "wenet": "aud_wenet.npy",
    "hubert": "aud_hu.npy",
    "duix_bnf": "aud_duix_bnf.npy",
    "wav2lip": "aud_wav2lip512.npy",
}

CROP_DIR_NAME = "face_crop_168"


@dataclass(frozen=True)
class MouthRoiConfig160:
    """168/160 空间的嘴部 ROI 参数（328 参数按 0.5 缩放）。"""

    start: int = 90
    end: int = 110
    expand_x: float = 1.45
    expand_y: float = 1.75
    min_w: int = 52
    min_h: int = 36
    pad: int = 2


DEFAULT_MOUTH_CFG = MouthRoiConfig160()


def mouth_mask_from_landmarks(
    landmarks: np.ndarray,
    config: MouthRoiConfig160 = DEFAULT_MOUTH_CFG,
) -> torch.Tensor:
    """PFLD 嘴部点 -> inner 160 空间矩形 mask (1,160,160)。"""
    bbox = compute_face_bbox(landmarks)
    xmin, ymin, xmax, ymax = bbox
    sx = FACE_CROP_SIZE / float(max(xmax - xmin, 1))
    sy = FACE_CROP_SIZE / float(max(ymax - ymin, 1))
    pts = landmarks[config.start:config.end].astype(np.float32).copy()
    pts[:, 0] = (pts[:, 0] - xmin) * sx - FACE_BORDER
    pts[:, 1] = (pts[:, 1] - ymin) * sy - FACE_BORDER

    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    width = max((x2 - x1 + 2 * config.pad) * config.expand_x, float(config.min_w))
    height = max((y2 - y1 + 2 * config.pad) * config.expand_y, float(config.min_h))
    rx1 = max(0, min(FACE_INNER_SIZE - 1, int(round(cx - width / 2.0))))
    ry1 = max(0, min(FACE_INNER_SIZE - 1, int(round(cy - height / 2.0))))
    rx2 = max(rx1 + 1, min(FACE_INNER_SIZE, int(round(cx + width / 2.0))))
    ry2 = max(ry1 + 1, min(FACE_INNER_SIZE, int(round(cy + height / 2.0))))

    mask = np.zeros((1, FACE_INNER_SIZE, FACE_INNER_SIZE), dtype=np.float32)
    mask[:, ry1:ry2, rx1:rx2] = 1.0
    return torch.from_numpy(mask)


class MouthRoi168Dataset(Dataset):
    def __init__(self, dataset_dir: str, mode: str = "wav2lip",
                 mouth_config: MouthRoiConfig160 | None = None,
                 mask_ref_mouth: bool | None = None):
        if mode not in _AUDIO_FEAT_FILE:
            raise ValueError(f"Unknown asr mode: {mode}")
        self.mode = mode
        self.mouth_config = mouth_config or DEFAULT_MOUTH_CFG
        if mask_ref_mouth is None:
            coord_path = os.path.join(dataset_dir, "crop_coords.json")
            if os.path.isfile(coord_path):
                try:
                    with open(coord_path, "r", encoding="utf-8") as f:
                        mask_ref_mouth = bool(json.load(f).get("mask_ref_mouth", False))
                except Exception:  # noqa: BLE001
                    mask_ref_mouth = False
            else:
                mask_ref_mouth = False
        self.mask_ref_mouth = bool(mask_ref_mouth)
        self.dataset_dir = dataset_dir
        self.img_dir = os.path.join(dataset_dir, "full_body_img")
        self.lms_dir = os.path.join(dataset_dir, "landmarks")
        self.n_frames = count_jpgs(self.img_dir)
        self.crop_dir = os.path.join(dataset_dir, CROP_DIR_NAME)
        self.audio_feats = np.load(
            os.path.join(dataset_dir, _AUDIO_FEAT_FILE[mode])).astype(np.float32)
        max_n = min(self.audio_feats.shape[0], self.n_frames)
        self.valid_indices = [
            i for i in range(max_n)
            if os.path.isfile(os.path.join(self.img_dir, f"{i}.jpg"))
            and os.path.isfile(os.path.join(self.lms_dir, f"{i}.lms"))
        ]
        self.use_crops = (
            os.path.isdir(self.crop_dir)
            and count_jpgs(self.crop_dir) >= len(self.valid_indices)
            and len(self.valid_indices) > 0
        )
        skipped = max_n - len(self.valid_indices)
        print(f"[dataset168] frames={self.n_frames} valid={len(self.valid_indices)}"
              f"{f' skipped={skipped}' if skipped else ''} inner={FACE_INNER_SIZE} "
              f"precomputed_crops={self.use_crops} "
              f"ref_mouth={'masked' if self.mask_ref_mouth else 'visible'}")

    def __len__(self) -> int:
        return len(self.valid_indices)

    # ── 基础读取 ──────────────────────────────────────────────────────
    def _load_crop(self, frame_idx: int) -> np.ndarray:
        if self.use_crops:
            crop = cv2.imread(os.path.join(self.crop_dir, f"{frame_idx}.jpg"))
            if crop is not None:
                return crop
        img = cv2.imread(os.path.join(self.img_dir, f"{frame_idx}.jpg"))
        if img is None:
            raise FileNotFoundError(f"failed to read frame: {frame_idx}.jpg")
        return crop_face(
            img,
            compute_face_bbox(read_landmarks(os.path.join(self.lms_dir, f"{frame_idx}.lms"))),
        )

    def _reference(self) -> torch.Tensor:
        frame_idx = random.choice(self.valid_indices)
        inner = extract_inner(self._load_crop(frame_idx))
        if not self.mask_ref_mouth:
            return hwc_to_chw_tensor(inner)
        lms = read_landmarks(os.path.join(self.lms_dir, f"{frame_idx}.lms"))
        m = mouth_mask_from_landmarks(lms, self.mouth_config)[0]
        return hwc_to_chw_tensor(inner) * (1.0 - m)

    def _audio_window(self, frame_idx: int) -> torch.Tensor:
        auds = gather_audio_window(self.audio_feats, frame_idx)
        return reshape_audio_feat(auds, self.mode)

    def _frame(self, frame_idx: int, ref_T: torch.Tensor | None = None):
        lms = read_landmarks(os.path.join(self.lms_dir, f"{frame_idx}.lms"))
        inner = extract_inner(self._load_crop(frame_idx))

        target_T = hwc_to_chw_tensor(inner.copy())
        # 输入当前帧仍用较大 mask_rect 遮罩：若只遮嘴部 ROI，模型会直接从同帧周围
        # 皮肤 inpaint 出口型并忽略音频。参考帧嘴部另行遮罩（mask_ref_mouth=true）；
        # 最终贴回只用嘴部 ROI 羽化，周围皮肤保留源帧。
        mouth_mask_T = mouth_mask_from_landmarks(lms, self.mouth_config)
        masked_T = hwc_to_chw_tensor(mask_mouth(inner))
        ref_T = ref_T if ref_T is not None else self._reference()
        img_concat_T = torch.cat([ref_T, masked_T], dim=0)
        return img_concat_T, target_T, self._audio_window(frame_idx), mouth_mask_T

    def __getitem__(self, idx: int):
        return self._frame(self.valid_indices[idx])


class TemporalMouthRoi168Dataset(MouthRoi168Dataset):
    """相邻帧对 + 共享参考帧：temporal 损失只约束同一身份下的嘴部运动。"""

    def __init__(self, dataset_dir: str, mode: str = "wav2lip",
                 mouth_config: MouthRoiConfig160 | None = None,
                 temporal_stride: int = 1, mask_ref_mouth: bool | None = None):
        super().__init__(dataset_dir, mode, mouth_config, mask_ref_mouth)
        if temporal_stride < 1:
            raise ValueError("temporal_stride must be >= 1")
        self.temporal_stride = temporal_stride
        valid_set = set(self.valid_indices)
        self.valid_pairs = [
            (i, i + temporal_stride)
            for i in self.valid_indices
            if (i + temporal_stride) in valid_set
        ]

    def __len__(self) -> int:
        return len(self.valid_pairs)

    def __getitem__(self, idx: int):
        i0, i1 = self.valid_pairs[idx]
        ref_T = self._reference()
        first = self._frame(i0, ref_T=ref_T)
        second = self._frame(i1, ref_T=ref_T)
        return tuple(torch.stack(items, dim=0) for items in zip(first, second))
