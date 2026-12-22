"""EchoFace 328 管线数据集：额外返回嘴部 ROI mask，并支持相邻帧对（时序损失）。

与 datasetsss_328.py 保持一致的裁剪/遮罩规格：
- crop 328 -> inner 320 (border 4)
- mask 覆盖 inner 内 (5,5) 起 310x305 区域（近全脸遮罩）
- bbox: PFLD 110 点 [1]/[31] 脸颊宽度 72% 居中，上边界取 [52] 鼻梁

嘴部 ROI 由 PFLD 90..110 点投影到 320 inner 后外扩得到（按 320/160 缩放）。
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

CROP_SIZE = 328
INNER_SIZE = 320
BORDER = (CROP_SIZE - INNER_SIZE) // 2  # 4
MASK_RECT = (24, 48, 272, 248)            # cv2 4-tuple: x,y,w,h (320x320 默认)
AUDIO_HALF_WINDOW = 8
WAV2LIP_SHAPE = (32, 16, 16)


@dataclass(frozen=True)
class Geo:
    """裁剪几何。默认 328x328（旧方形）；矩形区域用 crop_h > crop_w。

    矩形方案保持宽度不变（人脸像素尺度不变），只把高度拉长：
    上边界仍取鼻尖上方，向下多覆盖下巴 + 脖子。
    """

    crop_w: int = CROP_SIZE
    crop_h: int = CROP_SIZE
    border: int = BORDER

    @property
    def inner_w(self) -> int:
        return self.crop_w - 2 * self.border

    @property
    def inner_h(self) -> int:
        return self.crop_h - 2 * self.border

    @property
    def height_ratio(self) -> float:
        return self.crop_h / float(self.crop_w)

    @property
    def mask_rect(self) -> tuple[int, int, int, int]:
        x0 = int(round(self.inner_w * 0.075))
        y0 = int(round(self.inner_w * 0.15))
        rw = self.inner_w - 2 * x0
        y1 = min(self.inner_h - x0, int(round(self.inner_w * 1.06)))
        rh = max(1, y1 - y0)
        return (x0, y0, rw, rh)

    @property
    def crop_subdir(self) -> str:
        return "face_crop" if self.crop_h == self.crop_w else f"face_crop_{self.crop_h}"


GEO = Geo()


def load_geo(dataset_dir: str) -> Geo:
    """从 crop_coords.json 读几何；文件或字段缺失时按旧方形处理。"""
    path = os.path.join(dataset_dir, "crop_coords.json")
    if not os.path.isfile(path):
        return Geo()
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    crop_w = int(meta.get("crop_w", CROP_SIZE))
    crop_h = int(meta.get("crop_h", crop_w))
    return Geo(crop_w=crop_w, crop_h=crop_h)


def read_landmarks(lms_path: str) -> np.ndarray:
    pts = []
    with open(lms_path, "r") as f:
        for line in f.read().splitlines():
            line = line.strip()
            if line:
                pts.append(np.fromstring(line, sep=" ", dtype=np.float32))
    return np.array(pts, dtype=np.int32)


def compute_face_bbox(landmarks: np.ndarray) -> tuple[int, int, int, int]:
    """基于刚性上脸关键点（1/31 脸颊距与 51/52 鼻梁点）的旋转不变正方形裁剪框。

    不依赖张嘴/下巴下降，避免裁剪框随原视频口型缩放漂移；四边保留锚点纹理。
    """
    face_width = float(np.hypot(
        float(landmarks[31][0]) - float(landmarks[1][0]),
        float(landmarks[31][1]) - float(landmarks[1][1]),
    ))
    size = max(1, int(round(face_width * 0.90)))
    cx = 0.5 * (0.5 * (float(landmarks[1][0]) + float(landmarks[31][0]))
                + float(landmarks[51][0]))
    xmin = int(round(cx - size / 2.0))
    ymin = int(round(float(landmarks[52][1]) - size * 0.04))
    return xmin, ymin, xmin + size, ymin + size


def compute_face_bbox_geo(landmarks: np.ndarray, geo: Geo) -> tuple[int, int, int, int]:
    """在方形 bbox 基础上按 geo 高度比向下拉长（宽度/上边界不变）。"""
    xmin, ymin, xmax, _ = compute_face_bbox(landmarks)
    size = xmax - xmin
    height = int(round(size * geo.height_ratio))
    return xmin, ymin, xmax, ymin + height


def crop_face_image(img: np.ndarray, bbox: tuple[int, int, int, int],
                    geo: Geo = GEO) -> np.ndarray:
    xmin, ymin, xmax, ymax = bbox
    h, w = img.shape[:2]
    region = img[max(0, ymin):min(h, ymax), max(0, xmin):min(w, xmax)]
    target_w, target_h = max(1, xmax - xmin), max(1, ymax - ymin)
    if region.size == 0:
        region = np.zeros((target_h, target_w, img.shape[2]), dtype=img.dtype)
    elif region.shape[1] < target_w or region.shape[0] < target_h:
        region = cv2.copyMakeBorder(
            region, max(0, -ymin), max(0, ymax - h), max(0, -xmin), max(0, xmax - w),
            cv2.BORDER_CONSTANT, 0)
    return cv2.resize(region, (geo.crop_w, geo.crop_h), interpolation=cv2.INTER_AREA)


def extract_inner(face_crop: np.ndarray, geo: Geo = GEO) -> np.ndarray:
    b = geo.border
    return face_crop[b:b + geo.inner_h, b:b + geo.inner_w].copy()


def mask_mouth(img: np.ndarray, geo: Geo = GEO) -> np.ndarray:
    return cv2.rectangle(img, geo.mask_rect, (0, 0, 0), -1)


def to_chw(img_hwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img_hwc.transpose(2, 0, 1).astype(np.float32) / 255.0)


@dataclass(frozen=True)
class MouthRoiConfig:
    start: int = 90
    end: int = 110
    expand_x: float = 1.45
    expand_y: float = 1.75
    min_w: int = 104
    min_h: int = 72
    pad: int = 4


def mouth_mask_from_landmarks(landmarks: np.ndarray,
                              config: MouthRoiConfig,
                              geo: Geo = GEO) -> torch.Tensor:
    bbox = compute_face_bbox_geo(landmarks, geo)
    xmin, ymin, xmax, ymax = bbox
    sx = geo.crop_w / float(max(xmax - xmin, 1))
    sy = geo.crop_h / float(max(ymax - ymin, 1))
    pts = landmarks[config.start:config.end].astype(np.float32).copy()
    pts[:, 0] = (pts[:, 0] - xmin) * sx - geo.border
    pts[:, 1] = (pts[:, 1] - ymin) * sy - geo.border

    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    width = max((x2 - x1 + 2 * config.pad) * config.expand_x, float(config.min_w))
    height = max((y2 - y1 + 2 * config.pad) * config.expand_y, float(config.min_h))
    rx1 = max(0, min(geo.inner_w - 1, int(round(cx - width / 2.0))))
    ry1 = max(0, min(geo.inner_h - 1, int(round(cy - height / 2.0))))
    rx2 = max(rx1 + 1, min(geo.inner_w, int(round(cx + width / 2.0))))
    ry2 = max(ry1 + 1, min(geo.inner_h, int(round(cy + height / 2.0))))

    mask = np.zeros((1, geo.inner_h, geo.inner_w), dtype=np.float32)
    mask[:, ry1:ry2, rx1:rx2] = 1.0
    return torch.from_numpy(mask)


class MouthRoi328Dataset(Dataset):
    def __init__(self, dataset_dir: str, mode: str = "wav2lip",
                 mouth_config: MouthRoiConfig | None = None):
        if mode != "wav2lip":
            raise ValueError(f"only wav2lip supported, got {mode}")
        self.mode = mode
        self.dataset_dir = dataset_dir
        self.mouth_config = mouth_config or MouthRoiConfig()
        self.geo = load_geo(dataset_dir)
        coord_path = os.path.join(dataset_dir, "crop_coords.json")
        if os.path.isfile(coord_path):
            with open(coord_path, "r", encoding="utf-8") as f:
                self.mask_ref_mouth = bool(json.load(f).get("mask_ref_mouth", False))
        else:
            self.mask_ref_mouth = False
        self.img_dir = os.path.join(dataset_dir, "full_body_img")
        self.lms_dir = os.path.join(dataset_dir, "landmarks")
        self.crop_dir = os.path.join(dataset_dir, self.geo.crop_subdir)
        self.n_frames = len([f for f in os.listdir(self.img_dir) if f.endswith(".jpg")])
        self.audio_feats = np.load(
            os.path.join(dataset_dir, "aud_wav2lip512.npy")).astype(np.float32)
        max_n = min(self.audio_feats.shape[0], self.n_frames)
        self.valid_indices = [
            i for i in range(max_n)
            if os.path.isfile(os.path.join(self.img_dir, f"{i}.jpg"))
            and os.path.isfile(os.path.join(self.lms_dir, f"{i}.lms"))
        ]
        self.use_crops = (
            os.path.isdir(self.crop_dir)
            and len([f for f in os.listdir(self.crop_dir) if f.endswith(".jpg")])
            >= len(self.valid_indices)
            and len(self.valid_indices) > 0
        )
        skipped = max_n - len(self.valid_indices)
        print(f"[dataset] crop={self.geo.crop_w}x{self.geo.crop_h} "
              f"inner={self.geo.inner_w}x{self.geo.inner_h} "
              f"valid={len(self.valid_indices)}{f' skipped={skipped}' if skipped else ''} "
              f"dir={os.path.basename(self.crop_dir)} precomputed={self.use_crops} "
              f"ref_mouth={'masked' if self.mask_ref_mouth else 'visible'}")

    def __len__(self) -> int:
        return len(self.valid_indices)

    def _load_crop(self, frame_idx: int) -> np.ndarray:
        if self.use_crops:
            crop = cv2.imread(os.path.join(self.crop_dir, f"{frame_idx}.jpg"))
            if crop is not None:
                return crop
        img = cv2.imread(os.path.join(self.img_dir, f"{frame_idx}.jpg"))
        if img is None:
            raise FileNotFoundError(f"failed to read frame: {frame_idx}.jpg")
        lms = read_landmarks(os.path.join(self.lms_dir, f"{frame_idx}.lms"))
        return crop_face_image(img, compute_face_bbox_geo(lms, self.geo), self.geo)

    def _reference(self) -> torch.Tensor:
        frame_idx = random.choice(self.valid_indices)
        ref = to_chw(extract_inner(self._load_crop(frame_idx), self.geo))
        if not self.mask_ref_mouth:
            return ref
        # 只涂参考帧的嘴部 ROI（不是 geo.mask_rect，后者几乎覆盖整张脸）。
        # 参考帧嘴部可见时模型会直接复制参考帧的嘴来降低 L1、完全忽略音频；
        # 涂掉后脸/姿态仍由参考帧提供，嘴部像素只能从音频生成。
        lms = read_landmarks(os.path.join(self.lms_dir, f"{frame_idx}.lms"))
        m = mouth_mask_from_landmarks(lms, self.mouth_config, self.geo)[0]
        return ref * (1.0 - m)

    def _frame(self, frame_idx: int, ref_T: torch.Tensor | None = None):
        lms = read_landmarks(os.path.join(self.lms_dir, f"{frame_idx}.lms"))
        inner = extract_inner(self._load_crop(frame_idx), self.geo)

        target_T = to_chw(inner.copy())
        # 输入当前帧仍用较大 mask_rect 遮罩：若只遮嘴部 ROI，模型会直接从同帧周围
        # 皮肤 inpaint 出口型并忽略音频。参考帧嘴部另行遮罩（mask_ref_mouth=true）；
        # 最终贴回只用嘴部 ROI 羽化，周围皮肤保留源帧。
        mouth_mask_T = mouth_mask_from_landmarks(lms, self.mouth_config, self.geo)
        masked_T = to_chw(mask_mouth(inner, self.geo))
        ref_T = ref_T if ref_T is not None else self._reference()
        img_concat_T = torch.cat([ref_T, masked_T], dim=0)

        audio = self._audio_window(frame_idx)
        return img_concat_T, target_T, audio, mouth_mask_T

    def _audio_window(self, frame_idx: int) -> torch.Tensor:
        total = self.audio_feats.shape[0]
        left = frame_idx - AUDIO_HALF_WINDOW
        right = frame_idx + AUDIO_HALF_WINDOW
        pad_left = max(0, -left)
        pad_right = max(0, right - total)
        clamped_left = min(max(0, left), total)
        clamped_right = max(clamped_left, min(total, right))
        auds = torch.from_numpy(self.audio_feats[clamped_left:clamped_right])
        tail_shape = self.audio_feats.shape[1:]
        parts = []
        if pad_left > 0:
            parts.append(torch.zeros((pad_left, *tail_shape), dtype=auds.dtype))
        if auds.shape[0] > 0:
            parts.append(auds)
        if pad_right > 0:
            parts.append(torch.zeros((pad_right, *tail_shape), dtype=auds.dtype))
        out = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        return out.reshape(*WAV2LIP_SHAPE)

    def __getitem__(self, idx: int):
        return self._frame(self.valid_indices[idx])


class TemporalMouthRoi328Dataset(MouthRoi328Dataset):
    """相邻帧对 + 共享参考帧：时序 delta 损失只聚焦嘴部运动。"""

    def __init__(self, dataset_dir: str, mode: str = "wav2lip",
                 mouth_config: MouthRoiConfig | None = None, temporal_stride: int = 1):
        super().__init__(dataset_dir, mode, mouth_config)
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
