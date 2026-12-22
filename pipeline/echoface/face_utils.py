"""共用的人脸预处理 / 音频窗口工具。

数据加载、训练、推理、流式推理里都需要做的几件事：
- 从 .lms 文件读取关键点
- 根据关键点算嘴部下方的正方形 bbox
- 把 bbox 区域裁出来、resize 到固定尺寸、再取里层喂给网络
- 在音频特征序列上以当前帧为中心取一个上下文窗口

这些动作之前在多个文件里复制粘贴，集中在这里以保证一致性。
"""

from __future__ import annotations

import os
from typing import Tuple

import cv2
import numpy as np
import torch


# 训练 / 推理时，从原图裁出来的人脸区域统一 resize 到 FACE_CROP_SIZE×FACE_CROP_SIZE，
# 再从中取 FACE_INNER_SIZE×FACE_INNER_SIZE 的内部区域作为网络输入 / 标签；
# 留下来的边给"贴回原图"时做一个缓冲，避免边缘违和。
FACE_CROP_SIZE = 168
FACE_INNER_SIZE = 160
FACE_BORDER = (FACE_CROP_SIZE - FACE_INNER_SIZE) // 2  # = 4

# 涂黑嘴部矩形 (x, y, w, h) — OpenCV 4-tuple 为左上角 + 宽高
# 160×160 内区域：保留顶部 24px 鼻梁/上颊、左右各 12px 外脸颊、底部 12px 颈部作锚点，
# x=[12..148], y=[24..148] 完全覆盖嘴部与下巴，消除原 (3,3,157,157) 抹除右/底边及轮廓漂移问题
MASK_RECT = (12, 24, 136, 124)

# 训练 / 推理时音频上下文半窗口：取当前帧前后各 AUDIO_HALF_WINDOW 帧
# 168 管线的 unet.py(AudioConvWav2lip) 与既有 checkpoint 均为 16 通道输入，
# 对应 8 帧×512 = 4096 = 16×16×16（与 inference/face_utils.py 保持一致）。
AUDIO_HALF_WINDOW = 4

# UNet 输入的音频特征 reshape 目标形状
_AUDIO_FEAT_SHAPE = {
    "wenet": (128, 16, 32),
    "hubert": (16, 32, 32),
    "wav2lip": (16, 16, 16),  # AUDIO_HALF_WINDOW=4 → 8帧×512=4096 → 16×16×16
}


Bbox = Tuple[int, int, int, int]


def read_landmarks(lms_path: str) -> np.ndarray:
    """从 .lms 文件读关键点。每行 'x y'，返回 int32 ndarray [N, 2]。"""
    pts = []
    with open(lms_path, "r") as f:
        for line in f.read().splitlines():
            line = line.strip()
            if not line:
                continue
            pts.append(np.fromstring(line, sep=" ", dtype=np.float32))
    return np.array(pts, dtype=np.int32)


def compute_face_bbox(landmarks: np.ndarray) -> Bbox:
    """从刚性上脸关键点算出旋转不变的正方形 bbox (xmin, ymin, xmax, ymax)。

    仅依赖脸颊与鼻梁/鼻尖刚性点（不随张嘴/下巴下降变化），避免裁剪框随原视频口型缩放偏移；
    0.90 脸颊距兼顾完整下巴留边与左右脸颊锚点。

    支持 PFLD 110 点、WFLW 98 点两种格式。
    """
    n_pts = len(landmarks)
    if n_pts == 110:
        left_idx, right_idx, nose_tip_idx, nose_mid_idx = 1, 31, 51, 52
    elif n_pts == 98:
        left_idx, right_idx, nose_tip_idx, nose_mid_idx = 0, 32, 54, 51
    else:
        raise ValueError(f"Unsupported landmark count: {n_pts}, expected 110/98")

    face_width = float(np.hypot(
        float(landmarks[right_idx][0]) - float(landmarks[left_idx][0]),
        float(landmarks[right_idx][1]) - float(landmarks[left_idx][1]),
    ))
    size = max(1, int(round(face_width * 0.90)))
    cx = 0.5 * (0.5 * (float(landmarks[left_idx][0]) + float(landmarks[right_idx][0]))
                + float(landmarks[nose_tip_idx][0]))
    xmin = int(round(cx - size / 2.0))
    ymin = int(round(float(landmarks[nose_mid_idx][1]) - size * 0.04))
    return xmin, ymin, xmin + size, ymin + size


def crop_face(img: np.ndarray, bbox: Bbox) -> np.ndarray:
    """裁切 bbox 区域并 resize 到 FACE_CROP_SIZE。
    自动裁剪到图片边界，用黑边填充超出部分以保持正方形。"""
    xmin, ymin, xmax, ymax = bbox
    h, w = img.shape[:2]
    # 裁剪到有效范围
    cx1 = max(0, xmin)
    cy1 = max(0, ymin)
    cx2 = min(w, xmax)
    cy2 = min(h, ymax)
    region = img[cy1:cy2, cx1:cx2]
    target_w = max(1, xmax - xmin)
    target_h = max(1, ymax - ymin)
    if region.size == 0:
        region = np.zeros((target_h, target_w, img.shape[2]), dtype=img.dtype)
    elif region.shape[1] < target_w or region.shape[0] < target_h:
        pad_top = max(0, -ymin)
        pad_left = max(0, -xmin)
        pad_bottom = max(0, ymax - h)
        pad_right = max(0, xmax - w)
        region = cv2.copyMakeBorder(region, pad_top, pad_bottom, pad_left, pad_right,
                                     cv2.BORDER_CONSTANT, 0)
    return cv2.resize(region, (FACE_CROP_SIZE, FACE_CROP_SIZE), interpolation=cv2.INTER_AREA)


def extract_inner(face_crop: np.ndarray) -> np.ndarray:
    """从 FACE_CROP_SIZE 大小的 crop 中取中心的 FACE_INNER_SIZE 部分。"""
    b = FACE_BORDER
    return face_crop[b:b + FACE_INNER_SIZE, b:b + FACE_INNER_SIZE].copy()


def mask_mouth(img: np.ndarray) -> np.ndarray:
    """把 FACE_INNER_SIZE 大小的人脸图嘴部矩形区域涂黑（原地修改并返回）。"""
    return cv2.rectangle(img, MASK_RECT, (0, 0, 0), -1)


def hwc_to_chw_tensor(img_hwc: np.ndarray) -> torch.Tensor:
    """[H, W, 3] uint8 → [3, H, W] float32 tensor，并归一化到 [0, 1]。"""
    img = img_hwc.transpose(2, 0, 1).astype(np.float32) / 255.0
    return torch.from_numpy(img)


def gather_audio_window(
    features: np.ndarray,
    index: int,
    half_window: int = AUDIO_HALF_WINDOW,
) -> torch.Tensor:
    """取以 index 为中心、半径 half_window 的音频特征窗口，越界处用 0 填充。

    返回 shape [2*half_window, ...] 的 tensor，dtype 跟 features 保持一致。
    """
    left = index - half_window
    right = index + half_window
    total = features.shape[0]
    pad_left = max(0, -left)
    pad_right = max(0, right - total)
    clamped_left = min(max(0, left), total)
    clamped_right = max(clamped_left, min(total, right))
    auds = torch.from_numpy(features[clamped_left:clamped_right])
    tail_shape = features.shape[1:]
    parts = []
    if pad_left > 0:
        parts.append(torch.zeros((pad_left, *tail_shape), dtype=auds.dtype))
    if auds.shape[0] > 0:
        parts.append(auds)
    if pad_right > 0:
        parts.append(torch.zeros((pad_right, *tail_shape), dtype=auds.dtype))
    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


def reshape_audio_feat(audio_feat: torch.Tensor, mode: str) -> torch.Tensor:
    """根据 ASR 模式 reshape 音频特征到 UNet 期望的形状。"""
    if mode == "duix_bnf":
        if audio_feat.dim() != 2:
            raise ValueError(f"duix_bnf expects 2D feature, got shape={tuple(audio_feat.shape)}")
        # 统一把每帧特征组织成 [1, 20, 256]，后续交给新的 AudioConvDuixBNF。
        if audio_feat.shape == (256, 20):
            return audio_feat.transpose(0, 1).contiguous().unsqueeze(0)
        if audio_feat.shape == (20, 256):
            return audio_feat.contiguous().unsqueeze(0)
        raise ValueError(
            f"unexpected duix_bnf feature shape: {tuple(audio_feat.shape)}, expected (256, 20) or (20, 256)"
        )
    if mode not in _AUDIO_FEAT_SHAPE:
        raise ValueError(f"Unknown asr mode: {mode}")
    return audio_feat.reshape(*_AUDIO_FEAT_SHAPE[mode])


def count_jpgs(dir_path: str) -> int:
    return sum(1 for f in os.listdir(dir_path) if f.endswith(".jpg"))


def load_face_crop(img_path: str, lms_path: str) -> np.ndarray:
    """便捷函数：读图 + 读关键点 + 算 bbox + 裁切，返回 FACE_CROP_SIZE 大小的 crop。"""
    img = cv2.imread(img_path)
    bbox = compute_face_bbox(read_landmarks(lms_path))
    return crop_face(img, bbox)
