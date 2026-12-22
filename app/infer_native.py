"""EchoFace 统一推理（168 / 256 / 328，原分辨率贴回）。

* 同时支持 168 inner160 / 256 inner256 / 328 inner320（含 328×456 矩形）
* 支持「源视频贴回」与「数据集帧循环」两种素材模式
* 支持外部驱动音频（自动按音频长度循环源视频）
* 输出分辨率可限制宽度，默认保持原分辨率
* 推理贴回使用嘴部 ROI 羽化遮罩，保留周围源视频皮肤
* 输出音轨统一为 48kHz 立体声 AAC
* 所有路径参数化，供 EchoFace 工作台调用

用法：
  python app/infer_native.py --variant 256 --dataset <ds> --checkpoint <pth> \
      --source_video <mp4> --drive_audio <wav> --audio_feat <npy> \
      --save_path <mp4> --ref_mode auto --blend soft
"""
from __future__ import annotations

import argparse
import bisect
import contextlib
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
from config import FFMPEG, PIPELINE_DIR  # noqa: E402

sys.path.insert(0, str(PIPELINE_DIR / "models"))
sys.path.insert(0, str(PIPELINE_DIR / "datasets"))
sys.path.insert(0, str(PIPELINE_DIR))
MOUTH_CFG = None


# ── 几何 ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Geo:
    crop_w: int
    crop_h: int
    border: int
    half_window: int
    feat_shape: tuple[int, int, int]
    mask_rect: tuple[int, int, int, int]

    @property
    def inner_w(self) -> int:
        return self.crop_w - 2 * self.border

    @property
    def inner_h(self) -> int:
        return self.crop_h - 2 * self.border


def make_geo(variant: str, dataset: Path) -> tuple[Geo, object, object]:
    """返回 (geo, bbox_fn, ref_mouth_mask_fn|None)。

    推理必须与训练的数据集配置一致：只有 crop_coords.json 明确
    mask_ref_mouth=true 时才涂掉参考帧嘴部，否则保留可见参考嘴。
    这样不会出现「训练看得见参考嘴、推理却涂黑」的分布偏移。
    """
    mask_ref_mouth = False
    coord = dataset / "crop_coords.json"
    if coord.is_file():
        try:
            mask_ref_mouth = bool(json.loads(coord.read_text(encoding="utf-8")).get("mask_ref_mouth", False))
        except Exception:  # noqa: BLE001
            mask_ref_mouth = False

    if variant == "256":
        from datasetsss_256_roi import (  # type: ignore
            GEO, MouthRoiConfig, compute_face_bbox_geo, mouth_mask_from_landmarks,
        )

        g = GEO
        geo = Geo(g.crop_w, g.crop_h, g.border, 8, (32, 16, 16), g.mask_rect)
        cfg = MouthRoiConfig()

        def mask_ref_256(ref: np.ndarray, lms: np.ndarray) -> np.ndarray:
            m = mouth_mask_from_landmarks(lms, cfg, g)[0].numpy()
            return (ref.astype(np.float32) * (1.0 - m[..., None])).astype(np.uint8)

        return geo, (lambda lms: compute_face_bbox_geo(lms, g)), (mask_ref_256 if mask_ref_mouth else None)

    if variant == "328":
        from datasetsss_328_roi import (  # type: ignore
            MouthRoiConfig, compute_face_bbox_geo, load_geo, mouth_mask_from_landmarks,
        )

        g = load_geo(str(dataset))
        geo = Geo(g.crop_w, g.crop_h, g.border, 8, (32, 16, 16), g.mask_rect)
        cfg = MouthRoiConfig()

        def mask_ref(ref: np.ndarray, lms: np.ndarray) -> np.ndarray:
            m = mouth_mask_from_landmarks(lms, cfg, g)[0].numpy()
            return (ref.astype(np.float32) * (1.0 - m[..., None])).astype(np.uint8)

        return geo, (lambda lms: compute_face_bbox_geo(lms, g)), (mask_ref if mask_ref_mouth else None)

    from datasetsss_168_roi import (  # type: ignore
        DEFAULT_MOUTH_CFG,
        mouth_mask_from_landmarks as mouth_mask_168,
    )
    from face_utils import MASK_RECT, compute_face_bbox  # type: ignore

    geo = Geo(168, 168, 4, 4, (16, 16, 16), MASK_RECT)

    def mask_ref_168(ref: np.ndarray, lms: np.ndarray) -> np.ndarray:
        m = mouth_mask_168(lms, DEFAULT_MOUTH_CFG)[0].numpy()
        return (ref.astype(np.float32) * (1.0 - m[..., None])).astype(np.uint8)

    return geo, compute_face_bbox, (mask_ref_168 if mask_ref_mouth else None)


def crop_resize(img: np.ndarray, bbox, out_w: int, out_h: int) -> np.ndarray:
    xmin, ymin, xmax, ymax = [int(v) for v in bbox]
    h, w = img.shape[:2]
    region = img[max(0, ymin):min(h, ymax), max(0, xmin):min(w, xmax)]
    tw, th = max(1, xmax - xmin), max(1, ymax - ymin)
    if region.size == 0:
        region = np.zeros((th, tw, img.shape[2]), dtype=img.dtype)
    elif region.shape[1] < tw or region.shape[0] < th:
        region = cv2.copyMakeBorder(
            region, max(0, -ymin), max(0, ymax - h),
            max(0, -xmin), max(0, xmax - w), cv2.BORDER_CONSTANT, 0)
    return cv2.resize(region, (out_w, out_h), interpolation=cv2.INTER_AREA)


def read_landmarks(path: str) -> np.ndarray:
    pts = []
    with open(path, "r") as f:
        for line in f.read().splitlines():
            line = line.strip()
            if line:
                pts.append(np.fromstring(line, sep=" ", dtype=np.float32))
    return np.array(pts, dtype=np.float32)


def to_chw(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32) / 255.0)


def mask_mouth(img: np.ndarray, geo: Geo) -> np.ndarray:
    return cv2.rectangle(img, geo.mask_rect, (0, 0, 0), -1)


def roi_mask_from_lms(lms: np.ndarray, bbox, geo: Geo, cfg) -> np.ndarray:
    """PFLD 90..110 嘴部 ROI 投影到 inner 空间，返回 (inner_h, inner_w) float32 0/1 mask。

    与训练数据集的 mouth_mask_from_landmarks 同一公式；bbox 用实际裁剪框，
    保证 smooth_bbox 推理时 ROI 与输入裁剪坐标一致。
    """
    xmin, ymin, xmax, ymax = [float(v) for v in bbox]
    sx = geo.crop_w / max(1.0, xmax - xmin)
    sy = geo.crop_h / max(1.0, ymax - ymin)
    pts = lms[cfg.start:cfg.end].astype(np.float32).copy()
    pts[:, 0] = (pts[:, 0] - xmin) * sx - geo.border
    pts[:, 1] = (pts[:, 1] - ymin) * sy - geo.border
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    width = max((x2 - x1 + 2 * cfg.pad) * cfg.expand_x, float(cfg.min_w))
    height = max((y2 - y1 + 2 * cfg.pad) * cfg.expand_y, float(cfg.min_h))
    rx1 = max(0, min(geo.inner_w - 1, int(round(cx - width / 2.0))))
    ry1 = max(0, min(geo.inner_h - 1, int(round(cy - height / 2.0))))
    rx2 = max(rx1 + 1, min(geo.inner_w, int(round(cx + width / 2.0))))
    ry2 = max(ry1 + 1, min(geo.inner_h, int(round(cy + height / 2.0))))
    m = np.zeros((geo.inner_h, geo.inner_w), dtype=np.float32)
    m[ry1:ry2, rx1:rx2] = 1.0
    return m


def mask_mouth_roi(img: np.ndarray, lms: np.ndarray, bbox, geo: Geo, cfg) -> np.ndarray:
    m = roi_mask_from_lms(lms, bbox, geo, cfg)[..., None]
    return (img.astype(np.float32) * (1.0 - m)).astype(np.uint8)


def gather_audio(feats: np.ndarray, idx: int, geo: Geo) -> torch.Tensor:
    total = feats.shape[0]
    left, right = idx - geo.half_window, idx + geo.half_window
    pl, pr = max(0, -left), max(0, right - total)
    cl, cr = min(max(0, left), total), max(min(max(0, left), total), min(total, right))
    auds = torch.from_numpy(feats[cl:cr])
    tail = feats.shape[1:]
    parts = []
    if pl > 0:
        parts.append(torch.zeros((pl, *tail), dtype=auds.dtype))
    if auds.shape[0] > 0:
        parts.append(auds)
    if pr > 0:
        parts.append(torch.zeros((pr, *tail), dtype=auds.dtype))
    out = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
    return out.reshape(*geo.feat_shape)


# ── 贴回与后处理 ────────────────────────────────────────────────────────
def _roi_cfg(variant: str):
    """读取与训练/损失一致的嘴部 ROI 外扩参数（PFLD 90..110）。"""
    if variant == "256":
        from datasetsss_256_roi import MouthRoiConfig  # type: ignore
        return MouthRoiConfig()
    if variant == "328":
        from datasetsss_328_roi import MouthRoiConfig  # type: ignore
        return MouthRoiConfig()
    from datasetsss_168_roi import DEFAULT_MOUTH_CFG  # type: ignore
    return DEFAULT_MOUTH_CFG


def blend_mask(roi_h: int, roi_w: int, lms_roi: np.ndarray,
               geo: Geo | None = None, cfg=None) -> np.ndarray:
    """嘴部 ROI 软遮罩：只替换嘴部/唇齿区域，保留周围脸颊、鼻唇沟、下巴源像素。

    按 PFLD 90..110 嘴部关键点投影到 inner 空间，外扩成略大于最大张口范围的
    ROI 矩形（与训练 mouth loss 的 MouthRoiConfig 一致），内缩 4px 后高斯羽化。
    替代旧版覆盖整片下半脸的凸包遮罩，避免生成皮肤与源视频皮肤在唇周出现
    色差/磨皮白环。
    """
    if geo is None:
        return np.full((roi_h, roi_w), 255, dtype=np.uint8)
    if cfg is None:
        cfg = type("RoiCfg", (), dict(start=90, end=110, expand_x=1.45, expand_y=1.75,
                                      min_w=84, min_h=58, pad=3))
    pts = lms_roi[cfg.start:cfg.end].astype(np.float32).copy()
    pts[:, 0] = pts[:, 0] * (geo.crop_w / float(max(1, roi_w))) - geo.border
    pts[:, 1] = pts[:, 1] * (geo.crop_h / float(max(1, roi_h))) - geo.border
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    width = max((x2 - x1 + 2 * cfg.pad) * cfg.expand_x, float(cfg.min_w))
    height = max((y2 - y1 + 2 * cfg.pad) * cfg.expand_y, float(cfg.min_h))
    rx1 = max(0, min(geo.inner_w - 1, int(round(cx - width / 2.0))))
    ry1 = max(0, min(geo.inner_h - 1, int(round(cy - height / 2.0))))
    rx2 = max(rx1 + 1, min(geo.inner_w, int(round(cx + width / 2.0))))
    ry2 = max(ry1 + 1, min(geo.inner_h, int(round(cy + height / 2.0))))

    m = np.zeros((geo.inner_h, geo.inner_w), dtype=np.uint8)
    m[ry1:ry2, rx1:rx2] = 1
    m = cv2.erode(m, np.ones((4, 4), np.uint8))
    alpha = np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3.6), 0.0, 1.0)
    alpha_crop = np.zeros((geo.crop_h, geo.crop_w), dtype=np.float32)
    alpha_crop[geo.border:geo.border + geo.inner_h,
               geo.border:geo.border + geo.inner_w] = alpha
    alpha_full = cv2.resize(alpha_crop, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
    return (np.clip(alpha_full, 0.0, 1.0) * 255).astype(np.uint8)


def rim_color_match(pred: np.ndarray, src_in: np.ndarray, geo: Geo, strength: float) -> np.ndarray:
    """仅基于遮罩外侧上/侧锚点边框统计全局色差，避免原图张嘴下巴轮廓渗入生成区。"""
    if strength <= 0:
        return pred
    rx, ry, rw, rh = geo.mask_rect
    rim = np.ones((geo.inner_h, geo.inner_w), dtype=bool)
    rim[ry:ry + rh, rx:rx + rw] = False
    rim[ry + int(rh * 0.75):, :] = False
    if int(rim.sum()) < 20:
        return pred
    diff = src_in[rim].astype(np.float32) - pred[rim].astype(np.float32)
    delta = np.clip(np.median(diff, axis=0), -12.0, 12.0)
    return np.clip(pred.astype(np.float32) + delta[None, None, :] * strength, 0, 255).astype(np.uint8)


def detail_weight(inner_w: int, inner_h: int) -> np.ndarray:
    w = np.ones((inner_h, inner_w), dtype=np.float32)
    y0, y1 = int(inner_w * 0.28), int(inner_w * 0.55)
    x0, x1 = int(inner_w * 0.24), int(inner_w * 0.74)
    w[y0:min(y1, inner_h), x0:x1] = 0.10
    w = cv2.GaussianBlur(w, (0, 0), inner_w * 0.02)
    return w[..., None]


def mouth_skip_weight(lms: np.ndarray, bbox, geo: Geo) -> np.ndarray:
    xmin, ymin, xmax, ymax = bbox
    sx = geo.crop_w / float(max(1, xmax - xmin))
    sy = geo.crop_h / float(max(1, ymax - ymin))
    mp = lms[90:110].astype(np.float32).copy()
    mp[:, 0] = (mp[:, 0] - xmin) * sx - geo.border
    mp[:, 1] = (mp[:, 1] - ymin) * sy - geo.border
    w = np.ones((geo.inner_h, geo.inner_w), dtype=np.float32)
    x0 = int(max(0, mp[:, 0].min() - geo.inner_w * 0.05))
    x1 = int(min(geo.inner_w, mp[:, 0].max() + geo.inner_w * 0.05))
    y0 = int(max(0, mp[:, 1].min() - geo.inner_w * 0.05))
    y1 = int(min(geo.inner_h, mp[:, 1].max() + geo.inner_w * 0.10))
    w[y0:y1, x0:x1] = 0.0
    w = cv2.GaussianBlur(w, (0, 0), geo.inner_w * 0.02)
    return w[..., None]


def load_model(path: str, variant: str, device: torch.device):
    if variant == "328":
        from unet_328 import Model  # type: ignore
    elif variant == "256":
        from unet_256 import Model  # type: ignore
    else:
        from unet import Model  # type: ignore
    net = Model(6, "wav2lip").to(device)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
        used = "model"
    elif isinstance(ckpt, dict) and "ema" in ckpt:
        state = ckpt["ema"]
        used = "ema"
    else:
        state = ckpt
        used = "raw"
    net.load_state_dict(state)
    net.eval()
    print(f"[model] {Path(path).name} ({used}) variant={variant}")
    return net


def ffmpeg_fps(fps: float) -> str:
    if abs(fps - 29.97) < 0.015:
        return "30000/1001"
    if abs(fps - 30.0) < 0.01:
        return "30"
    if abs(fps - 60.0) < 0.01:
        return "60"
    if abs(fps - 23.976) < 0.015:
        return "24000/1001"
    if abs(fps - 25.0) < 0.01:
        return "25"
    return f"{fps:.6f}"


def select_canonical_ref(
    valid_ds: list[int],
    img_dir: Path,
    lms_dir: Path,
    bbox_fn,
    geo: Geo,
    mask_ref_mouth: bool,
    ref_mouth_mask,
) -> tuple[int, np.ndarray]:
    """从数据集中选 1 张最端正、闭口/微张且无手部遮挡的帧作全局固定参考（零抖动）。"""
    step = max(1, len(valid_ds) // 160)
    cands = valid_ds[::step]
    crops: list[tuple[int, np.ndarray, float]] = []
    corner_means: list[np.ndarray] = []

    h_pad = max(4, int(geo.inner_h * 0.18))
    w_pad = max(4, int(geo.inner_w * 0.20))

    for idx in cands:
        lms = read_landmarks(str(lms_dir / f"{idx}.lms"))
        if len(lms) < 110:
            continue
        fw = float(np.hypot(lms[31, 0] - lms[1, 0], lms[31, 1] - lms[1, 1]))
        if fw < 10.0:
            continue
        roll = abs(float(lms[31, 1]) - float(lms[1, 1])) / fw
        yaw = abs((float(lms[51, 0]) - float(lms[1, 0]))
                  - (float(lms[31, 0]) - float(lms[51, 0]))) / fw
        mp = lms[90:110]
        mw = max(1.0, float(mp[:, 0].max() - mp[:, 0].min()))
        mh = float(mp[:, 1].max() - mp[:, 1].min())
        mouth_ratio = mh / mw
        pose_score = roll * 2.0 + yaw * 1.5 + max(0.0, mouth_ratio - 0.38) * 1.2

        img = cv2.imread(str(img_dir / f"{idx}.jpg"))
        if img is None:
            continue
        rcrop = crop_resize(img, bbox_fn(lms), geo.crop_w, geo.crop_h)
        rin = rcrop[geo.border:geo.border + geo.inner_h,
                    geo.border:geo.border + geo.inner_w].copy()
        if mask_ref_mouth and ref_mouth_mask is not None:
            rin = ref_mouth_mask(rin, lms)
        bl = rin[-h_pad:, :w_pad].mean(axis=(0, 1))
        br = rin[-h_pad:, -w_pad:].mean(axis=(0, 1))
        corner_means.append(np.concatenate([bl, br]))
        crops.append((idx, rin, pose_score))

    if not crops:
        idx = valid_ds[0]
        img = cv2.imread(str(img_dir / f"{idx}.jpg"))
        lms = read_landmarks(str(lms_dir / f"{idx}.lms"))
        rcrop = crop_resize(img, bbox_fn(lms), geo.crop_w, geo.crop_h)
        rin = rcrop[geo.border:geo.border + geo.inner_h,
                    geo.border:geo.border + geo.inner_w].copy()
        if mask_ref_mouth and ref_mouth_mask is not None:
            rin = ref_mouth_mask(rin, lms)
        return idx, rin

    med_corner = np.median(np.stack(corner_means, axis=0), axis=0)
    best_score = float("inf")
    best_idx, best_rin = crops[0][0], crops[0][1]
    for (idx, rin, pose_score), cm in zip(crops, corner_means):
        hand_pen = float(np.mean(np.abs(cm - med_corner))) / 40.0
        total_score = pose_score + hand_pen
        if total_score < best_score:
            best_score = total_score
            best_idx, best_rin = idx, rin
    print(f"[ref] auto canonical frame=#{best_idx} score={best_score:.3f} (scanned {len(crops)})")
    return best_idx, best_rin


def parse_args():
    p = argparse.ArgumentParser("EchoFace native inference")
    p.add_argument("--variant", default="328", choices=["168", "256", "328"])
    p.add_argument("--dataset", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--save_path", required=True)
    p.add_argument("--source_video", default="",
                   help="贴回源视频；省略则循环数据集帧")
    p.add_argument("--audio_feat", default="",
                   help="wav2lip512 特征 npy；默认 <dataset>/aud_wav2lip512.npy")
    p.add_argument("--drive_audio", default="",
                   help="外部驱动音频（同时作为输出音轨，决定输出时长）")
    p.add_argument("--audio_source", default="",
                   help="输出音轨；默认 drive_audio > source_video 原音轨")
    p.add_argument("--ref_mode", default="auto", choices=["auto", "random", "fixed", "self"])
    p.add_argument("--ref_index", type=int, default=0)
    p.add_argument("--ref_pool", type=int, default=32)
    p.add_argument("--sharpen", type=float, default=0.0)
    p.add_argument("--detail", type=float, default=0.0)
    p.add_argument("--color_match", type=float, default=1.0)
    p.add_argument("--blend", default="soft", choices=["soft", "rect"],
                   help="soft=嘴部 ROI 羽化贴回（推荐，保留周围源皮肤）；rect=整脸框硬贴")
    p.add_argument("--max_frames", type=int, default=0)
    p.add_argument("--out_width", type=int, default=0,
                   help="限制输出宽度（0=原分辨率）")
    p.add_argument("--encoder", default="nvenc", choices=["nvenc", "x264"])
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--profile", action="store_true")
    return p.parse_args()


def main() -> int:
    global MOUTH_CFG
    args = parse_args()
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = Path(args.dataset).resolve()
    if not dataset.is_dir():
        print(f"[error] dataset 不存在: {dataset}")
        return 2
    if not Path(args.checkpoint).is_file():
        print(f"[error] checkpoint 不存在: {args.checkpoint}")
        return 2

    geo, bbox_fn, ref_mouth_mask = make_geo(args.variant, dataset)
    roi_cfg = _roi_cfg(args.variant)
    meta = {}
    coord_path = dataset / "crop_coords.json"
    if coord_path.is_file():
        with open(coord_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    frame_indices = meta.get("frame_indices") or []
    frame_scale = float(meta.get("frame_scale", 1.0) or 1.0)
    mask_ref_mouth = bool(meta.get("mask_ref_mouth", False)) and ref_mouth_mask is not None
    input_mask_mode = str(meta.get("input_mask", "rect")).lower()
    if input_mask_mode not in ("rect", "roi"):
        input_mask_mode = "rect"
    print(f"[geo] variant={args.variant} crop={geo.crop_w}x{geo.crop_h} "
          f"inner={geo.inner_w}x{geo.inner_h} half_window={geo.half_window} "
          f"ref_mouth={'masked' if mask_ref_mouth else 'visible'} input_mask={input_mask_mode}")

    feat_path = Path(args.audio_feat) if args.audio_feat else dataset / "aud_wav2lip512.npy"
    if not feat_path.is_file():
        print(f"[error] 音频特征不存在: {feat_path}")
        return 2
    audio_feats = np.load(feat_path).astype(np.float32)
    print(f"[audio] {feat_path.name} shape={audio_feats.shape}")

    img_dir = dataset / "full_body_img"
    lms_dir = dataset / "landmarks"
    if not img_dir.is_dir() or not lms_dir.is_dir():
        print(f"[error] 数据集缺少 full_body_img / landmarks: {dataset}")
        return 2
    n_ds = sum(1 for f in os.listdir(img_dir) if f.endswith(".jpg"))
    if n_ds == 0:
        print("[error] 数据集没有帧")
        return 2
    valid_ds = [
        i for i in range(n_ds)
        if (img_dir / f"{i}.jpg").is_file() and (lms_dir / f"{i}.lms").is_file()
    ]
    if not valid_ds:
        print("[error] 数据集没有同时包含帧与关键点的有效样本")
        return 2

    # ── 输出规划 ──────────────────────────────────────────────────────
    cap = None
    src_fps = 25.0
    src_n = n_ds
    src_w = src_h = 0
    if args.source_video:
        if not Path(args.source_video).is_file():
            print(f"[error] 源视频不存在: {args.source_video}")
            return 2
        cap = cv2.VideoCapture(args.source_video)
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or src_w <= 0 or src_h <= 0:
            print(f"[error] 无法解码源视频（路径不可读或格式不支持）: {args.source_video}")
            cap.release()
            return 2
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
        src_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        if not frame_indices:
            frame_indices = list(range(src_n))
            print("[warn] crop_coords.json 无 frame_indices，按 25fps 源视频线性映射")
        if args.drive_audio:
            n_out = int(round(audio_feats.shape[0] / 25.0 * src_fps))
        else:
            n_out = src_n
        use_source = True
    else:
        use_source = False
        src_fps = 25.0
        n_out = audio_feats.shape[0]
        frame_indices = frame_indices or list(range(n_ds))
        src_w = src_h = 0

    if args.max_frames:
        n_out = min(n_out, args.max_frames)
    loop_video = bool(cap is not None and n_out > src_n)
    print(f"[plan] source={'video:' + str(args.source_video) if use_source else 'dataset-frames'} "
          f"fps={src_fps:.3f} n_out={n_out} src_n={src_n} loop={loop_video}")

    # 输出尺寸
    if use_source:
        out_w, out_h = src_w, src_h
    else:
        first = cv2.imread(str(img_dir / "0.jpg"))
        out_h, out_w = first.shape[:2]
    if args.out_width and out_w > args.out_width:
        ratio = args.out_width / float(out_w)
        out_w, out_h = args.out_width, int(round(out_h * ratio))
    out_w, out_h = max(2, out_w - out_w % 2), max(2, out_h - out_h % 2)
    print(f"[out] {out_w}x{out_h} @ {ffmpeg_fps(src_fps)} encoder={args.encoder}")

    net = load_model(args.checkpoint, args.variant, device)
    rng = random.Random(42)

    # ── 参考帧池 / 固定参考 ───────────────────────────────────────────
    ref_pool: list[np.ndarray] = []
    canonical_ref: np.ndarray | None = None
    if args.ref_mode == "auto":
        _, canonical_ref = select_canonical_ref(
            valid_ds, img_dir, lms_dir, bbox_fn, geo, mask_ref_mouth, ref_mouth_mask)
    elif args.ref_mode == "random" and args.ref_pool > 0:
        t0 = time.time()
        picks = rng.sample(valid_ds, min(args.ref_pool, len(valid_ds)))
        for ridx in picks:
            rimg = cv2.imread(str(img_dir / f"{ridx}.jpg"))
            if rimg is None:
                continue
            rlms = read_landmarks(str(lms_dir / f"{ridx}.lms"))
            rcrop = crop_resize(rimg, bbox_fn(rlms), geo.crop_w, geo.crop_h)
            rin = rcrop[geo.border:geo.border + geo.inner_h,
                        geo.border:geo.border + geo.inner_w].copy()
            if mask_ref_mouth:
                rin = ref_mouth_mask(rin, rlms)
            ref_pool.append(rin)
        print(f"[ref] preloaded {len(ref_pool)} crops in {time.time() - t0:.1f}s")

    # ── ffmpeg 输出 ───────────────────────────────────────────────────
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if args.encoder == "nvenc":
        venc = ["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr",
                "-cq", str(args.crf), "-b:v", "0"]
    else:
        venc = ["-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf)]
    audio_src = args.audio_source or args.drive_audio
    if not audio_src and use_source:
        audio_src = args.source_video
    if not audio_src and (dataset / "aud.wav").is_file():
        audio_src = str(dataset / "aud.wav")

    cmd = [str(FFMPEG), "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}",
           "-r", ffmpeg_fps(src_fps), "-i", "-"]
    if audio_src:
        cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a:0"]
    else:
        cmd += ["-map", "0:v:0"]
    cmd += [*venc, "-pix_fmt", "yuv420p"]
    if audio_src:
        # 统一输出标准 48kHz 立体声 AAC，避免 22.05kHz 单声道等非常规音轨在部分播放器上异常
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest"]
    else:
        cmd += ["-an"]
    if out_w % 2 or out_h % 2:
        cmd += ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2"]
    cmd += ["-movflags", "+faststart", str(save_path)]
    print(f"[ffmpeg] {' '.join(cmd)}")
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # ── 主循环 ────────────────────────────────────────────────────────
    detail_w = detail_weight(geo.inner_w, geo.inner_h)
    lms_cache: dict[int, np.ndarray] = {}
    prof = {"read": 0.0, "prep": 0.0, "model": 0.0, "paste": 0.0, "write": 0.0}
    amp = torch.cuda.is_available()
    done = 0

    def get_lms(j: int) -> np.ndarray:
        if j not in lms_cache:
            p = lms_dir / f"{j}.lms"
            if not p.is_file():
                pos = bisect.bisect_left(valid_ds, j)
                if pos == 0:
                    j_use = valid_ds[0]
                elif pos >= len(valid_ds):
                    j_use = valid_ds[-1]
                else:
                    before, after = valid_ds[pos - 1], valid_ds[pos]
                    j_use = before if (j - before) <= (after - j) else after
                p = lms_dir / f"{j_use}.lms"
            lms_cache[j] = read_landmarks(str(p))
        return lms_cache[j]

    def interp_ds_lms(vidx_val: int) -> np.ndarray:
        if use_source:
            j0 = max(0, min(n_ds - 1, bisect.bisect_right(frame_indices, vidx_val) - 1))
            j1 = min(j0 + 1, n_ds - 1)
            i0, i1 = frame_indices[j0], frame_indices[j1]
            frac = (vidx_val - i0) / float(i1 - i0) if i1 > i0 else 0.0
            frac = float(np.clip(frac, 0.0, 1.0))
            lm = get_lms(j0)
            if j1 != j0:
                lm = lm * (1 - frac) + get_lms(j1) * frac
            return lm / frame_scale
        return get_lms(vidx_val).copy()

    def smooth_bbox_at(s_step: int, cur_lms: np.ndarray):
        """零相位滞后 3 帧对称平滑 bbox 宽高（位置仍严跟当前帧），消除 1px 缩放抖动。"""
        b_cur = bbox_fn(cur_lms)
        bw_cur = float(b_cur[2] - b_cur[0])
        bh_cur = float(b_cur[3] - b_cur[1])
        if n_out < 3:
            return b_cur
        ws, hs = [bw_cur * 0.6], [bh_cur * 0.6]
        for off in (-1, 1):
            ns = min(max(0, s_step + off), n_out - 1)
            if use_source:
                nv = ns % src_n if loop_video else ns
            else:
                period = max(1, 2 * (n_ds - 1))
                nv = ns % period
                if nv >= n_ds:
                    nv = period - nv
            nb = bbox_fn(interp_ds_lms(nv))
            ws.append(float(nb[2] - nb[0]) * 0.2)
            hs.append(float(nb[3] - nb[1]) * 0.2)
        sw = max(1, int(round(sum(ws))))
        sh = max(1, int(round(sum(hs))))
        cx = 0.5 * (b_cur[0] + b_cur[2])
        xmin = int(round(cx - sw * 0.5))
        ymin = int(b_cur[1])
        return xmin, ymin, xmin + sw, ymin + sh

    vidx_pos = 0
    with torch.no_grad():
        for s in range(n_out):
            t_a = time.time()
            if use_source:
                ret, frame = cap.read()
                if not ret:
                    if loop_video:
                        cap.release()
                        cap = cv2.VideoCapture(args.source_video)
                        vidx_pos = 0
                        ret, frame = cap.read()
                    if not ret:
                        print(f"[warn] 源视频在第 {s} 帧提前结束")
                        break
                vidx = vidx_pos
                vidx_pos += 1
                lms = interp_ds_lms(vidx)
                if frame.shape[1] != src_w or frame.shape[0] != src_h:
                    src_w, src_h = frame.shape[1], frame.shape[0]
            else:
                if n_ds > 1:
                    period = 2 * (n_ds - 1)
                    k_mod = s % period
                    vidx = k_mod if k_mod < n_ds else period - k_mod
                else:
                    vidx = 0
                img_path = img_dir / f"{vidx}.jpg"
                frame = cv2.imread(str(img_path))
                if frame is None:
                    print(f"[warn] 读取数据集帧失败: {img_path}")
                    break
                lms = interp_ds_lms(vidx)
            t_b = time.time()

            bbox = smooth_bbox_at(s, lms)
            mw = mouth_skip_weight(lms, bbox, geo)
            face_crop = crop_resize(frame, bbox, geo.crop_w, geo.crop_h)
            face_crop_ori = face_crop.copy()
            inner = face_crop[geo.border:geo.border + geo.inner_h,
                              geo.border:geo.border + geo.inner_w].copy()

            if canonical_ref is not None:
                ref_inner = canonical_ref
            elif args.ref_mode == "self":
                ref_inner = cv2.GaussianBlur(inner.copy(), (31, 31), 15)
                if mask_ref_mouth:
                    ref_inner = ref_mouth_mask(ref_inner, lms)
            elif ref_pool:
                ref_inner = ref_pool[rng.randrange(len(ref_pool))]
            else:
                if args.ref_mode == "fixed":
                    ridx = valid_ds[min(max(0, args.ref_index), len(valid_ds) - 1)]
                else:
                    ridx = rng.choice(valid_ds)
                rimg = cv2.imread(str(img_dir / f"{ridx}.jpg"))
                rlms = read_landmarks(str(lms_dir / f"{ridx}.lms"))
                rcrop = crop_resize(rimg, bbox_fn(rlms), geo.crop_w, geo.crop_h)
                ref_inner = rcrop[geo.border:geo.border + geo.inner_h,
                                  geo.border:geo.border + geo.inner_w].copy()
                if mask_ref_mouth:
                    ref_inner = ref_mouth_mask(ref_inner, rlms)

            t_prep = time.time()
            if input_mask_mode == "roi" and len(lms) >= 110:
                masked_in = mask_mouth_roi(inner, lms, bbox, geo, roi_cfg)
            else:
                masked_in = mask_mouth(inner.copy(), geo)
            img_concat = torch.cat([to_chw(ref_inner), to_chw(masked_in)],
                                   dim=0)[None].to(device)
            audio_idx = int(round(s / src_fps * 25.0))
            audio_idx = max(0, min(audio_feats.shape[0] - 1, audio_idx))
            audio = gather_audio(audio_feats, audio_idx, geo)[None].to(device)

            ctx = torch.amp.autocast("cuda") if amp else contextlib.nullcontext()
            with ctx:
                pred = net(img_concat, audio)[0]
            pred = (pred.float().cpu().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            t_c = time.time()

            if args.sharpen > 0:
                blur = cv2.GaussianBlur(pred, (0, 0), 1.2)
                pred = cv2.addWeighted(pred, 1 + args.sharpen, blur, -args.sharpen, 0)

            src_in = face_crop_ori[geo.border:geo.border + geo.inner_h,
                                   geo.border:geo.border + geo.inner_w]
            if args.detail > 0:
                hf = src_in.astype(np.float32) - cv2.GaussianBlur(src_in, (0, 0), 2.2)
                pred = np.clip(pred.astype(np.float32) + args.detail * hf * detail_w * mw,
                               0, 255).astype(np.uint8)

            if args.color_match > 0:
                pred = rim_color_match(pred, src_in, geo, args.color_match)

            face_crop_ori[geo.border:geo.border + geo.inner_h,
                          geo.border:geo.border + geo.inner_w] = pred
            xmin, ymin, xmax, ymax = [int(v) for v in bbox]
            cw, ch = max(1, xmax - xmin), max(1, ymax - ymin)
            face_resized = cv2.resize(face_crop_ori, (cw, ch),
                                      interpolation=cv2.INTER_CUBIC)
            fh, fw = frame.shape[:2]
            dx0, dy0 = max(0, xmin), max(0, ymin)
            dx1, dy1 = min(fw, xmax), min(fh, ymax)
            if dx1 > dx0 and dy1 > dy0:
                sx0, sy0 = dx0 - xmin, dy0 - ymin
                sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
                roi = frame[dy0:dy1, dx0:dx1]
                patch = face_resized[sy0:sy1, sx0:sx1]
                if args.blend == "soft" and len(lms) >= 110:
                    lms_roi = lms.copy()
                    lms_roi[:, 0] -= xmin
                    lms_roi[:, 1] -= ymin
                    full_alpha = (blend_mask(ch, cw, lms_roi, geo, roi_cfg).astype(np.float32) / 255.0)[..., None]
                    alpha = full_alpha[sy0:sy1, sx0:sx1]
                    fused = (patch.astype(np.float32) * alpha
                             + roi.astype(np.float32) * (1.0 - alpha))
                    frame[dy0:dy1, dx0:dx1] = fused.clip(0, 255).astype(np.uint8)
                else:
                    frame[dy0:dy1, dx0:dx1] = patch
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            t_d = time.time()
            if enc.stdin is None:
                break
            enc.stdin.write(frame.tobytes())
            t_e = time.time()

            prof["read"] += t_b - t_a
            prof["prep"] += t_prep - t_b
            prof["model"] += t_c - t_prep
            prof["paste"] += t_d - t_c
            prof["write"] += t_e - t_d
            done = s + 1
            if done % 50 == 0 or done == n_out:
                rate = done / max(1e-6, time.time() - t_start)
                print(f"  [infer] {done}/{n_out}  ({rate:.1f} fps)", flush=True)

    if cap is not None:
        cap.release()
    if enc.stdin:
        enc.stdin.close()
    rc = enc.wait()
    print(f"[ffmpeg rc] {rc}")
    if rc != 0:
        print(f"[error] ffmpeg 编码失败（encoder={args.encoder}），可改用 x264 重试")
        return 5
    if args.profile and done:
        msg = ", ".join(f"{k}={v / done * 1000:.1f}ms" for k, v in prof.items())
        print(f"[profile] frames={done} " + msg)
    print(f"[done] {save_path}")
    print(f"[elapsed] {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
