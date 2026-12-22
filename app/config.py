"""EchoFace 全局配置与路径解析（独立项目版）。

目录约定（完全自包含、可任意拷贝到独立目录运行）：
  EchoFace/app/        服务端与前端
  EchoFace/pipeline/   自包含的 EchoFace 168/256/328 训练与预处理代码
  EchoFace/assets/     必需权重（Wav2Lip512 ONNX / PFLD / mean_face / InsightFace buffalo_l）
  EchoFace/tools/      内置 FFmpeg / FFprobe 可执行文件
  EchoFace/runtime/    上传、缓存、日志
  EchoFace/data/       默认数据根（dataset / checkpoint / result）

路径解析优先级（均不硬编码本机盘符）：
  data_root        : ECHOFACE_DATA_ROOT > settings.json["data_root"] > EchoFace/data
  python           : ECHOFACE_PYTHON > settings.json["python"] > EchoFace/env/python.exe > sys.executable
  ffmpeg           : ECHOFACE_FFMPEG > settings.json["ffmpeg"] > EchoFace/tools/ffmpeg/bin/ffmpeg.exe > PATH > ../ffmpeg
  insightface_root : ECHOFACE_INSIGHTFACE > settings.json["insightface_root"] > EchoFace/assets/insightface > ../pretrained_models/insightface
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ECHOFACE_ROOT = APP_DIR.parent
PIPELINE_DIR = ECHOFACE_ROOT / "pipeline" / "echoface"
ASSETS_DIR = ECHOFACE_ROOT / "assets"
TOOLS_DIR = ECHOFACE_ROOT / "tools"
RUNTIME_DIR = ECHOFACE_ROOT / "runtime"
LOCAL_DATA_DIR = ECHOFACE_ROOT / "data"
STATIC_DIR = APP_DIR / "static"

PROJECT_ROOT = ECHOFACE_ROOT


def _read_settings() -> dict:
    path = ECHOFACE_ROOT / "settings.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


_SETTINGS = _read_settings()


def _resolve_path_setting(env_key: str, setting_key: str) -> Path | None:
    raw = os.environ.get(env_key, "").strip() or str(_SETTINGS.get(setting_key, "")).strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = ECHOFACE_ROOT / p
    return p.resolve()


def _resolve_data_root() -> Path:
    configured = _resolve_path_setting("ECHOFACE_DATA_ROOT", "data_root")
    if configured is not None:
        return configured
    return LOCAL_DATA_DIR.resolve()


def _resolve_python() -> Path:
    configured = _resolve_path_setting("ECHOFACE_PYTHON", "python")
    if configured is not None and configured.is_file():
        return configured
    local_env = ECHOFACE_ROOT / "env" / ("python.exe" if os.name == "nt" else "bin/python")
    if local_env.is_file():
        return local_env.resolve()
    return Path(sys.executable).resolve()


def _resolve_ffmpeg() -> Path:
    configured = _resolve_path_setting("ECHOFACE_FFMPEG", "ffmpeg")
    if configured is not None:
        return configured
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    bundled = TOOLS_DIR / "ffmpeg" / "bin" / exe
    if bundled.is_file():
        return bundled.resolve()
    which = shutil.which("ffmpeg")
    if which:
        return Path(which).resolve()
    sibling = ECHOFACE_ROOT.parent / "ffmpeg" / "bin" / exe
    if sibling.is_file():
        return sibling.resolve()
    return bundled.resolve()


def _resolve_insightface() -> Path:
    configured = _resolve_path_setting("ECHOFACE_INSIGHTFACE", "insightface_root")
    if configured is not None:
        return configured
    bundled = ASSETS_DIR / "insightface"
    if (bundled / "models" / "buffalo_l").is_dir():
        return bundled.resolve()
    sibling = ECHOFACE_ROOT.parent / "pretrained_models" / "insightface"
    if (sibling / "models" / "buffalo_l").is_dir():
        return sibling.resolve()
    return bundled.resolve()


DATA_ROOT = _resolve_data_root()

DATASET_DIR = DATA_ROOT / "dataset"
CHECKPOINT_DIR = DATA_ROOT / "checkpoint"
RESULT_DIR = DATA_ROOT / "result"

UPLOADS_DIR = RUNTIME_DIR / "uploads"
CACHE_DIR = RUNTIME_DIR / "cache"
LOGS_DIR = RUNTIME_DIR / "logs"

# 兼容旧模块里的 ROOT 命名：ROOT=数据根
ROOT = DATA_ROOT

# ── 运行时与工具依赖 ─────────────────────────────────────────────────────
PYTHON = _resolve_python()
FFMPEG = _resolve_ffmpeg()
FFPROBE = FFMPEG.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
if not FFPROBE.is_file():
    _which_probe = shutil.which("ffprobe")
    if _which_probe:
        FFPROBE = Path(_which_probe).resolve()

INSIGHTFACE_ROOT = _resolve_insightface()

WAV2LIP_ONNX = ASSETS_DIR / "model_a_general.onnx"
PFLD_CKPT = ASSETS_DIR / "checkpoint_epoch_335.pth.tar"
MEAN_FACE = ASSETS_DIR / "mean_face.txt"

# ── 管线脚本 ────────────────────────────────────────────────────────────
TRAIN_168 = PIPELINE_DIR / "train" / "train.py"
TRAIN_328 = PIPELINE_DIR / "train" / "train_328_modern.py"
TRAIN_256 = PIPELINE_DIR / "train" / "train_256_modern.py"
BUILD_DATASET = PIPELINE_DIR / "preprocessing" / "build_dataset_video.py"
PRECOMPUTE_CROPS = PIPELINE_DIR / "preprocessing" / "precompute_face_crops.py"
PRECOMPUTE_CROPS_168 = PIPELINE_DIR / "preprocessing" / "precompute_face_crops_168.py"
WAV2LIP_FEAT = PIPELINE_DIR / "data_utils" / "wav2lip_onnx.py"

INFER_NATIVE = APP_DIR / "infer_native.py"
PREPROCESS_PIPELINE = APP_DIR / "preprocess_pipeline.py"
INFER_JOB = APP_DIR / "infer_job.py"

SAFE_ROOTS = tuple(dict.fromkeys((str(ECHOFACE_ROOT.resolve()), str(DATA_ROOT.resolve()))))

# ── 分辨率变体 ──────────────────────────────────────────────────────────
VARIANTS: dict[str, dict] = {
    "168": {
        "key": "168",
        "label": "168 轻量线",
        "sub": "crop 168 · inner 160 · 同 328 损失配方",
        "train_script": str(TRAIN_168),
        "defaults": {
            "epochs": 120,
            "batchsize": 16,
            "lr": 1e-3,
            "num_workers": 4,
            "t_max": 40,
            "ema_decay": 0.999,
            "mouth_weight": 4.0,
            "temporal_weight": 0.5,
            "temporal_mouth_weight": 4.0,
            "perceptual_weight": 0.01,
            "save_every": 10,
            "sample_every": 1,
        },
        "crop": 168,
        "inner": 160,
        "note": "速度快、显存低；损失已同步 328（嘴部 ROI + 时序 + 梯度 + 感知）。",
    },
    "256": {
        "key": "256",
        "label": "256 均衡线",
        "sub": "crop 264×264 · inner 256×256 · 5 层 UNet",
        "train_script": str(TRAIN_256),
        "defaults": {
            "epochs": 120,
            "batchsize": 12,
            "lr": 5e-4,
            "num_workers": 4,
            "t_max": 40,
            "ema_decay": 0.999,
            "mouth_weight": 4.0,
            "temporal_weight": 0.5,
            "temporal_mouth_weight": 4.0,
            "perceptual_weight": 0.01,
            "save_every": 5,
            "sample_every": 5,
        },
        "crop": 264,
        "inner": 256,
        "note": "264 方形裁剪，细节/显存/速度折中；适合 1080p 源脸约 200px。",
    },
    "328": {
        "key": "328",
        "label": "328 高画质线",
        "sub": "crop 328×456 · inner 320×448 · 5 层 UNet",
        "train_script": str(TRAIN_328),
        "defaults": {
            "epochs": 120,
            "batchsize": 8,
            "lr": 5e-4,
            "num_workers": 4,
            "t_max": 40,
            "ema_decay": 0.999,
            "mouth_weight": 4.0,
            "temporal_weight": 0.5,
            "temporal_mouth_weight": 4.0,
            "perceptual_weight": 0.01,
            "save_every": 5,
            "sample_every": 20,
        },
        "crop": 328,
        "inner": 320,
        "note": "当前画质最好的一条线（矩形裁剪覆盖下巴/脖子 + 嘴部 ROI 损失）。",
    },
}

CROP_PRESETS = {
    "rect": {"label": "328×456 矩形（推荐）", "crop_w": 328, "crop_h": 456},
    "square": {"label": "328×328 方形（旧配方）", "crop_w": 328, "crop_h": 328},
}

HOST = os.environ.get("ECHOFACE_HOST", "127.0.0.1")
PORT = int(os.environ.get("ECHOFACE_PORT", "7888"))
APP_NAME = "EchoFace"


def ensure_dirs() -> None:
    for p in (UPLOADS_DIR, CACHE_DIR, LOGS_DIR, DATASET_DIR, CHECKPOINT_DIR, RESULT_DIR):
        p.mkdir(parents=True, exist_ok=True)


def py_run(script: Path, *args: str) -> list[str]:
    return [str(PYTHON), "-u", str(script), *args]
