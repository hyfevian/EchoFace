"""环境自检：依赖、GPU、FFmpeg、模型资产、磁盘。

设计原则：
* 所有检查都容错，任何一项失败只标记为 fail/warn，不抛出。
* torch 首次 import 较慢（~2s），结果缓存 60 秒，避免每次刷新页面都重新加载。
* 中文 label + 修复建议（hint），前端直接展示。
"""
from __future__ import annotations

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from config import (
    CHECKPOINT_DIR,
    FFMPEG,
    FFPROBE,
    INSIGHTFACE_ROOT,
    MEAN_FACE,
    PFLD_CKPT,
    PYTHON,
    RESULT_DIR,
    ROOT,
    WAV2LIP_ONNX,
)

_CACHE: dict = {"at": 0.0, "data": None}
_CACHE_TTL = 60.0


def _item(cid: str, group: str, label: str, status: str, value: str = "",
          hint: str = "") -> dict:
    return {"id": cid, "group": group, "label": label, "status": status,
            "value": value, "hint": hint}


def _human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{int(n)}B"
        n /= 1024
    return f"{n:.1f}TB"


def _run(cmd: list[str], timeout: int = 15) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as e:  # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}"


def _check_ffmpeg(items: list[dict]) -> dict:
    out: dict = {}
    if FFMPEG.is_file():
        rc, txt = _run([str(FFMPEG), "-hide_banner", "-version"])
        ver = ""
        for line in txt.splitlines():
            if line.lower().startswith("ffmpeg version"):
                ver = line.strip()
                break
        items.append(_item("ffmpeg", "媒体", "FFmpeg 可执行文件", "pass" if rc == 0 else "warn",
                           ver or str(FFMPEG),
                           "" if rc == 0 else "ffmpeg.exe 无法运行，检查是否被杀毒软件拦截"))
        out["ffmpeg"] = str(FFMPEG)
        out["ffmpeg_version"] = ver
    else:
        items.append(_item("ffmpeg", "媒体", "FFmpeg 可执行文件", "fail",
                           f"未找到 {FFMPEG}",
                           "把 ffmpeg.exe 放到 EchoFace/tools/ffmpeg/bin/ 下，或通过 ECHOFACE_FFMPEG / settings.json 指定"))

    if FFPROBE.is_file():
        items.append(_item("ffprobe", "媒体", "FFprobe 可执行文件", "pass", str(FFPROBE)))
    else:
        items.append(_item("ffprobe", "媒体", "FFprobe 可执行文件", "warn", "未找到",
                           "不影响训练；无法自动探测视频时长，建议与 ffmpeg 一起放置"))

    # NVENC 实际可用性测试（比只看编码器列表可靠）
    if FFMPEG.is_file():
        rc, _ = _run([str(FFMPEG), "-hide_banner", "-loglevel", "error",
                      "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.1",
                      "-c:v", "h264_nvenc", "-f", "null", "-"], timeout=25)
        if rc == 0:
            items.append(_item("nvenc", "媒体", "NVENC 硬件编码", "pass", "可用（推理默认走 nvenc）"))
            out["nvenc"] = True
        else:
            items.append(_item("nvenc", "媒体", "NVENC 硬件编码", "warn", "不可用，将回退 libx264",
                               "显卡驱动过旧或编码器被占用；不影响功能，只是编码稍慢"))
            out["nvenc"] = False
    out["disk"] = None
    try:
        usage = shutil.disk_usage(str(ROOT))
        free_gb = usage.free / 1024 ** 3
        total_gb = usage.total / 1024 ** 3
        status = "pass" if free_gb > 30 else ("warn" if free_gb > 10 else "fail")
        items.append(_item("disk", "存储", "项目盘可用空间", status,
                           f"{free_gb:.1f} GB / {total_gb:.1f} GB",
                           "训练一次 328 数据集 + ckpt 通常需要 5~15 GB" if status != "pass" else ""))
        out["disk"] = {"free_gb": round(free_gb, 1), "total_gb": round(total_gb, 1)}
    except Exception:  # noqa: BLE001
        pass
    return out


def _check_models(items: list[dict]) -> dict:
    out: dict = {}
    if WAV2LIP_ONNX.is_file():
        items.append(_item("wav2lip", "模型资产", "Wav2Lip512 音频编码器", "pass",
                           f"{WAV2LIP_ONNX.name} · {_human_size(WAV2LIP_ONNX.stat().st_size)}"))
        out["wav2lip"] = str(WAV2LIP_ONNX)
    else:
        items.append(_item("wav2lip", "模型资产", "Wav2Lip512 音频编码器", "fail",
                           "缺少 EchoFace/assets/model_a_general.onnx",
                           "把 model_a_general.onnx 放到 EchoFace/assets/ 下"))

    buffalo_dir = INSIGHTFACE_ROOT / "models" / "buffalo_l"
    onnx_files = sorted(buffalo_dir.glob("*.onnx")) if buffalo_dir.is_dir() else []
    if onnx_files:
        total = sum(f.stat().st_size for f in onnx_files)
        items.append(_item("insightface", "模型资产", "InsightFace buffalo_l", "pass",
                           f"{len(onnx_files)} 个 ONNX · {_human_size(total)}"))
        out["insightface"] = str(buffalo_dir)
    else:
        items.append(_item("insightface", "模型资产", "InsightFace buffalo_l", "fail",
                           f"未找到 {buffalo_dir}",
                           "预处理用人脸检测器；可从 insightface 官方包自动下载到该目录"))

    if PFLD_CKPT.is_file() and MEAN_FACE.is_file():
        items.append(_item("pfld", "模型资产", "PFLD 110 点关键点模型", "pass",
                           f"{PFLD_CKPT.name} · {_human_size(PFLD_CKPT.stat().st_size)}"))
        out["pfld"] = str(PFLD_CKPT)
    else:
        items.append(_item("pfld", "模型资产", "PFLD 110 点关键点模型", "fail",
                           "checkpoint_epoch_335.pth.tar 或 mean_face.txt 缺失",
                           "位于 EchoFace/assets/，缺少它无法生成 landmarks"))

    # VGG19 预训练权重缓存（感知损失首次训练会下载）
    cache_dir = Path(os.path.expanduser("~")) / ".cache" / "torch" / "hub" / "checkpoints"
    vgg = sorted(glob.glob(str(cache_dir / "vgg19*.pth")))
    if vgg:
        items.append(_item("vgg19", "模型资产", "VGG19 感知损失权重", "pass",
                           os.path.basename(vgg[0])))
    else:
        items.append(_item("vgg19", "模型资产", "VGG19 感知损失权重", "warn",
                           "本地缓存不存在（约 550MB）",
                           "首次训练会自动下载；离线环境请提前放进 ~/.cache/torch/hub/checkpoints/"))
    return out


def _check_runtime(items: list[dict]) -> dict:
    out: dict = {
        "python": str(PYTHON),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    if PYTHON.is_file():
        items.append(_item("python", "运行时", "项目 Python 解释器", "pass",
                           f"{PYTHON}  (Python {platform.python_version()})"))
    else:
        items.append(_item("python", "运行时", "项目 Python 解释器", "fail",
                           f"未找到 {PYTHON}",
                           "设置 ECHOFACE_PYTHON / settings.json 指向可用的 Python 解释器"))

    mods = {}
    for name in ("torch", "torchvision", "cv2", "numpy", "onnxruntime", "insightface"):
        try:
            mod = __import__(name)
            mods[name] = getattr(mod, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            mods[name] = None
            items.append(_item(f"mod-{name}", "运行时", f"Python 包 {name}", "fail",
                               f"{type(e).__name__}: {e}", "按 EchoFace/requirements.txt 在当前 Python 环境中安装该依赖"))
    for name in ("torch", "torchvision", "cv2", "numpy", "onnxruntime", "insightface"):
        if mods.get(name):
            items.append(_item(f"mod-{name}", "运行时", f"Python 包 {name}", "pass", str(mods[name])))
    out["modules"] = mods
    return out


def _check_gpu(items: list[dict]) -> dict:
    out: dict = {"cuda": False}
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode("utf-8", "replace")
        if count:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            out.update({
                "cuda": True, "gpu": name, "driver": driver,
                "vram_total_mb": round(mem.total / 1024 ** 2),
                "vram_used_mb": round(mem.used / 1024 ** 2),
                "gpu_util": util.gpu, "gpu_count": count,
            })
            items.append(_item("gpu", "GPU", "NVIDIA 显卡", "pass",
                               f"{name} · {round(mem.total / 1024 ** 2)}MB · driver {driver}"))
        pynvml.nvmlShutdown()
    except Exception as e:  # noqa: BLE001
        items.append(_item("gpu-driver", "GPU", "NVIDIA 驱动", "warn",
                           f"pynvml 读取失败：{type(e).__name__}", "安装最新 NVIDIA 驱动"))

    try:
        import torch

        if torch.cuda.is_available():
            dev = torch.cuda.get_device_properties(0)
            out.update({
                "cuda": True,
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "gpu": dev.name,
                "vram_total_mb": round(dev.total_memory / 1024 ** 2),
                "capability": f"{dev.major}.{dev.minor}",
            })
            items.append(_item("torch-cuda", "GPU", "PyTorch CUDA", "pass",
                               f"torch {torch.__version__} · CUDA {torch.version.cuda} · "
                               f"{dev.name} · {round(dev.total_memory / 1024 ** 2)}MB"))
        else:
            items.append(_item("torch-cuda", "GPU", "PyTorch CUDA", "fail",
                               f"torch {torch.__version__} 检测不到 CUDA",
                               "当前训练/推理会退化到 CPU，速度慢 20 倍以上；请检查 CUDA 版 torch"))
    except Exception as e:  # noqa: BLE001
        items.append(_item("torch-cuda", "GPU", "PyTorch CUDA", "fail",
                           f"{type(e).__name__}: {e}", "检查当前 Python 环境中的 PyTorch CUDA 安装"))
    return out


def run_checks(force: bool = False) -> dict:
    now = time.time()
    if not force and _CACHE["data"] and now - _CACHE["at"] < _CACHE_TTL:
        data = dict(_CACHE["data"])
        data["cached"] = True
        data["age_s"] = round(now - _CACHE["at"], 1)
        return data

    t0 = time.time()
    items: list[dict] = []
    runtime = _check_runtime(items)
    gpu = _check_gpu(items)
    media = _check_ffmpeg(items)
    models = _check_models(items)

    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        items.append(_item("ram", "存储", "系统内存", "pass",
                           f"{vm.total / 1024 ** 3:.1f} GB（可用 {vm.available / 1024 ** 3:.1f} GB）"))
        items.append(_item("cpu", "存储", "CPU 逻辑核心", "pass",
                           f"{psutil.cpu_count(logical=True)} 核"))
    except Exception:  # noqa: BLE001
        pass

    for d, label in ((CHECKPOINT_DIR, "权重输出目录"), (RESULT_DIR, "推理输出目录")):
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / ".__echoface_write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            items.append(_item(f"write-{d.name}", "存储", f"{label}可写", "pass", str(d)))
        except Exception as e:  # noqa: BLE001
            items.append(_item(f"write-{d.name}", "存储", f"{label}可写", "fail",
                               f"{type(e).__name__}: {e}", "检查目录权限"))

    counts = {"pass": 0, "warn": 0, "fail": 0}
    for it in items:
        counts[it["status"]] = counts.get(it["status"], 0) + 1

    data = {
        "ok": counts["fail"] == 0,
        "status": "ok" if counts["fail"] == 0 and counts["warn"] == 0 else
                  ("fail" if counts["fail"] else "warn"),
        "summary": counts,
        "items": items,
        "system": {**runtime, **{"gpu": gpu, "media": media, "models": models}},
        "elapsed_ms": round((time.time() - t0) * 1000),
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cached": False,
    }
    _CACHE.update({"at": now, "data": data})
    return data


if __name__ == "__main__":  # 命令行自检
    print(json.dumps(run_checks(force=True), ensure_ascii=False, indent=2))
