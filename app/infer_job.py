"""推理任务包装器：音频转码 → Wav2Lip512 特征 → 统一推理脚本。

把耗时的音频准备和逐帧生成放在同一个子进程里，EchoFace 只需启动一次任务，
日志/进度就能连续显示。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
from config import (  # noqa: E402
    CACHE_DIR, FFMPEG, INFER_NATIVE, PIPELINE_DIR, WAV2LIP_FEAT, WAV2LIP_ONNX,
)

INFER = INFER_NATIVE
CACHE = CACHE_DIR


def log(msg: str) -> None:
    print(msg, flush=True)


def run_stream(cmd: list[str], cwd: Path | None = None) -> int:
    log(f"[cmd] {' '.join(str(c) for c in cmd)}")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(
        [str(c) for c in cmd], cwd=str(cwd or APP_DIR), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, bufsize=0, env=env,
        creationflags=0x08000000 if os.name == "nt" else 0,
    )
    assert proc.stdout is not None
    buf = b""
    while True:
        chunk = proc.stdout.read(4096)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf or b"\r" in buf:
            idxs = [i for i in (buf.find(b"\n"), buf.find(b"\r")) if i >= 0]
            idx = min(idxs)
            line, buf = buf[:idx], buf[idx + 1:]
            text = line.decode("utf-8", "replace").rstrip()
            if text:
                log(text)
    if buf:
        text = buf.decode("utf-8", "replace").strip()
        if text:
            log(text)
    return proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser("EchoFace inference job")
    ap.add_argument("--variant", required=True, choices=["168", "256", "328"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--source_video", default="")
    ap.add_argument("--audio_input", default="",
                    help="用户上传/选择的驱动音频；留空则只使用数据集特征 / 源视频音轨")
    ap.add_argument("--ref_mode", default="auto")
    ap.add_argument("--ref_index", type=int, default=0)
    ap.add_argument("--ref_pool", type=int, default=32)
    ap.add_argument("--sharpen", type=float, default=0.0)
    ap.add_argument("--detail", type=float, default=0.0)
    ap.add_argument("--color_match", type=float, default=1.0)
    ap.add_argument("--blend", default="soft")
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--out_width", type=int, default=0)
    ap.add_argument("--encoder", default="nvenc")
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()

    # 统一转绝对路径：子进程 cwd 与本脚本不同，相对路径会失效
    for name in ("dataset", "checkpoint", "save_path", "source_video", "audio_input"):
        val = getattr(args, name, "")
        if val:
            setattr(args, name, str(Path(val).expanduser().resolve()))

    t0 = time.time()
    work = CACHE / f"infer_{time.strftime('%m%d_%H%M%S')}"
    work.mkdir(parents=True, exist_ok=True)
    extra: list[str] = []

    if args.audio_input:
        log("[stage] 1/3 驱动音频转码为 16kHz mono WAV")
        src_audio = Path(args.audio_input)
        if not src_audio.is_file():
            log(f"[error] 音频不存在: {src_audio}")
            return 2
        wav = work / "drive.wav"
        rc = run_stream([str(FFMPEG), "-y", "-v", "error", "-i", str(src_audio),
                         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                         str(wav)])
        if rc != 0:
            log(f"[error] 音频转码失败 rc={rc}")
            return rc or 3

        log("[stage] 2/3 提取 Wav2Lip512 音频特征")
        npy = work / "drive_wav2lip512.npy"
        onnx = WAV2LIP_ONNX
        rc = run_stream([sys.executable, "-u", str(WAV2LIP_FEAT),
                         "--wav", str(wav), "--out", str(npy),
                         "--onnx_path", str(onnx)], PIPELINE_DIR)
        if rc != 0 or not npy.is_file():
            log(f"[error] 音频特征提取失败 rc={rc}")
            return rc or 4
        import numpy as np

        feats = np.load(npy)
        log(f"[audio] features shape={feats.shape} 时长≈{feats.shape[0] / 25.0:.2f}s")
        # 输出音轨使用用户原始音频（保留原始采样率/音质），仅特征提取用 16k 转码 wav
        extra = ["--drive_audio", str(wav), "--audio_feat", str(npy),
                 "--audio_source", str(src_audio)]
    else:
        dataset = Path(args.dataset)
        feat = dataset / "aud_wav2lip512.npy"
        if feat.is_file():
            extra = ["--audio_feat", str(feat)]
        log("[audio] 未提供外部音频：使用数据集特征 + 源视频音轨")

    log("[stage] 3/3 逐帧生成与贴回")
    cmd = [sys.executable, "-u", str(INFER), "--variant", args.variant,
           "--dataset", str(args.dataset), "--checkpoint", str(args.checkpoint),
           "--save_path", str(args.save_path),
           "--ref_mode", args.ref_mode, "--ref_index", str(args.ref_index),
           "--ref_pool", str(args.ref_pool), "--sharpen", str(args.sharpen),
           "--detail", str(args.detail), "--color_match", str(args.color_match),
           "--blend", args.blend, "--max_frames", str(args.max_frames),
           "--out_width", str(args.out_width), "--encoder", args.encoder,
           "--crf", str(args.crf)]
    if args.source_video:
        cmd += ["--source_video", str(args.source_video)]
    if args.profile:
        cmd.append("--profile")
    cmd += extra
    rc = run_stream(cmd, APP_DIR)
    log(f"[elapsed] total {time.time() - t0:.1f}s")
    log(f"[summary] {json.dumps({'output': args.save_path, 'returncode': rc})}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
