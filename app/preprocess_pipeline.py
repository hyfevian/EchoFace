"""EchoFace 一键预处理流水线（由工作台以子进程启动）。

阶段：
  1/4 25fps 抽帧 + 音频 + Wav2Lip512 特征 + InsightFace/PFLD110 关键点
  2/4 写入裁剪几何与输入遮罩配置
  3/4 预计算人脸裁剪图（168 输出 face_crop_168/，256 输出 face_crop_264/，328 输出 face_crop[_H]/）
  4/4 生成关键点质检拼图 _qc_landmarks.jpg

所有子步骤都以当前 Python 解释器启动，输出逐行透传给工作台日志。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from config import DATASET_DIR, PIPELINE_DIR

BUILD = PIPELINE_DIR / "preprocessing" / "build_dataset_video.py"
CROPS = PIPELINE_DIR / "preprocessing" / "precompute_face_crops.py"
CROPS_168 = PIPELINE_DIR / "preprocessing" / "precompute_face_crops_168.py"
CROPS_256 = PIPELINE_DIR / "preprocessing" / "precompute_face_crops_256.py"
DATASET_ROOT = DATASET_DIR

sys.path.insert(0, str(PIPELINE_DIR))
sys.path.insert(0, str(PIPELINE_DIR / "datasets"))
sys.path.insert(0, str(PIPELINE_DIR / "models"))


def log(msg: str) -> None:
    print(msg, flush=True)


def stage(idx: int, total: int, title: str) -> None:
    log(f"[stage] {idx}/{total} {title}")


def run_stream(cmd: list[str], cwd: Path) -> int:
    log(f"[cmd] {' '.join(str(c) for c in cmd)}")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(
        [str(c) for c in cmd], cwd=str(cwd), stdout=subprocess.PIPE,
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
            idx_n = buf.find(b"\n")
            idx_r = buf.find(b"\r")
            idxs = [i for i in (idx_n, idx_r) if i >= 0]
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


def count(folder: Path, ext: str) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for f in os.scandir(folder) if f.name.endswith(ext))


def write_geo(out_dir: Path, crop_w: int, crop_h: int) -> None:
    path = out_dir / "crop_coords.json"
    meta = {}
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    meta["crop_w"] = int(crop_w)
    meta["crop_h"] = int(crop_h)
    # 训练/推理分布一致：当前帧仍用较大 mask_rect（防止从同帧周围皮肤 inpaint 口型、
    # 忽略音频），参考帧嘴部遮罩（避免复制参考嘴）；最终贴回用嘴部 ROI 羽化（推理端）。
    meta["mask_ref_mouth"] = True
    meta["input_mask"] = "rect"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    log(f"[geo] crop={crop_w}x{crop_h} input_mask=rect mask_ref_mouth=true -> crop_coords.json")


def make_qc_sheet(out_dir: Path, variant: str, crop_w: int, crop_h: int) -> Path | None:
    """抽 6 帧画关键点 + 裁剪框，拼成一张图供人工核验。"""
    try:
        img_dir = out_dir / "full_body_img"
        lms_dir = out_dir / "landmarks"
        n = count(img_dir, ".jpg")
        if n == 0:
            return None
        if variant == "328":
            from datasetsss_328_roi import (  # type: ignore
                Geo, compute_face_bbox_geo, read_landmarks,
            )

            geo = Geo(crop_w=crop_w, crop_h=crop_h)

            def bbox_of(lms):
                return compute_face_bbox_geo(lms, geo)
        elif variant == "256":
            from datasetsss_256_roi import (  # type: ignore
                GEO, compute_face_bbox_geo, read_landmarks,
            )

            def bbox_of(lms):
                return compute_face_bbox_geo(lms, GEO)
        else:
            from face_utils import compute_face_bbox, read_landmarks  # type: ignore

            def bbox_of(lms):
                return compute_face_bbox(lms)

        idxs = np.linspace(0, n - 1, min(6, n)).astype(int)
        thumbs = []
        for i in idxs:
            img = cv2.imread(str(img_dir / f"{i}.jpg"))
            if img is None:
                continue
            lms_path = lms_dir / f"{i}.lms"
            if not lms_path.is_file():
                continue
            lms = read_landmarks(str(lms_path))
            vis = img.copy()
            for x, y in lms:
                cv2.circle(vis, (int(x), int(y)), 2, (60, 240, 120), -1, cv2.LINE_AA)
            x0, y0, x1, y1 = bbox_of(lms)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (60, 220, 255), 2)
            cv2.putText(vis, f"#{i}", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (60, 220, 255), 2, cv2.LINE_AA)
            h, w = vis.shape[:2]
            scale = 360.0 / max(1, w)
            thumbs.append(cv2.resize(vis, (360, max(1, int(h * scale))),
                                     interpolation=cv2.INTER_AREA))
        if not thumbs:
            return None
        hh = max(t.shape[0] for t in thumbs)
        thumbs = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, 0)
                  for t in thumbs]
        while len(thumbs) % 3:
            thumbs.append(np.zeros_like(thumbs[0]))
        rows = [np.hstack(thumbs[i:i + 3]) for i in range(0, len(thumbs), 3)]
        sheet = np.vstack(rows)
        path = out_dir / "_qc_landmarks.jpg"
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        log(f"[qc] 关键点质检图 -> {path}")
        return path
    except Exception as e:  # noqa: BLE001
        log(f"[qc] 质检图生成失败（不影响训练）：{type(e).__name__}: {e}")
        return None


def main() -> int:
    ap = argparse.ArgumentParser("EchoFace preprocess pipeline")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--variant", default="328", choices=["168", "256", "328"])
    ap.add_argument("--crop_preset", default="rect", choices=["rect", "square"])
    ap.add_argument("--frame_scale", type=float, default=1.0)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--skip_frames", action="store_true")
    ap.add_argument("--skip_audio", action="store_true")
    ap.add_argument("--skip_landmarks", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no_face_crops", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    video = Path(args.video).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not video.is_file():
        log(f"[error] 视频不存在：{video}")
        return 2
    if DATASET_ROOT.resolve() not in out_dir.parents and out_dir != DATASET_ROOT.resolve():
        log(f"[error] 输出目录必须位于 {DATASET_ROOT} 下：{out_dir}")
        return 2

    crop_w = crop_h = 168
    if args.variant == "256":
        crop_w = crop_h = 264
    elif args.variant == "328":
        crop_w, crop_h = (328, 456) if args.crop_preset == "rect" else (328, 328)

    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            log(f"[error] 数据集目录已存在：{out_dir}（勾选覆盖或换个名字）")
            return 3
        log(f"[clean] 覆盖模式，删除旧目录 {out_dir}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 1/4 抽帧 + 音频 + 特征 + 关键点 ────────────────────────────────
    stage(1, 4, "25fps 抽帧 / 音频特征 / PFLD110 关键点")
    cmd = [sys.executable, "-u", str(BUILD), "--video", str(video),
           "--out_dir", str(out_dir), "--frame_scale", str(args.frame_scale),
           "--max_frames", str(args.max_frames)]
    if args.skip_frames:
        cmd.append("--skip_frames")
    if args.skip_audio:
        cmd.append("--skip_audio")
    if args.skip_landmarks:
        cmd.append("--skip_landmarks")
    rc = run_stream(cmd, PIPELINE_DIR)
    if rc != 0:
        log(f"[error] 数据构建失败 rc={rc}")
        return rc

    frames = count(out_dir / "full_body_img", ".jpg")
    lms = count(out_dir / "landmarks", ".lms")
    log(f"[check] frames={frames} landmarks={lms}")
    if frames == 0:
        log("[error] 没有抽到任何帧")
        return 4
    if not args.skip_landmarks and lms < frames:
        log(f"[warn] 有 {frames - lms} 帧关键点缺失（检测失败），训练会自动跳过这些帧")

    # ── 2/4 裁剪几何 ──────────────────────────────────────────────────
    stage(2, 4, f"写入裁剪几何 {crop_w}x{crop_h}")
    write_geo(out_dir, crop_w, crop_h)

    # ── 3/4 预计算人脸裁剪（168/328 都做，加速训练） ────────────────
    stage(3, 4, "预计算人脸裁剪图")
    if args.no_face_crops:
        log("[skip] 已关闭人脸裁剪预计算，训练会逐帧从原图裁剪")
    else:
        script = CROPS_168 if args.variant == "168" else (CROPS_256 if args.variant == "256" else CROPS)
        rc = run_stream([sys.executable, "-u", str(script),
                         "--dataset_dir", str(out_dir), "--workers", "8"], PIPELINE_DIR)
        if rc != 0:
            log(f"[warn] 人脸裁剪预计算失败 rc={rc}，训练会退化为逐帧裁剪（更慢但可跑）")

    # ── 4/4 质检图 ────────────────────────────────────────────────────
    stage(4, 4, "生成关键点质检图")
    qc = make_qc_sheet(out_dir, args.variant, crop_w, crop_h)

    feats = out_dir / "aud_wav2lip512.npy"
    feat_shape = None
    if feats.is_file():
        try:
            feat_shape = list(np.load(feats, mmap_mode="r").shape)
        except Exception:  # noqa: BLE001
            feat_shape = None
    summary = {
        "dataset": str(out_dir),
        "variant": args.variant,
        "crop": [crop_w, crop_h],
        "frames": frames,
        "landmarks": lms,
        "face_crops": max(
            [count(sub, ".jpg") for sub in out_dir.glob("face_crop*") if sub.is_dir()]
            or [0]),
        "feature_shape": feat_shape,
        "qc_sheet": str(qc) if qc else "",
        "elapsed_s": round(time.time() - t0, 1),
    }
    log(f"[summary] {json.dumps(summary, ensure_ascii=False)}")
    log(f"[done] {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
