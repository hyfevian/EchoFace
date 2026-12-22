"""从单个视频构建 25fps 训练数据集（EchoFace 管线）。

产出（与 datasetsss_328.py 期望的目录结构一致）：
  <out_dir>/full_body_img/{i}.jpg   25fps 抽帧（可选缩放，默认 0.5）
  <out_dir>/landmarks/{i}.lms       PFLD 110 点（相对缩放后的帧坐标）
  <out_dir>/aud.wav                 16kHz mono
  <out_dir>/aud_wav2lip512.npy      wav2lip512 音频特征（25fps）
  <out_dir>/crop_coords.json        帧映射 + 原始视频信息（用于原分辨率贴回推理）

人脸检测：InsightFace buffalo_l（detection only，CPU）→ 方形人脸框
关键点   ：PFLD_GhostOne（CUDA）110 点，与 compute_face_bbox 索引兼容

用法：
  python build_dataset_video.py --video xxx.mp4 --out_dir dataset/vid_xxx --frame_scale 0.5
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.dirname(HERE)
DATA_UTILS = os.path.join(PIPELINE_DIR, "data_utils")
ECHOFACE_ROOT = os.path.normpath(os.path.join(PIPELINE_DIR, "..", ".."))
ASSETS_DIR = os.path.join(ECHOFACE_ROOT, "assets")
TOOLS_DIR = os.path.join(ECHOFACE_ROOT, "tools")


def _first_existing(*candidates: str) -> str:
    for c in candidates:
        if c and os.path.exists(c):
            return os.path.normpath(c)
    return os.path.normpath(candidates[0]) if candidates else ""


_FFMPEG_EXE = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
FFMPEG = _first_existing(
    os.environ.get("ECHOFACE_FFMPEG", "").strip(),
    os.path.join(TOOLS_DIR, "ffmpeg", "bin", _FFMPEG_EXE),
    shutil.which("ffmpeg") or "",
    os.path.join(ECHOFACE_ROOT, "..", "ffmpeg", "bin", _FFMPEG_EXE),
)
WAV2LIP_ONNX = _first_existing(
    os.environ.get("ECHOFACE_WAV2LIP_ONNX", "").strip(),
    os.path.join(ASSETS_DIR, "model_a_general.onnx"),
    os.path.join(PIPELINE_DIR, "model_a_general.onnx"),
)
INSIGHTFACE_ROOT = _first_existing(
    os.environ.get("ECHOFACE_INSIGHTFACE", "").strip(),
    os.path.join(ASSETS_DIR, "insightface"),
    os.path.join(ECHOFACE_ROOT, "..", "pretrained_models", "insightface"),
)
PFLD_CKPT = _first_existing(
    os.environ.get("ECHOFACE_PFLD_CKPT", "").strip(),
    os.path.join(ASSETS_DIR, "checkpoint_epoch_335.pth.tar"),
    os.path.join(DATA_UTILS, "checkpoint_epoch_335.pth.tar"),
)
MEAN_FACE = _first_existing(
    os.environ.get("ECHOFACE_MEAN_FACE", "").strip(),
    os.path.join(ASSETS_DIR, "mean_face.txt"),
    os.path.join(DATA_UTILS, "mean_face.txt"),
)

sys.path.insert(0, DATA_UTILS)


def probe_video(path: str) -> tuple[int, int, float, int]:
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return w, h, fps, n


def extract_frames_25fps(video: str, out_dir: str, frame_scale: float,
                         max_frames: int = 0) -> tuple[list[int], int, int, float]:
    """按真实源帧率对齐到 25fps 抽帧。

    - 25fps 源视频：1:1 保留全部帧（修复旧版无条件每 6 帧丢 1 帧导致音画漂移 20% 的 bug）
    - 29.97/30fps 源视频：按目标时间戳采样，自然保留 5/6 帧
    - 其它任意帧率（24/50/60fps 等）：按最近邻时间戳采样到 25fps（低帧率时复用最近帧）
    返回 (frame_indices, src_w, src_h, src_fps)
    """
    full_dir = os.path.join(out_dir, "full_body_img")
    os.makedirs(full_dir, exist_ok=True)
    src_w, src_h, src_fps, _ = probe_video(video)
    if src_fps <= 0 or not np.isfinite(src_fps):
        src_fps = 25.0
    out_w, out_h = int(round(src_w * frame_scale)), int(round(src_h * frame_scale))
    keep_all = abs(src_fps - 25.0) < 0.05

    cap = cv2.VideoCapture(video)
    frame_indices: list[int] = []
    src_idx = 0
    out_k = 0
    next_target = 0
    t0 = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        encoded: bytes | None = None
        if keep_all:
            need = 1
        else:
            need = 0
            while next_target == src_idx:
                need += 1
                out_k += 1
                next_target = int(round(out_k * src_fps / 25.0))
        if need > 0:
            if frame_scale != 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise RuntimeError(f"jpeg encode failed at frame {src_idx}")
            encoded = buf.tobytes()
            for _ in range(need):
                with open(os.path.join(full_dir, f"{len(frame_indices)}.jpg"), "wb") as f:
                    f.write(encoded)
                frame_indices.append(src_idx)
                if max_frames and len(frame_indices) >= max_frames:
                    break
            if max_frames and len(frame_indices) >= max_frames:
                break
        src_idx += 1
    cap.release()
    print(f"[frames] {len(frame_indices)} kept / {src_idx} decoded (src_fps={src_fps:.3f} -> 25fps), "
          f"{out_w}x{out_h}, {time.time() - t0:.1f}s")
    return frame_indices, src_w, src_h, src_fps


def extract_audio(video: str, wav_path: str) -> None:
    cmd = [FFMPEG, "-y", "-v", "error", "-i", video, "-vn",
           "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav_path]
    subprocess.run(cmd, check=True)
    print(f"[audio] {wav_path}")


def extract_wav2lip(wav_path: str, out_npy: str) -> None:
    from wav2lip_onnx import extract_wav2lip_features
    t0 = time.time()
    feats = extract_wav2lip_features(wav_path, onnx_path=WAV2LIP_ONNX, out_path=out_npy, fps=25.0)
    print(f"[wav2lip] {feats.shape} in {time.time() - t0:.1f}s")


class FaceLandmarker:
    """InsightFace 检测（CPU）+ PFLD 110 点（CUDA）。"""

    def __init__(self):
        import insightface
        from insightface.app import FaceAnalysis
        from pfld_mobileone import PFLD_GhostOne

        self.app = FaceAnalysis(
            name="buffalo_l",
            root=INSIGHTFACE_ROOT,
            allowed_modules=["detection"],
            providers=["CPUExecutionProvider"],
        )
        # 视频为半分辨率竖屏（人脸宽约 300px），320 输入足够且比 640 快 ~200x
        self.app.prepare(ctx_id=-1, det_size=(320, 320))

        with open(MEAN_FACE, "r") as f:
            self.mean_face = np.asarray(f.read().split(" "), dtype=np.float32)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(PFLD_CKPT, map_location="cpu", weights_only=False)
        self.pfld = PFLD_GhostOne().to(self.device)
        self.pfld.load_state_dict(ckpt["pfld_backbone"])
        self.pfld.eval()

    def detect_bbox(self, img: np.ndarray):
        faces = self.app.get(img)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        x1, y1, x2, y2 = [float(v) for v in face.bbox]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        size = int(max(x2 - x1, y2 - y1) * 1.05)
        return cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2

    def landmarks(self, img: np.ndarray, bbox=None):
        h, w = img.shape[:2]
        if bbox is None:
            bbox = self.detect_bbox(img)
        if bbox is None:
            return None
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        dx, dy = max(0, -x1), max(0, -y1)
        ex, ey = max(0, x2 - w), max(0, y2 - h)
        crop = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if dx or dy or ex or ey:
            crop = cv2.copyMakeBorder(crop, dy, ey, dx, ex, cv2.BORDER_CONSTANT, 0)
        ch, cw = crop.shape[:2]
        inp = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_AREA)
        inp = np.asarray(inp, dtype=np.float32) / 255.0
        inp = torch.from_numpy(inp.transpose(2, 0, 1))[None].to(self.device)
        with torch.no_grad():
            pred = self.pfld(inp)[0]
        pts = pred.cpu().numpy() + self.mean_face
        pts = pts.reshape(-1, 2)
        # crop 左上角已对应原图坐标 (x1, y1)（越界处用 dx/dy 补零），不能再减 dx/dy
        pts[:, 0] = pts[:, 0] * cw + x1
        pts[:, 1] = pts[:, 1] * ch + y1
        return pts.astype(np.int32)


def extract_landmarks(out_dir: str, max_frames: int = 0) -> dict:
    full_dir = os.path.join(out_dir, "full_body_img")
    lms_dir = os.path.join(out_dir, "landmarks")
    os.makedirs(lms_dir, exist_ok=True)
    n = len([f for f in os.listdir(full_dir) if f.endswith(".jpg")])
    if max_frames:
        n = min(n, max_frames)

    lm = FaceLandmarker()
    t0 = time.time()
    failed = 0
    boxes = []
    last_bbox = None
    for i in range(n):
        img_path = os.path.join(full_dir, f"{i}.jpg")
        lms_path = os.path.join(lms_dir, f"{i}.lms")
        if os.path.exists(lms_path):
            continue
        img = cv2.imread(img_path)
        bbox = lm.detect_bbox(img)
        if bbox is None:
            failed += 1
            bbox = last_bbox  # 沿用上一帧检测框
            if bbox is None:
                continue
        last_bbox = bbox
        boxes.append(bbox)
        pts = lm.landmarks(img, bbox)
        if pts is None:
            continue
        with open(lms_path, "w") as f:
            for p in pts:
                f.write(f"{p[0]} {p[1]}\n")
        if (i + 1) % 300 == 0:
            print(f"  [landmark] {i + 1}/{n} ({time.time() - t0:.0f}s)")

    done = len([f for f in os.listdir(lms_dir) if f.endswith(".lms")])
    stats = {"frames": n, "landmarks": done, "detect_failed": failed,
             "elapsed_s": round(time.time() - t0, 1)}
    if boxes:
        b = np.array(boxes, dtype=np.float32)
        stats["bbox_w_mean"] = round(float((b[:, 2] - b[:, 0]).mean()), 2)
        stats["bbox_w_std"] = round(float((b[:, 2] - b[:, 0]).std()), 2)
    print(f"[landmark] {done}/{n} in {time.time() - t0:.1f}s, failed={failed}")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--frame_scale", type=float, default=0.5)
    ap.add_argument("--max_frames", type=int, default=0, help="快速验证用，0=全部")
    ap.add_argument("--skip_frames", action="store_true")
    ap.add_argument("--skip_audio", action="store_true")
    ap.add_argument("--skip_landmarks", action="store_true")
    args = ap.parse_args()

    video = os.path.abspath(args.video)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    coords_path = os.path.join(out_dir, "crop_coords.json")
    if args.skip_frames and os.path.exists(coords_path):
        with open(coords_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        frame_indices = meta["frame_indices"]
        src_w, src_h = meta["orig_w"], meta["orig_h"]
        src_fps = float(meta.get("orig_fps") or probe_video(video)[2] or 25.0)
        print(f"[frames] reuse {len(frame_indices)} frames")
    else:
        frame_indices, src_w, src_h, src_fps = extract_frames_25fps(
            video, out_dir, args.frame_scale, args.max_frames)

    wav_path = os.path.join(out_dir, "aud.wav")
    if not args.skip_audio:
        extract_audio(video, wav_path)
        extract_wav2lip(wav_path, os.path.join(out_dir, "aud_wav2lip512.npy"))

    stats = {}
    if not args.skip_landmarks:
        stats = extract_landmarks(out_dir, args.max_frames)

    meta = {
        "video": video,
        "orig_w": src_w,
        "orig_h": src_h,
        "orig_fps": round(float(src_fps), 3),
        "frame_scale": args.frame_scale,
        "n_frames": len(frame_indices),
        "frame_indices": frame_indices,
        "landmark_stats": stats,
    }
    with open(coords_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"[done] {out_dir}: {len(frame_indices)} frames, meta -> crop_coords.json")


if __name__ == "__main__":
    main()
