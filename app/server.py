"""EchoFace — 独立本地 Web 工作台（环境自检 / 预处理 / 训练监控 / 推理）。

仅使用标准库 http.server，无需额外 Web 框架依赖。
启动：
    双击 start_echoface.bat 或 python -u app/server.py
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    APP_DIR, APP_NAME, BUILD_DATASET, CACHE_DIR, CHECKPOINT_DIR, CROP_PRESETS, DATASET_DIR,
    ECHOFACE_ROOT, FFMPEG, FFPROBE, HOST, INFER_NATIVE, PIPELINE_DIR, PORT,
    PREPROCESS_PIPELINE, PYTHON, RESULT_DIR, ROOT, RUNTIME_DIR, STATIC_DIR,
    TRAIN_168, TRAIN_256, TRAIN_328, UPLOADS_DIR, VARIANTS, ensure_dirs, py_run,
)
import envcheck  # noqa: E402
import library  # noqa: E402
from jobs import JobManager, gpu_stats  # noqa: E402

MANAGER = JobManager()
START_AT = time.time()
MIME_OVERRIDES = {
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".mp4": "video/mp4",
    ".wav": "audio/wav",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}
NAME_RE = re.compile(r"[^\w\-\u4e00-\u9fa5]+", re.UNICODE)


def _json_bytes(data) -> bytes:
    return json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")


def _slug(text: str, fallback: str = "run") -> str:
    text = (text or "").strip()
    text = NAME_RE.sub("_", text).strip("._ ")
    return (text or fallback)[:64]


def _abspath(p: str) -> str:
    """用户输入路径 -> 绝对路径（相对路径按项目根解析）。"""
    path = Path(str(p).strip().strip('"')).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return str(path.resolve())


def _ok(**kw) -> dict:
    return {"ok": True, **kw}


def _err(msg: str, code: int = 400, **kw) -> tuple[dict, int]:
    return {"ok": False, "error": msg, **kw}, code


def _probe_video(path: str) -> dict | None:
    if not FFPROBE.is_file():
        return None
    try:
        p = subprocess.run(
            [str(FFPROBE), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
             "-show_entries", "format=duration,size", "-of", "json", path],
            capture_output=True, text=True, timeout=15, encoding="utf-8", errors="replace")
        if p.returncode != 0:
            return None
        data = json.loads(p.stdout or "{}")
        stream = (data.get("streams") or [{}])[0]
        fmt = data.get("format") or {}
        fps = stream.get("r_frame_rate", "")
        if "/" in fps:
            a, b = fps.split("/")
            fps_val = round(float(a) / float(b), 3) if float(b) else None
        else:
            fps_val = float(fps) if fps else None
        return {
            "width": stream.get("width"),
            "height": stream.get("height"),
            "fps": fps_val,
            "frames": int(stream["nb_frames"]) if str(stream.get("nb_frames", "")).isdigit() else None,
            "duration": float(fmt.get("duration") or stream.get("duration") or 0) or None,
            "size_mb": round(float(fmt.get("size", 0)) / 1024 ** 2, 1) if fmt.get("size") else None,
        }
    except Exception:  # noqa: BLE001
        return None


class Handler(BaseHTTPRequestHandler):
    server_version = "EchoFace/1.0"
    protocol_version = "HTTP/1.1"

    # ── 基础响应 ────────────────────────────────────────────────────────
    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        if os.environ.get("ECHOFACE_VERBOSE"):
            sys.stderr.write("[http] %s - %s\n" % (self.address_string(), fmt % args))

    def _send_json(self, data, code: int = 200) -> None:
        body = _json_bytes(data)
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send_text(self, text: str, code: int = 200, ctype: str = "text/plain; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send_file(self, fpath: Path, range_hdr: str | None = None,
                   download: bool = False) -> None:
        try:
            size = fpath.stat().st_size
        except OSError:
            self._send_json({"ok": False, "error": "文件不存在"}, 404)
            return
        ctype = MIME_OVERRIDES.get(fpath.suffix.lower())
        if not ctype:
            ctype = mimetypes.guess_type(str(fpath))[0] or "application/octet-stream"
        start, end = 0, size - 1
        partial = False
        if range_hdr and range_hdr.startswith("bytes="):
            try:
                spec = range_hdr.split("=", 1)[1].split(",")[0].strip()
                a, b = (spec.split("-", 1) + [""])[:2]
                if a:
                    start = int(a)
                    end = int(b) if b else size - 1
                elif b:
                    start = max(0, size - int(b))
                if start > end or start >= size:
                    raise ValueError
                end = min(end, size - 1)
                partial = True
            except Exception:  # noqa: BLE001
                start, end, partial = 0, size - 1, False
        length = end - start + 1
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download:
            self.send_header("Content-Disposition",
                             f'attachment; filename="{urllib.parse.quote(fpath.name)}"')
        self.send_header("Cache-Control", "public, max-age=120")
        self.end_headers()
        try:
            with open(fpath, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(262144, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    # ── GET ─────────────────────────────────────────────────────────────
    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html"):
                return self._send_file(STATIC_DIR / "index.html")
            if path.startswith("/static/"):
                f = (STATIC_DIR / path[len("/static/"):]).resolve()
                if STATIC_DIR.resolve() in f.parents and f.is_file():
                    return self._send_file(f)
                return self._send_text("not found", 404)
            if path in ("/manual", "/manual.html"):
                f = ECHOFACE_ROOT / "manual.html"
                if f.is_file():
                    return self._send_file(f, self.headers.get("Range"))
                return self._send_text("manual not found", 404)
            if path.startswith("/docs/"):
                docs = (ECHOFACE_ROOT / "docs").resolve()
                f = (docs / path[len("/docs/"):]).resolve()
                if docs in f.parents and f.is_file():
                    return self._send_file(f, self.headers.get("Range"))
                return self._send_text("not found", 404)
            if path == "/favicon.ico":
                return self._send_text("", 204)
            if path == "/api/health":
                return self._send_json(_ok(app=APP_NAME, uptime_s=round(time.time() - START_AT, 1)))
            if path == "/api/env":
                return self._send_json(_ok(**envcheck.run_checks(
                    force=bool(qs.get("fresh", ["0"])[0] not in ("0", "", "false")))))
            if path == "/api/overview":
                return self._send_json(self._overview())
            if path == "/api/job":
                since = int(qs.get("since", ["0"])[0] or 0)
                snap = MANAGER.snapshot(since)
                return self._send_json(_ok(job=snap, gpu=gpu_stats(),
                                           now=time.time()))
            if path == "/api/run_metrics":
                target = qs.get("dir", [""])[0]
                if not target:
                    return self._send_json(_err("缺少 dir", 400)[0], 400)
                return self._send_json(_ok(**library.run_metrics(target)))
            if path in ("/api/file", "/api/media"):
                target = qs.get("path", [""])[0]
                f = library.safe_file(target)
                if not f:
                    return self._send_json({"ok": False, "error": "路径不允许或文件不存在"}, 404)
                return self._send_file(f, self.headers.get("Range"),
                                       download=qs.get("download", ["0"])[0] == "1")
            if path == "/api/probe":
                target = qs.get("path", [""])[0]
                p = Path(target)
                if not p.is_absolute():
                    p = ROOT / target
                if not p.is_file():
                    return self._send_json({"ok": False, "error": "文件不存在"}, 404)
                return self._send_json(_ok(info=_probe_video(str(p))))
            return self._send_json({"ok": False, "error": "not found"}, 404)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._send_json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)

    # ── POST ────────────────────────────────────────────────────────────
    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if path == "/api/upload":
                return self._handle_upload(qs)
            body = self._read_json()
            if path == "/api/preprocess":
                return self._handle_preprocess(body)
            if path == "/api/train":
                return self._handle_train(body)
            if path == "/api/infer":
                return self._handle_infer(body)
            if path == "/api/stop":
                stopped = MANAGER.stop()
                return self._send_json(_ok(stopped=stopped))
            return self._send_json({"ok": False, "error": "not found"}, 404)
        except ValueError as e:
            return self._send_json({"ok": False, "error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._send_json({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"JSON 解析失败: {e}") from e

    # ── 资产总览 ────────────────────────────────────────────────────────
    def _overview(self) -> dict:
        assets = library.overview()
        job = MANAGER.current
        brief = None
        if job:
            brief = {
                "id": job.id, "kind": job.kind, "title": job.title,
                "status": job.status, "progress": job.progress,
                "artifacts": job.artifacts,
                "elapsed_s": round((job.ended_at or time.time()) - job.started_at, 1),
            }
        return _ok(
            app={"name": APP_NAME, "started_at": START_AT, "uptime_s": round(time.time() - START_AT, 1),
                 "python": str(PYTHON), "pipeline": str(PIPELINE_DIR)},
            variants=VARIANTS, crop_presets=CROP_PRESETS,
            assets=assets, job=brief, history=MANAGER.history,
            gpu=gpu_stats(), now=time.time(),
        )

    # ── 上传 ────────────────────────────────────────────────────────────
    def _handle_upload(self, qs: dict) -> None:
        kind = qs.get("kind", ["video"])[0]
        filename = qs.get("filename", ["upload.bin"])[0]
        safe = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fa5]", "_", Path(filename).name)
        allowed = {
            "video": (".mp4", ".mov", ".mkv", ".webm", ".avi"),
            "audio": (".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg"),
        }.get(kind)
        if not allowed:
            return self._send_json({"ok": False, "error": f"未知上传类型 {kind}"}, 400)
        if Path(safe).suffix.lower() not in allowed:
            return self._send_json({"ok": False, "error": f"不支持的文件类型：{safe}"}, 400)
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._send_json({"ok": False, "error": "空文件"}, 400)
        if length > 6 * 1024 ** 3:
            return self._send_json({"ok": False, "error": "文件超过 6GB"}, 413)
        ensure_dirs()
        dest = UPLOADS_DIR / safe
        if dest.exists():
            dest = UPLOADS_DIR / f"{time.strftime('%m%d_%H%M%S')}_{safe}"
        remaining = length
        with open(dest, "wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
        info = _probe_video(str(dest)) if kind == "video" else None
        self._send_json(_ok(file={"name": dest.name, "path": str(dest),
                                  "size_mb": round(dest.stat().st_size / 1024 ** 2, 2),
                                  "url": "/api/file?path=" + urllib.parse.quote(str(dest)),
                                  "kind": kind, "info": info}))

    # ── 预处理 ──────────────────────────────────────────────────────────
    def _handle_preprocess(self, body: dict) -> None:
        variant = str(body.get("variant", "328"))
        if variant not in VARIANTS:
            return self._send_json({"ok": False, "error": f"未知分辨率 {variant}"}, 400)
        video = str(body.get("video_path", "")).strip().strip('"')
        if not video:
            return self._send_json({"ok": False, "error": "请填写或上传源视频"}, 400)
        video_path = Path(_abspath(video))
        if not video_path.is_file():
            return self._send_json({"ok": False, "error": f"视频不存在：{video}"}, 400)
        name = _slug(str(body.get("name", "")), "")
        if not name:
            return self._send_json({"ok": False, "error": "请填写数据集名称"}, 400)
        out_dir = (DATASET_DIR / name).resolve()
        if DATASET_DIR.resolve() not in out_dir.parents:
            return self._send_json({"ok": False, "error": "非法数据集名称"}, 400)
        overwrite = bool(body.get("overwrite", False))
        if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
            return self._send_json({"ok": False, "error": f"数据集 {name} 已存在，请改名或勾选覆盖"}, 409)

        frame_scale = float(body.get("frame_scale", 1.0) or 1.0)
        if not (0.2 <= frame_scale <= 1.0):
            return self._send_json({"ok": False, "error": "frame_scale 必须在 0.2~1.0 之间"}, 400)
        max_frames = int(body.get("max_frames", 0) or 0)
        crop_preset = str(body.get("crop_preset", "rect"))
        cmd = [str(PYTHON), "-u", str(PREPROCESS_PIPELINE),
               "--video", str(video_path), "--out_dir", str(out_dir),
               "--variant", variant, "--crop_preset", crop_preset,
               "--frame_scale", str(frame_scale), "--max_frames", str(max_frames)]
        if overwrite:
            cmd.append("--overwrite")
        for flag, key in (("--skip_frames", "skip_frames"), ("--skip_audio", "skip_audio"),
                          ("--skip_landmarks", "skip_landmarks")):
            if body.get(key):
                cmd.append(flag)
        if body.get("no_face_crops"):
            cmd.append("--no_face_crops")
        try:
            job = MANAGER.start("preprocess", f"预处理 · {name}", cmd, str(PIPELINE_DIR),
                                metrics_dir=None, meta={"dataset": name, "variant": variant})
        except RuntimeError as e:
            return self._send_json({"ok": False, "error": str(e)}, 409)
        return self._send_json(_ok(job_id=job.id, dataset=name, out_dir=str(out_dir)))

    # ── 训练 ────────────────────────────────────────────────────────────
    def _handle_train(self, body: dict) -> None:
        variant = str(body.get("variant", "328"))
        if variant not in VARIANTS:
            return self._send_json({"ok": False, "error": f"未知分辨率 {variant}"}, 400)
        ds_name = str(body.get("dataset", "")).strip()
        ds = library.get_dataset(ds_name)
        if not ds:
            return self._send_json({"ok": False, "error": f"数据集不存在：{ds_name}"}, 400)
        missing = []
        if ds["frames"] == 0:
            missing.append("帧")
        if ds["landmarks"] == 0:
            missing.append("关键点")
        elif ds.get("landmark_coverage", 1) < 0.98:
            missing.append(f"关键点不完整（{ds['landmarks']}/{ds['frames']}）")
        if not ds["has_feature"]:
            missing.append("aud_wav2lip512.npy")
        if variant == "328" and not ds["has_crop_meta"]:
            missing.append("crop_coords.json")
        if variant == "328" and ds.get("crop", {}).get("crop_w", 328) < 300:
            missing.append(f"328 裁剪几何（当前为 {ds['crop'].get('crop_w')}×{ds['crop'].get('crop_h')}，"
                           "请按 328 重新预处理）")
        if missing:
            return self._send_json({"ok": False, "error": f"数据集缺少：{', '.join(missing)}，请先重新预处理"}, 400)

        run_name = _slug(str(body.get("run_name", "")), "")
        if not run_name:
            return self._send_json({"ok": False, "error": "请填写运行名称"}, 400)
        run_dir = (CHECKPOINT_DIR / run_name).resolve()
        if CHECKPOINT_DIR.resolve() not in run_dir.parents:
            return self._send_json({"ok": False, "error": "非法运行名称"}, 400)

        resume = str(body.get("resume", "")).strip()
        resume_path = None
        if resume:
            resume_path = library.resolve_checkpoint(resume)
            if not resume_path:
                return self._send_json({"ok": False, "error": f"续训权重不存在：{resume}"}, 400)
            rv = library.checkpoint_variant(resume_path)
            if rv and rv != variant:
                return self._send_json({
                    "ok": False,
                    "error": f"续训权重属于 {rv} 管线，与当前 {variant} 不一致（架构不同无法加载）",
                }, 400)
        if run_dir.exists() and any(run_dir.iterdir()) and not resume_path:
            return self._send_json({
                "ok": False,
                "error": f"运行目录 {run_name} 已存在。换个运行名称，或选择该目录里的权重续训。",
            }, 409)

        d = VARIANTS[variant]["defaults"]
        epochs = int(body.get("epochs", d["epochs"]) or d["epochs"])
        batchsize = int(body.get("batchsize", d["batchsize"]) or d["batchsize"])
        lr = float(body.get("lr", d["lr"]) or d["lr"])
        num_workers = int(body.get("num_workers", d["num_workers"]) or 0)
        ema = float(body.get("ema_decay", d["ema_decay"]) or 0)
        save_every = int(body.get("save_every", d["save_every"]) or d["save_every"])
        see_res_dir = run_dir

        if not (1 <= epochs <= 2000):
            return self._send_json({"ok": False, "error": "epochs 需在 1~2000"}, 400)
        if not (1 <= batchsize <= 128):
            return self._send_json({"ok": False, "error": "batchsize 需在 1~128"}, 400)

        if variant == "328" and float(body.get("sync_weight", 0) or 0) > 0:
            return self._send_json({"ok": False,
                                    "error": "328 线的 SyncNet 需要 --syncnet_ckpt，当前工作台未开放；"
                                             "单人训练建议 sync_weight=0"}, 400)

        sample_every = int(body.get("sample_every", d["sample_every"])
                           if body.get("sample_every") not in (None, "") else d["sample_every"])

        if variant in ("256", "328"):
            train_script = TRAIN_256 if variant == "256" else TRAIN_328
            cmd = [str(PYTHON), "-u", str(train_script),
                   "--dataset_dir", ds["path"], "--save_dir", str(run_dir),
                   "--epochs", str(epochs), "--batchsize", str(batchsize),
                   "--num_workers", str(num_workers), "--lr", str(lr),
                   "--t_max", str(int(body.get("t_max", d["t_max"]) or d["t_max"])),
                   "--ema_decay", str(ema), "--grad_clip", str(body.get("grad_clip", 1.0)),
                   "--mouth_weight", str(body.get("mouth_weight", d["mouth_weight"])),
                   "--temporal_weight", str(body.get("temporal_weight", d["temporal_weight"])),
                   "--temporal_mouth_weight", str(body.get(
                       "temporal_mouth_weight", d["temporal_mouth_weight"])),
                   "--perceptual_weight", str(body.get("perceptual_weight", d["perceptual_weight"])),
                   "--save_every", str(save_every),
                   "--sample_every", str(sample_every),
                   "--close_boost", str(float(body.get("close_boost", 0.0) or 0.0)),
                   "--sync_weight", str(float(body.get("sync_weight", 0.0) or 0.0)),
                   "--gan_weight", str(float(body.get("gan_weight", 0.0) or 0.0))]
        else:
            cmd = [str(PYTHON), "-u", str(TRAIN_168),
                   "--dataset_dir", ds["path"], "--save_dir", str(run_dir),
                   "--asr", "wav2lip",
                   "--epochs", str(epochs), "--batchsize", str(batchsize),
                   "--num_workers", str(num_workers), "--lr", str(lr),
                   "--t_max", str(int(body.get("t_max", d["t_max"]) or d["t_max"])),
                   "--mouth_weight", str(body.get("mouth_weight", d["mouth_weight"])),
                   "--temporal_weight", str(body.get("temporal_weight", d["temporal_weight"])),
                   "--temporal_mouth_weight", str(body.get(
                       "temporal_mouth_weight", d["temporal_mouth_weight"])),
                   "--perceptual_weight", str(body.get(
                       "perceptual_weight", d["perceptual_weight"])),
                   "--mouth_gradient_weight", str(float(
                       body.get("mouth_gradient_weight", 0.5) or 0.0)),
                   "--close_boost", str(float(body.get("close_boost", 0.0) or 0.0)),
                   "--grad_clip", str(body.get("grad_clip", 1.0)),
                   "--ema_decay", str(ema), "--save_every", str(save_every),
                   "--sample_every", str(sample_every),
                   "--see_res", "--see_res_dir", str(see_res_dir)]
        if resume_path:
            cmd += ["--resume", str(resume_path)]

        try:
            job = MANAGER.start("train", f"训练 {variant} · {run_name}", cmd, str(PIPELINE_DIR),
                                metrics_dir=str(run_dir),
                                meta={"dataset": ds["name"], "variant": variant, "run": run_name})
        except RuntimeError as e:
            return self._send_json({"ok": False, "error": str(e)}, 409)
        return self._send_json(_ok(job_id=job.id, run_name=run_name, run_dir=str(run_dir),
                                   resume=str(resume_path) if resume_path else "",
                                   metrics_dir=str(run_dir)))

    # ── 推理 ────────────────────────────────────────────────────────────
    def _handle_infer(self, body: dict) -> None:
        variant = str(body.get("variant", "328"))
        if variant not in VARIANTS:
            return self._send_json({"ok": False, "error": f"未知分辨率 {variant}"}, 400)
        ds = library.get_dataset(str(body.get("dataset", "")))
        if not ds:
            return self._send_json({"ok": False, "error": "请选择数据集"}, 400)
        ckpt = library.resolve_checkpoint(str(body.get("checkpoint", "")))
        if not ckpt:
            return self._send_json({"ok": False, "error": "请选择有效的 .pth 权重"}, 400)

        # 权重与分辨率一致性（直接看参数结构，比日志列名可靠）
        run_dir = ckpt.parent
        detected = library.checkpoint_variant(ckpt)
        if detected and detected != variant:
            return self._send_json({
                "ok": False,
                "error": f"权重 {ckpt.parent.name}/{ckpt.name} 属于 {detected} 管线，"
                         f"与当前选择的 {variant} 不一致（架构不同无法加载）",
            }, 400)

        source = str(body.get("source_video", "")).strip()
        if source:
            source = _abspath(source)
            if not Path(source).is_file():
                return self._send_json({"ok": False, "error": f"源视频不存在：{source}"}, 400)

        audio = str(body.get("audio_input", "")).strip()
        if audio:
            audio = _abspath(audio)
            if not Path(audio).is_file():
                return self._send_json({"ok": False, "error": f"音频不存在：{audio}"}, 400)

        out_dir = RESULT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        run_tag = _slug(run_dir.name, "run")[:24]
        out_name = f"echoface_{variant}_{run_tag}_{time.strftime('%m%d_%H%M%S')}.mp4"
        out_path = out_dir / out_name

        cmd = [str(PYTHON), "-u", str(APP_DIR / "infer_job.py"),
               "--variant", variant, "--dataset", ds["path"],
               "--checkpoint", str(ckpt), "--save_path", str(out_path),
               "--ref_mode", str(body.get("ref_mode", "auto")),
               "--ref_index", str(int(body.get("ref_index", 0) or 0)),
               "--ref_pool", str(int(body.get("ref_pool", 32) or 32)),
               "--sharpen", str(float(body.get("sharpen", 0.0) or 0.0)),
               "--detail", str(float(body.get("detail", 0.0) or 0.0)),
               "--color_match", str(float(body.get("color_match", 1.0) or 0.0)),
               "--blend", str(body.get("blend", "soft")),
               "--max_frames", str(int(body.get("max_frames", 0) or 0)),
               "--out_width", str(int(body.get("out_width", 0) or 0)),
               "--encoder", str(body.get("encoder", "nvenc")),
               "--crf", str(int(body.get("crf", 16) or 16))]
        if source:
            cmd += ["--source_video", source]
        if audio:
            cmd += ["--audio_input", audio]

        try:
            job = MANAGER.start("infer", f"推理 {variant} · {out_name}", cmd, str(APP_DIR),
                                metrics_dir=None,
                                meta={"dataset": ds["name"], "variant": variant,
                                      "output": str(out_path)})
        except RuntimeError as e:
            return self._send_json({"ok": False, "error": str(e)}, 409)
        return self._send_json(_ok(job_id=job.id, output=str(out_path),
                                   output_rel=str(out_path.relative_to(ROOT))))


class EchoFaceServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _free_port(host: str, port: int) -> int:
    import socket
    for p in range(port, port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    raise RuntimeError(f"{host}:{port} 起的 20 个端口都被占用")


def main() -> int:
    ensure_dirs()
    for p in (CHECKPOINT_DIR, RESULT_DIR, DATASET_DIR):
        p.mkdir(parents=True, exist_ok=True)
    port = _free_port(HOST, PORT)
    if port != PORT:
        print(f"[echoface] 端口 {PORT} 被占用，改用 {port}")
    httpd = EchoFaceServer((HOST, port), Handler)
    url = f"http://{HOST}:{port}/"
    try:
        (RUNTIME_DIR / "server_url.txt").write_text(url, encoding="utf-8")
    except OSError:
        pass
    print("=" * 68)
    print(f"  {APP_NAME}")
    print(f"  URL      : {url}")
    print(f"  Python   : {PYTHON}")
    print(f"  Pipeline : {PIPELINE_DIR}")
    print(f"  FFmpeg   : {FFMPEG}")
    print("  按 Ctrl+C 停止服务")
    print("=" * 68)
    if os.environ.get("ECHOFACE_OPEN_BROWSER", "0") == "1":
        import threading
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[echoface] 正在退出…")
    finally:
        try:
            MANAGER.stop()
        except Exception:  # noqa: BLE001
            pass
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
