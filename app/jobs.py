"""训练 / 预处理 / 推理任务管理：子进程、日志流、进度解析、指标读取。

一次只允许一个任务运行（与本机 GPU 资源匹配），但保留最近任务的快照供前端查看。
"""
from __future__ import annotations

import codecs
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from config import (
    CACHE_DIR, FFMPEG, INSIGHTFACE_ROOT, LOGS_DIR, MEAN_FACE, PFLD_CKPT,
    PIPELINE_DIR, PYTHON, WAV2LIP_ONNX,
)
from library import read_csv_rows, run_metrics

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_TQDM_RE = re.compile(
    r"(?:Epoch\s+(\d+)/(\d+):\s*)?(\d+)%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([^\]]*)\]")
_EPOCH_RE = re.compile(r"\[epoch\s+(\d+)\]\s+loss=([-\d.eE+]+).*?lr=([-\d.eE+]+)"
                       r"(?:.*?time=([\d.]+)s)?")
_EPOCH168_RE = re.compile(r"\[epoch\s+(\d+)\]\s+loss=([-\d.eE+]+)")
_INFER_RE = re.compile(r"\[infer\]\s*(\d+)/(\d+)")
_LANDMARK_RE = re.compile(r"\[landmark\]\s*(\d+)/(\d+)")
_FACECROP_RE = re.compile(r"^\s*(\d+)/(\d+)\s*\(")
_FRAMES_RE = re.compile(r"\[frames\]\s*(\d+)\s+kept")
_STAGE_RE = re.compile(r"\[stage\]\s*(.+)")
_DONE_RE = re.compile(r"\[done\]\s*(.*)")
_TQDM_HINT = re.compile(r"\d+%\|")
_WARN_RE = re.compile(r"(warn|warning|警告|deprecated)", re.I)
_ERR_RE = re.compile(r"(error|traceback|exception|failed|错误|失败)", re.I)


def _tail_dir() -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    return LOGS_DIR


class Job:
    def __init__(self, jid: str, kind: str, title: str, cmd: list[str],
                 cwd: str, metrics_dir: str | None, meta: dict | None):
        self.id = jid
        self.kind = kind
        self.title = title
        self.cmd = cmd
        self.cwd = cwd
        self.metrics_dir = metrics_dir
        self.meta = meta or {}
        self.status = "running"
        self.returncode: int | None = None
        self.error = ""
        self.started_at = time.time()
        self.ended_at: float | None = None
        self.stop_requested = False
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self._seq = 0
        self._lines: list[tuple[int, str]] = []
        self._metrics_cache: dict = {"at": 0.0, "mtime": 0.0, "data": None}
        self.progress: dict = {
            "stage": "启动中", "percent": 0.0, "epoch": 0, "epochs": 0,
            "current": 0, "total": 0, "eta_s": None, "rate": None,
        }
        self.artifacts: dict = {}
        self.epoch_history: list[dict] = []
        self.log_path = _tail_dir() / f"{jid}.log"
        self._log_fh = open(self.log_path, "a", encoding="utf-8", errors="replace")

    # ── 日志 ────────────────────────────────────────────────────────────
    def append(self, line: str) -> None:
        line = line.rstrip("\r\n")
        if not line.strip():
            return
        # tqdm 每 0.1s 刷一次进度条：进度照常解析，但日志最多 1.2s 存一行，
        # 否则一次训练会产生几万行 \r 覆盖行，把日志和轮询拖垮。
        is_tqdm = bool(_TQDM_HINT.search(line))
        now = time.time()
        store = True
        if is_tqdm:
            prefix = line.split("%|", 1)[0].strip()
            stage_key = re.sub(r"\s*\d+$", "", prefix)
            stage_changed = stage_key != getattr(self, "_tqdm_stage", "")
            finished = ("100%" in line) or (" 0/0 " in line)
            if (not stage_changed and not finished
                    and now - getattr(self, "_tqdm_ts", 0.0) < 1.2):
                store = False
            else:
                self._tqdm_ts = now
                self._tqdm_stage = stage_key
        if store:
            with self.lock:
                self._seq += 1
                seq = self._seq
                self._lines.append((seq, line))
                if len(self._lines) > 40000:
                    del self._lines[:10000]
            try:
                self._log_fh.write(line + "\n")
                self._log_fh.flush()
            except Exception:  # noqa: BLE001
                pass
        self._parse(line, seq if store else self._seq)

    def _parse(self, line: str, seq: int) -> None:
        p = self.progress
        if re.search(r"(Downloading|下载)", line) and "%|" in line:
            p["stage"] = "下载预训练权重 (VGG19)"
            return
        m = _STAGE_RE.search(line)
        if m:
            p["stage"] = m.group(1).strip()
            self.artifacts["stage"] = p["stage"]

        m = _TQDM_RE.search(line)
        if m:
            epoch = int(m.group(1)) if m.group(1) else 0
            epochs = int(m.group(2)) if m.group(2) else p.get("epochs", 0)
            cur, total = int(m.group(4)), max(1, int(m.group(5)))
            tail = m.group(6)
            rate = None
            rm = re.search(r"([\d.]+)\s*(it/s|s/it)", tail)
            if rm:
                val = float(rm.group(1))
                rate = val if rm.group(2) == "it/s" else (1.0 / val if val else None)
            p.update({"epoch": epoch, "epochs": epochs, "current": cur,
                      "total": total, "rate": rate})
            if epochs and epoch:
                p["percent"] = round(min(99.9, ((epoch - 1 + cur / total) / epochs) * 100), 2)
                p["stage"] = f"Epoch {epoch}/{epochs}"
            else:
                p["percent"] = round(min(99.9, cur / total * 100), 2)
            if rate and total:
                p["eta_s"] = int((total - cur) / rate) if rate > 0 else None
            return

        m = _EPOCH_RE.search(line)
        if m:
            epoch = int(m.group(1)) + 1
            p["epoch"] = epoch
            p["stage"] = f"Epoch {epoch}/{p.get('epochs') or '?'}"
            self.epoch_history.append({
                "epoch": epoch, "loss": float(m.group(2)),
                "lr": float(m.group(3)) if m.group(3) else None,
                "time_s": float(m.group(4)) if m.group(4) else None,
            })
            return

        m = _INFER_RE.search(line)
        if m:
            cur, total = int(m.group(1)), max(1, int(m.group(2)))
            p.update({"stage": "推理生成", "current": cur, "total": total,
                      "percent": round(min(99.9, cur / total * 100), 2)})
            return

        m = _LANDMARK_RE.search(line)
        if m:
            cur, total = int(m.group(1)), max(1, int(m.group(2)))
            p.update({"stage": "关键点检测", "current": cur, "total": total,
                      "percent": round(min(99.0, cur / total * 100), 2)})
            return

        m = _FACECROP_RE.match(line)
        if m:
            cur, total = int(m.group(1)), max(1, int(m.group(2)))
            p.update({"stage": "预计算人脸裁剪", "current": cur, "total": total,
                      "percent": round(min(99.0, cur / total * 100), 2)})
            return

        m = _FRAMES_RE.search(line)
        if m:
            p.update({"stage": f"抽帧完成（{m.group(1)} 帧）", "percent": 8.0})

        m = _DONE_RE.search(line)
        if m:
            p.update({"percent": 100.0, "stage": "完成"})
            target = m.group(1).strip()
            if target and target.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
                self.artifacts["output"] = target
                pth = Path(target)
                if not pth.is_absolute():
                    pth = Path(self.cwd) / pth
                self.artifacts["output_abs"] = str(pth)

    def log_slice(self, since: int, limit: int = 600) -> dict:
        with self.lock:
            if since <= 0:
                chunk = self._lines[-limit:]
            else:
                chunk = [x for x in self._lines if x[0] > since][:limit]
            last = self._lines[-1][0] if self._lines else 0
            total = len(self._lines)
        return {"seq": last, "total": total,
                "lines": [{"seq": s, "text": t} for s, t in chunk]}

    # ── 指标 ────────────────────────────────────────────────────────────
    def metrics(self) -> dict:
        if not self.metrics_dir:
            return {}
        d = Path(self.metrics_dir)
        if not d.is_absolute():
            d = ROOT / d
        csv_path = None
        for name in ("train_log.csv", "training_log.csv"):
            if (d / name).is_file():
                csv_path = d / name
                break
        if not csv_path:
            return {}
        try:
            mtime = csv_path.stat().st_mtime
        except OSError:
            return {}
        if (time.time() - self._metrics_cache["at"] < 1.2
                and self._metrics_cache["mtime"] == mtime
                and self._metrics_cache["data"]):
            return self._metrics_cache["data"]
        data = run_metrics(d)
        self._metrics_cache = {"at": time.time(), "mtime": mtime, "data": data}
        return data

    def snapshot(self, since: int = 0) -> dict:
        elapsed = (self.ended_at or time.time()) - self.started_at
        p = dict(self.progress)
        if p.get("eta_s") is None and self.metrics_dir:
            m = self.metrics()
            rows = m.get("rows") or []
            epochs = p.get("epochs") or 0
            if rows and epochs and p.get("epoch"):
                avg = sum(float(r.get("epoch_time_s") or 0) for r in rows) / max(1, len(rows))
                if avg > 0:
                    p["eta_s"] = int(max(0, epochs - p["epoch"]) * avg)
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "status": self.status,
            "returncode": self.returncode,
            "error": self.error,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "elapsed_s": round(elapsed, 1),
            "progress": p,
            "artifacts": self.artifacts,
            "metrics": self.metrics(),
            "logs": self.log_slice(since),
            "log_file": str(self.log_path),
            "cmd": " ".join(self.cmd),
            "cwd": self.cwd,
        }

    # ── 结束 ────────────────────────────────────────────────────────────
    def finish(self, rc: int) -> None:
        self.returncode = rc
        self.ended_at = time.time()
        total = self.progress.get("total") or 0
        if rc == 0 and total:
            self.progress["current"] = total
            self.progress["percent"] = 100.0
        if self.stop_requested:
            self.status = "stopped"
            self.error = "已手动停止"
        elif rc == 0:
            self.status = "completed"
            self.progress["percent"] = 100.0
            self.progress["stage"] = "完成"
        else:
            self.status = "error"
            tail = [t for _, t in self._lines[-60:]]
            errors = [t for t in tail if _ERR_RE.search(t)]
            self.error = "\n".join(errors[-8:]) or f"进程退出码 {rc}"
        try:
            self._log_fh.close()
        except Exception:  # noqa: BLE001
            pass


class JobManager:
    def __init__(self) -> None:
        self.current: Job | None = None
        self.history: list[dict] = []
        self._counter = 0
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return bool(self.current and self.current.status == "running")

    def start(self, kind: str, title: str, cmd: list[str], cwd: str,
              metrics_dir: str | None = None, meta: dict | None = None) -> Job:
        with self._lock:
            if self.is_running:
                raise RuntimeError(f"已有任务在运行：{self.current.title}")
            self._counter += 1
            jid = f"{time.strftime('%m%d_%H%M%S')}_{self._counter}"
            job = Job(jid, kind, title, cmd, cwd, metrics_dir, meta)
            self.current = job
        thread = threading.Thread(target=self._run, args=(job,), daemon=True,
                                  name=f"job-{jid}")
        thread.start()
        return job

    def _run(self, job: Job) -> None:
        env = os.environ.copy()
        env.update({
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
            "FORCE_COLOR": "0",
            "PYTHONPATH": os.pathsep.join(
                [str(PIPELINE_DIR), env.get("PYTHONPATH", "")]).strip(os.pathsep),
            "COLUMNS": "120",
            "TERM": "dumb",
            "ECHOFACE_FFMPEG": str(FFMPEG),
            "ECHOFACE_WAV2LIP_ONNX": str(WAV2LIP_ONNX),
            "ECHOFACE_INSIGHTFACE": str(INSIGHTFACE_ROOT),
            "ECHOFACE_PFLD_CKPT": str(PFLD_CKPT),
            "ECHOFACE_MEAN_FACE": str(MEAN_FACE),
        })
        job.append(f"[echoface] $ {job.cmd[0]} {' '.join(job.cmd[1:])}")
        job.append(f"[echoface] cwd={job.cwd} python={PYTHON}")
        try:
            proc = subprocess.Popen(
                job.cmd, cwd=job.cwd, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                env=env, creationflags=_CREATE_NO_WINDOW, bufsize=0,
            )
            job.proc = proc
        except Exception as e:  # noqa: BLE001
            job.append(f"[echoface] 启动失败: {type(e).__name__}: {e}")
            job.finish(-1)
            self._remember(job)
            return

        dec = codecs.getincrementaldecoder("utf-8")("replace")
        buf = ""
        fd = proc.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, 8192)
            except OSError:
                break
            if not chunk:
                break
            buf += dec.decode(chunk)
            while True:
                idx_n = buf.find("\n")
                idx_r = buf.find("\r")
                idx = min([i for i in (idx_n, idx_r) if i >= 0], default=-1)
                if idx < 0:
                    break
                line, buf = buf[:idx], buf[idx + 1:]
                job.append(line)
        if buf.strip():
            job.append(buf)
        rc = proc.wait()
        job.append(f"[echoface] 进程结束，returncode={rc}")
        job.finish(rc)
        self._remember(job)

    def _remember(self, job: Job) -> None:
        self.history.insert(0, {
            "id": job.id, "kind": job.kind, "title": job.title,
            "status": job.status, "started_at": job.started_at,
            "ended_at": job.ended_at,
            "elapsed_s": round((job.ended_at or job.started_at) - job.started_at, 1),
            "artifacts": job.artifacts,
        })
        self.history = self.history[:20]

    def snapshot(self, since: int = 0) -> dict | None:
        if not self.current:
            return None
        return self.current.snapshot(since)

    def stop(self) -> bool:
        job = self.current
        if not job or job.status != "running" or not job.proc:
            return False
        job.stop_requested = True
        pid = job.proc.pid
        job.append("[echoface] 收到停止请求，正在结束进程树…")
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                               capture_output=True, timeout=20)
            else:
                job.proc.terminate()
        except Exception as e:  # noqa: BLE001
            job.append(f"[echoface] 停止失败: {type(e).__name__}: {e}")
        return True


def gpu_stats() -> dict | None:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        name = pynvml.nvmlDeviceGetName(h)
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        try:
            temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
        except Exception:  # noqa: BLE001
            temp = None
        try:
            power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
        except Exception:  # noqa: BLE001
            power = None
        pynvml.nvmlShutdown()
        return {
            "name": name,
            "mem_used_mb": round(mem.used / 1024 ** 2),
            "mem_total_mb": round(mem.total / 1024 ** 2),
            "util": util.gpu,
            "mem_util": util.memory,
            "temp_c": temp,
            "power_w": round(power, 1) if power else None,
        }
    except Exception:  # noqa: BLE001
        return None
