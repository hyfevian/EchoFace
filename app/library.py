"""资产发现：数据集 / 权重 / 视频 / 音频 / 推理结果 / 训练曲线。

结果做短 TTL 缓存（目录 mtime 变化时失效），避免前端 5 秒轮询把磁盘扫爆。
"""
from __future__ import annotations

import csv
import json
import os
import time
import zipfile
from pathlib import Path

from config import (
    CHECKPOINT_DIR,
    DATASET_DIR,
    PIPELINE_DIR,
    PROJECT_ROOT,
    RESULT_DIR,
    ROOT,
    SAFE_ROOTS,
    UPLOADS_DIR,
)

_CACHE: dict[str, dict] = {}


def _cached(key: str, ttl: float, builder):
    now = time.time()
    hit = _CACHE.get(key)
    if hit and now - hit["at"] < ttl:
        return hit["data"]
    data = builder()
    _CACHE[key] = {"at": now, "data": data}
    return data


def _count_ext(folder: Path, ext: str) -> int:
    if not folder.is_dir():
        return 0
    try:
        return sum(1 for f in os.scandir(folder) if f.name.endswith(ext))
    except OSError:
        return 0


def _du_mb(path: Path) -> float:
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
    except OSError:
        pass
    return round(total / 1024 ** 2, 1)


def _read_json(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def _rel(p: Path | str) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except Exception:  # noqa: BLE001
        return str(p)


# ── 数据集 ──────────────────────────────────────────────────────────────
def _build_datasets() -> list[dict]:
    out: list[dict] = []
    if not DATASET_DIR.is_dir():
        return out
    for d in sorted(DATASET_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not d.is_dir() or not (d / "full_body_img").is_dir():
            continue
        frames = _count_ext(d / "full_body_img", ".jpg")
        lms = _count_ext(d / "landmarks", ".lms")
        meta = _read_json(d / "crop_coords.json")
        feats = d / "aud_wav2lip512.npy"
        crop_h = meta.get("crop_h", meta.get("crop_w", 328))
        crop_w = meta.get("crop_w", 328)
        if crop_w <= 200:
            active_crop_dir = "face_crop_168"
        elif 250 <= crop_w <= 280 and crop_h == crop_w:
            active_crop_dir = "face_crop_264"
        else:
            active_crop_dir = "face_crop" if crop_h == crop_w else f"face_crop_{crop_h}"
        face_crop = _count_ext(d / active_crop_dir, ".jpg")
        if face_crop == 0:
            # 兼容旧数据集：取任意 face_crop* 目录里数量最多的一个
            counts = [(_count_ext(sub, ".jpg"), sub.name) for sub in d.glob("face_crop*")
                      if sub.is_dir()]
            if counts:
                face_crop = max(counts)[0]
        crop_meta = {
            "video": meta.get("video", ""),
            "orig_w": meta.get("orig_w"),
            "orig_h": meta.get("orig_h"),
            "orig_fps": meta.get("orig_fps"),
            "frame_scale": meta.get("frame_scale"),
            "n_frames": meta.get("n_frames"),
            "crop_w": meta.get("crop_w", 328),
            "crop_h": crop_h,
            "mask_ref_mouth": bool(meta.get("mask_ref_mouth", False)),
            "landmark_stats": meta.get("landmark_stats", {}),
        }
        has_landmarks = lms > 0
        lms_coverage = (lms / frames) if frames else 0.0
        ready168 = frames > 0 and lms_coverage >= 0.98 and feats.is_file()
        ready256 = ready168
        ready328 = ready168
        out.append({
            "id": d.name,
            "name": d.name,
            "path": str(d),
            "rel": _rel(d),
            "frames": frames,
            "landmarks": lms,
            "landmark_coverage": round(lms_coverage, 4),
            "face_crops": face_crop,
            "has_audio": (d / "aud.wav").is_file(),
            "has_feature": feats.is_file(),
            "has_crop_meta": (d / "crop_coords.json").is_file(),
            "ready_168": ready168,
            "ready_256": ready256,
            "ready_328": ready328,
            "crop": crop_meta,
            "mtime": d.stat().st_mtime,
            "size_mb": _du_mb(d) if frames else 0,
            "preview": str(d / "full_body_img" / "0.jpg") if frames else "",
            "qc_sheet": str(d / "_qc_landmarks.jpg") if (d / "_qc_landmarks.jpg").is_file() else "",
        })
    return out


def list_datasets() -> list[dict]:
    return _cached("datasets", 8.0, _build_datasets)


def get_dataset(name: str) -> dict | None:
    for d in list_datasets():
        if d["id"] == name or Path(d["path"]).name == name:
            return d
    return None


# ── 训练曲线 ────────────────────────────────────────────────────────────
CSV_CANDIDATES = ("train_log.csv", "training_log.csv")


def read_csv_rows(path: Path) -> tuple[list[str], list[dict]]:
    if not path.is_file():
        return [], []
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f)
            cols = [c for c in (rd.fieldnames or []) if c]
            rows = []
            for raw in rd:
                row = {}
                for k, v in raw.items():
                    if k is None:
                        continue
                    try:
                        row[k] = float(v)  # type: ignore[arg-type]
                    except (TypeError, ValueError):
                        row[k] = v
                rows.append(row)
        return cols, rows
    except Exception:  # noqa: BLE001
        return [], []


def run_metrics(run_dir: str | Path) -> dict:
    d = Path(run_dir)
    if not d.is_absolute():
        d = ROOT / d
    result = {"dir": str(d), "rel": _rel(d), "csv": "", "columns": [], "rows": [],
              "summary": {}, "config": {}, "samples": [], "variant": ""}
    if not d.is_dir():
        return result
    for name in CSV_CANDIDATES:
        cols, rows = read_csv_rows(d / name)
        if rows:
            result["csv"] = str(d / name)
            result["columns"] = cols
            result["rows"] = rows
            # training_log.csv 为 168 写入，train_log.csv 为 328 写入
            result["variant"] = "168" if name == "training_log.csv" else "328"
            break
    result["summary"] = _read_json(d / "train_summary.json")
    if isinstance(result["summary"], dict) and result["summary"].get("variant"):
        result["variant"] = str(result["summary"]["variant"])
    for cand in ("last_ema.pth", "last.pth"):
        f = d / cand
        if f.is_file():
            v = checkpoint_variant(f)
            if v:
                result["variant"] = v
            break
    cfg = result["summary"].get("config") if isinstance(result["summary"], dict) else None
    result["config"] = cfg or {}
    try:
        samples = sorted(
            [p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".png")
             and (p.name.startswith("epoch_") or p.name.startswith("sample"))],
            key=lambda p: p.stat().st_mtime, reverse=True)[:8]
        result["samples"] = [{"path": str(p), "name": p.name,
                              "mtime": p.stat().st_mtime} for p in samples]
    except OSError:
        pass
    return result


# ── 权重 ────────────────────────────────────────────────────────────────
_VARIANT_CACHE: dict[tuple[str, float], str] = {}


def checkpoint_variant(path: str | Path) -> str:
    """判断 ckpt 属于 168 还是 328 管线。

    直接看 torch zip 里的 data.pkl 是否含 `down5.` 参数名（328 有 5 层下采样，
    168 只有 down1~down4），不加载张量，速度快且不受训练日志列差异影响。
    """
    p = Path(path)
    try:
        key = (str(p.resolve()), p.stat().st_mtime)
    except OSError:
        return ""
    if key in _VARIANT_CACHE:
        return _VARIANT_CACHE[key]
    variant = ""
    summary_path = p.parent / "train_summary.json"
    if summary_path.is_file():
        try:
            summary = _read_json(summary_path)
            sv = str(summary.get("variant", "")) if isinstance(summary, dict) else ""
            if sv in ("168", "256", "328"):
                _VARIANT_CACHE[key] = sv
                return sv
        except Exception:  # noqa: BLE001
            pass
    try:
        with zipfile.ZipFile(p) as z:
            pkl = next((n for n in z.namelist() if n.endswith("data.pkl")), None)
            if pkl:
                blob = z.read(pkl)
                is_unet = (b"outc." in blob or b"outc.weight" in blob) and (
                    b"inc." in blob or b"inc.conv" in blob)
                if is_unet:
                    if b"down5." in blob and b"up5." in blob:
                        # 256 与 328 同为 5 层 UNet：先检查目录名线索（如 *_256*）避免训练中误判
                        variant = "256" if "256" in p.parent.name else "328"
                    else:
                        variant = "168"
    except Exception:  # noqa: BLE001
        # 非 zip 格式（旧 torch.save）直接读文件头附近字节
        try:
            with open(p, "rb") as f:
                blob = f.read(4 * 1024 * 1024)
            if b"outc." in blob:
                variant = "328" if b"down5." in blob else "168"
        except Exception:  # noqa: BLE001
            variant = ""
    _VARIANT_CACHE[key] = variant
    return variant


def _ckpt_priority(name: str) -> tuple[int, str]:
    if name == "last_ema.pth":
        return (0, name)
    if name == "last.pth":
        return (1, name)
    if name == "best.pth":
        return (2, name)
    if name.endswith(".pth") and name[:-4].isdigit():
        return (3, f"{int(name[:-4]):06d}")
    return (4, name)


def _build_checkpoints() -> list[dict]:
    out: list[dict] = []
    if not CHECKPOINT_DIR.is_dir():
        return out
    for run in sorted(CHECKPOINT_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not run.is_dir():
            continue
        pths = [p for p in run.glob("*.pth") if p.is_file()]
        if not pths:
            continue
        pths.sort(key=lambda p: _ckpt_priority(p.name))
        summary = _read_json(run / "train_summary.json")
        cfg = summary.get("config", {}) if isinstance(summary, dict) else {}
        cols, rows = [], []
        for name in CSV_CANDIDATES:
            c, r = read_csv_rows(run / name)
            if r:
                cols, rows = c, r
                break
        variant = checkpoint_variant(pths[0])
        if not variant:
            # 不是 UNet 生成器（例如 SyncNet/判别器），不进入训练/推理选择列表
            continue
        last_loss = None
        if rows:
            last = rows[-1]
            last_loss = last.get("loss")
        files = []
        for p in pths[:24]:
            files.append({"name": p.name, "path": str(p), "size_mb": round(p.stat().st_size / 1024 ** 2, 1),
                          "mtime": p.stat().st_mtime})
        out.append({
            "id": run.name,
            "name": run.name,
            "path": str(run),
            "rel": _rel(run),
            "files": files,
            "variant": variant,
            "epochs_done": summary.get("epochs_done"),
            "final_loss": summary.get("final_loss", last_loss),
            "summary": summary,
            "config": cfg,
            "has_ema": (run / "last_ema.pth").is_file(),
            "mtime": run.stat().st_mtime,
        })
    return out


def list_checkpoints() -> list[dict]:
    return _cached("checkpoints", 8.0, _build_checkpoints)


def resolve_checkpoint(path_or_rel: str) -> Path | None:
    p = Path(path_or_rel)
    if not p.is_absolute():
        p = ROOT / p
    try:
        p = p.resolve()
    except OSError:
        return None
    if p.is_file() and p.suffix.lower() == ".pth":
        return p
    return None


# ── 视频 / 音频 / 结果 ──────────────────────────────────────────────────
def _iter_videos() -> list[dict]:
    seen: dict[str, dict] = {}

    def add(p: Path, source: str):
        try:
            rp = p.resolve()
            if not rp.is_file() or rp.suffix.lower() not in (".mp4", ".mov", ".mkv", ".webm", ".avi"):
                return
            if str(rp) in seen:
                return
            st = rp.stat()
            seen[str(rp)] = {"name": rp.name, "path": str(rp), "rel": _rel(rp),
                             "size_mb": round(st.st_size / 1024 ** 2, 1),
                             "mtime": st.st_mtime, "source": source}
        except OSError:
            return

    if UPLOADS_DIR.is_dir():
        for p in UPLOADS_DIR.iterdir():
            add(p, "上传")
    for d in list_datasets():
        meta = d.get("crop", {})
        if meta.get("video"):
            add(Path(meta["video"]), f"数据集 {d['name']}")
    for p in PIPELINE_DIR.glob("*.mp4"):
        add(p, "pipeline")
    for p in PROJECT_ROOT.glob("*.mp4"):
        add(p, "项目根")
    if ROOT != PROJECT_ROOT:
        for p in ROOT.glob("*.mp4"):
            add(p, "数据根")
    return sorted(seen.values(), key=lambda x: x["mtime"], reverse=True)[:80]


def list_videos() -> list[dict]:
    return _cached("videos", 8.0, _iter_videos)


def _iter_audios() -> list[dict]:
    seen: dict[str, dict] = {}

    def add(p: Path, source: str):
        try:
            rp = p.resolve()
            if not rp.is_file() or rp.suffix.lower() not in (".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg"):
                return
            if str(rp) in seen:
                return
            st = rp.stat()
            seen[str(rp)] = {"name": rp.name, "path": str(rp), "rel": _rel(rp),
                             "size_mb": round(st.st_size / 1024 ** 2, 2),
                             "mtime": st.st_mtime, "source": source}
        except OSError:
            return

    if UPLOADS_DIR.is_dir():
        for p in UPLOADS_DIR.iterdir():
            add(p, "上传")
    for d in list_datasets():
        add(Path(d["path"]) / "aud.wav", f"数据集 {d['name']}")
    add(ROOT / "aud.wav", "项目根")
    add(PIPELINE_DIR / "aud.wav", "pipeline")
    return sorted(seen.values(), key=lambda x: x["mtime"], reverse=True)[:80]


def list_audios() -> list[dict]:
    return _cached("audios", 8.0, _iter_audios)


def _iter_results() -> list[dict]:
    out = []
    if not RESULT_DIR.is_dir():
        return out
    for p in sorted(RESULT_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True)[:40]:
        try:
            st = p.stat()
            out.append({"name": p.name, "path": str(p), "rel": _rel(p),
                        "size_mb": round(st.st_size / 1024 ** 2, 1), "mtime": st.st_mtime})
        except OSError:
            continue
    return out


def list_results() -> list[dict]:
    return _cached("results", 5.0, _iter_results)


def overview() -> dict:
    return {
        "datasets": list_datasets(),
        "checkpoints": list_checkpoints(),
        "videos": list_videos(),
        "audios": list_audios(),
        "results": list_results(),
        "paths": {
            "root": str(ROOT),
            "pipeline": str(PIPELINE_DIR),
            "datasets": str(DATASET_DIR),
            "checkpoints": str(CHECKPOINT_DIR),
            "results": str(RESULT_DIR),
            "uploads": str(UPLOADS_DIR),
        },
    }


# ── 安全路径 ────────────────────────────────────────────────────────────
def safe_file(path: str) -> Path | None:
    """只允许读取 EchoFace 自身目录或数据根目录下的普通文件。"""
    try:
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        p = p.resolve()
        for root in SAFE_ROOTS:
            try:
                p.relative_to(Path(root).resolve())
                if p.is_file():
                    return p
            except ValueError:
                continue
    except Exception:  # noqa: BLE001
        return None
    return None


def dataset_summary(name: str) -> dict | None:
    ds = get_dataset(name)
    if not ds:
        return None
    return run_metrics(ds["path"])
