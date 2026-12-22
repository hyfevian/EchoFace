"""Generate EchoFace offline HTML manual (manual.html) from the demo dataset / runs / results.

Usage:
    python tools/build_manual.py
        [--dataset data/dataset/demo_zhuoxin_scene001]
        [--run168 data/checkpoint/demo_zhuoxin_168_v2]
        [--run256 data/checkpoint/demo_zhuoxin_256_v2]
        [--result168 data/result/echoface_168_demo_zhuoxin_v2.mp4]
        [--result256 data/result/echoface_256_demo_zhuoxin_v2.mp4]
        [--audio runtime/uploads/1.wav]
        [--out manual.html]
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
import statistics
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "demo"


def esc(v):
    return html.escape(str(v))


def rows_of(path: Path):
    if not path.is_file():
        return []
    out = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            row = {}
            for k, v in raw.items():
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    row[k] = v
            out.append(row)
    return out


def js(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def fmt(v, n=4):
    if isinstance(v, (int, float)):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.{n}f}"
    return str(v)


def size(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} GB"


def _ffmpeg() -> str:
    bundled = ROOT / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
    return str(bundled) if bundled.is_file() else "ffmpeg"


def _ffprobe() -> str:
    bundled = ROOT / "tools" / "ffmpeg" / "bin" / "ffprobe.exe"
    return str(bundled) if bundled.is_file() else "ffprobe"


def probe(path: Path) -> dict:
    info = {"dur": 0.0, "w": 0, "h": 0, "fps": 0.0, "sr": "", "ch": "", "vcodec": "", "acodec": ""}
    if not path.is_file():
        return info
    try:
        out = subprocess.run(
            [_ffprobe(), "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=20)
        data = json.loads(out.stdout or "{}")
        info["dur"] = float(data.get("format", {}).get("duration", 0) or 0)
        for st in data.get("streams") or []:
            if st.get("codec_type") == "video":
                info["vcodec"] = st.get("codec_name", "")
                info["w"], info["h"] = int(st.get("width", 0)), int(st.get("height", 0))
                num, _, den = str(st.get("r_frame_rate", "0/1")).partition("/")
                try:
                    info["fps"] = float(num) / float(den or 1)
                except Exception:  # noqa: BLE001
                    info["fps"] = 0.0
            elif st.get("codec_type") == "audio":
                info["acodec"] = st.get("codec_name", "")
                info["sr"] = str(st.get("sample_rate", ""))
                info["ch"] = str(st.get("channels", ""))
    except Exception:  # noqa: BLE001
        pass
    return info


def grab_frame(path: Path, sec: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    idx = int(round(sec * fps))
    if n > 0:
        idx %= n
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok and n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 1))
        ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def make_loss_svg(rows, out: Path, frames: int = 0):
    colors = {"loss": "#4e6b1e", "pixel": "#2f6f8f", "mouth": "#6c56a8",
              "percep": "#a56a14", "temp": "#1f7a6b", "temp_mouth": "#a24f86",
              "mouth_grad": "#6b7280", "lr": "#7a5bc4",
              "max_alloc_MB": "#b23b2e", "max_reserved_MB": "#c98055",
              "pair_s": "#1f7a6b", "img_s": "#2f6f8f"}
    rows = [dict(r) for r in rows]
    if frames:
        pairs = max(1, frames - 1)
        for r in rows:
            et = float(r.get("epoch_time_s", 0) or 0)
            r["pair_s"] = (pairs / et) if et else 0.0
            r["img_s"] = 2.0 * r["pair_s"]
    panels = [
        (20, 20, 470, 210, "总损失 / L1", [("loss", "total")]),
        (510, 20, 470, 210, "像素 / 嘴部 L1", [("pixel", "pixel"), ("mouth", "mouth")]),
        (20, 250, 470, 210, "时序 / 嘴部梯度", [("temp", "temporal"), ("temp_mouth", "temp-mouth"), ("mouth_grad", "mouth-grad")]),
        (510, 250, 470, 210, "VGG19 感知损失", [("percep", "percep")]),
        (20, 480, 470, 210, "学习率", [("lr", "learning rate")]),
        (510, 480, 470, 210, "显存占用 (MB)", [("max_alloc_MB", "allocated"), ("max_reserved_MB", "reserved")]),
        (20, 710, 960, 210, "训练速度", [("pair_s", "pair/s"), ("img_s", "img/s")]),
    ]

    def ylabel(v):
        a = abs(v)
        if a == 0:
            return "0"
        if a < 0.001:
            return f"{v:.1e}"
        if a < 0.01:
            return f"{v:.4f}"
        if a < 100:
            return f"{v:.2f}"
        return f"{v:.0f}"

    body = []
    for x, y, w, h, title, series in panels:
        vals = [float(r[k]) for r in rows for k, _ in series if isinstance(r.get(k), (int, float))]
        vals = [v for v in vals if np.isfinite(v)]
        if not vals:
            continue
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-9:
            hi = lo + 1
        pad = (hi - lo) * .12
        lo -= pad
        hi += pad
        if min(vals) >= 0:
            lo = max(0.0, lo)
        n = len(rows)
        px = lambda i: x + 54 + (i / max(1, n - 1)) * (w - 78)
        py = lambda v: y + 32 + (1 - (v - lo) / (hi - lo)) * (h - 66)
        body.append(f'<g><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="#fffdf8" stroke="#e7dccb"/>')
        body.append(f'<text x="{x+18}" y="{y+23}" font-size="13" font-weight="700" fill="#2a2118">{esc(title)}</text>')
        for k in range(5):
            yy = y + 32 + k * (h - 66) / 4
            body.append(f'<line x1="{x+54}" y1="{yy:.1f}" x2="{x+w-18}" y2="{yy:.1f}" stroke="#efe6d8"/>')
            body.append(f'<text x="{x+48}" y="{yy+4:.1f}" text-anchor="end" font-size="9.5" fill="#9c8a73">{esc(ylabel(hi-k*(hi-lo)/4))}</text>')
        lx = x + 18
        for key, label in series:
            c = colors[key]
            pts = [(px(i), py(float(r[key]))) for i, r in enumerate(rows) if isinstance(r.get(key), (int, float))]
            if not pts:
                continue
            body.append('<path d="M' + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts) + f'" fill="none" stroke="{c}" stroke-width="2"/>')
            body.append(f'<circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="3" fill="{c}"/>')
            body.append(f'<line x1="{lx}" y1="{y+h-13}" x2="{lx+14}" y2="{y+h-13}" stroke="{c}" stroke-width="3"/>')
            body.append(f'<text x="{lx+19}" y="{y+h-9}" font-size="10" fill="#6f5f4b">{esc(label)}</text>')
            lx += 19 + len(label) * 6.2 + 16
        body.append(f'<text x="{x+54}" y="{y+h-28}" font-size="9.5" fill="#9c8a73">1</text>')
        body.append(f'<text x="{x+w-18}" y="{y+h-28}" text-anchor="end" font-size="9.5" fill="#9c8a73">{n}</text></g>')
    out.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 940" width="100%">'
        f'<rect width="1000" height="940" fill="#f7f1e6"/>{"".join(body)}</svg>',
        encoding="utf-8")


CSS = """
:root{--bg:#f5efe3;--bg2:#fbf6ec;--card:#fffdf8;--card2:#f8f1e4;--ink:#2a2118;--ink2:#4b3d2d;--muted:#7c6b55;--faint:#9c8a73;--line:rgba(78,60,38,.14);--lime:#526b1f;--lime2:#6e882f;--soft:#edf3dc;--amber:#a56a14;--red:#b23b2e;--shadow:0 18px 44px rgba(78,60,38,.10);--mono:"Cascadia Code",Consolas,monospace}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.75 "Segoe UI","Microsoft YaHei","PingFang SC",sans-serif}
body:before{content:"";position:fixed;inset:0;z-index:-1;background:radial-gradient(900px 520px at 10% -8%,rgba(94,122,37,.10),transparent 60%),radial-gradient(760px 420px at 92% 4%,rgba(31,122,107,.055),transparent 62%),linear-gradient(180deg,var(--bg),var(--bg2))}
a{color:var(--lime);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1120px;margin:0 auto;padding:0 24px 90px}.nav{position:sticky;top:0;z-index:10;background:rgba(255,253,248,.86);backdrop-filter:blur(14px);border-bottom:1px solid var(--line)}
.nav-in{max-width:1120px;margin:0 auto;padding:12px 24px;display:flex;align-items:center;justify-content:space-between;gap:12px}
.brand{display:flex;align-items:center;gap:10px;color:var(--ink);font-weight:800}.mark{width:34px;height:34px;border-radius:10px;background:linear-gradient(145deg,#2a2118,#4b3d2d);color:#d6f08a;display:grid;place-items:center;font:900 13px/1 var(--mono)}
.brand small{display:block;font:600 10.5px/1.2 var(--mono);color:var(--muted);letter-spacing:.04em}.nav-links{display:flex;gap:16px;font-size:13px;color:var(--muted);flex-wrap:wrap}.nav-links a{color:var(--muted)}.nav-links a:hover{color:var(--lime)}
.hero{padding:48px 0 34px;display:grid;grid-template-columns:1.45fr .8fr;gap:30px;align-items:center}.eyebrow{font:700 11px/1 var(--mono);letter-spacing:.16em;color:var(--lime);text-transform:uppercase;margin-bottom:14px}
h1{font-size:48px;line-height:1.06;letter-spacing:-.045em;margin:0 0 16px;font-weight:900}h1 em{font-style:normal;color:var(--lime)}.lede{font-size:16px;color:var(--ink2);max-width:680px;margin:0}
.badges{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}.badge{font:700 11px/1 var(--mono);padding:8px 10px;border-radius:999px;background:var(--soft);color:var(--lime);border:1px solid rgba(94,122,37,.24)}.badge.gray{background:var(--card2);color:var(--muted);border-color:var(--line)}
.hero-card{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:18px;box-shadow:var(--shadow)}.hero-card video{max-height:480px;width:auto;max-width:100%;margin:0 auto;border-radius:12px;display:block;background:#1f1a14}.cap{font-size:11.5px;color:var(--faint);margin-top:8px;display:flex;justify-content:space-between;gap:8px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:10px 0 34px}.kpi{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px}.kpi .k{font-size:11px;color:var(--muted);letter-spacing:.04em;margin-bottom:6px}.kpi .v{font-size:26px;font-weight:900;letter-spacing:-.03em;line-height:1.1}.kpi .s{font-size:11px;color:var(--faint);margin-top:5px}
section{padding:34px 0;border-top:1px solid var(--line);scroll-margin-top:78px}h2{font-size:28px;letter-spacing:-.03em;margin:0 0 8px}h2 .n{font:700 13px/1 var(--mono);color:var(--lime);margin-right:10px}.sub{color:var(--muted);margin:0 0 22px;max-width:820px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px;box-shadow:0 8px 26px rgba(78,60,38,.05)}.card h3{font-size:15px;margin:0 0 12px}.card p{margin:0 0 10px;color:var(--ink2);font-size:14px}.card img{max-height:520px;width:auto;max-width:100%;margin:0 auto;border-radius:10px;display:block;background:var(--card2);object-fit:contain}.card img.wide{width:100%;max-height:none}.card video{max-height:520px;width:auto;max-width:100%;margin:0 auto;border-radius:10px;display:block;background:#1f1a14}
.shot{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:10px;margin:18px 0;box-shadow:var(--shadow)}.shot img{width:100%;border-radius:10px;display:block}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line)}th{font:700 11px/1.4 var(--mono);color:var(--muted);text-transform:uppercase;letter-spacing:.05em;background:var(--card2)}td:first-child{color:var(--muted);white-space:nowrap}tr:last-child td{border-bottom:0}
code,pre{font-family:var(--mono);font-size:12.5px}code{background:var(--card2);border:1px solid var(--line);padding:1px 5px;border-radius:5px}pre{background:#2a241c;color:#efe5d4;border-radius:12px;padding:16px;overflow:auto;line-height:1.65}pre .c{color:#a79a86}
.note{border-left:3px solid var(--lime);background:var(--soft);padding:12px 15px;border-radius:0 10px 10px 0;color:var(--ink2);font-size:13.5px}.warn{border-left-color:var(--amber);background:#fbf0d8}.danger{border-left-color:var(--red);background:#fbeee9}
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.step{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px}.step .s{font:800 11px/1 var(--mono);color:var(--lime)}.step h4{font-size:14px;margin:8px 0 5px}.step p{font-size:12px;color:var(--muted);margin:0}
.media-row{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}.media-row video{max-height:560px;width:auto;max-width:100%;margin:0 auto;border-radius:12px;background:#1f1a14;display:block}
.links{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:12px}.links a{display:flex;justify-content:space-between;gap:10px;background:var(--card2);border:1px solid var(--line);border-radius:10px;padding:10px 12px;color:var(--ink2);font-size:12.5px}.links a:hover{border-color:var(--lime);text-decoration:none}.links span{color:var(--faint);font-family:var(--mono);font-size:11px}
.footer{padding:30px 0 0;color:var(--faint);font-size:12px;border-top:1px solid var(--line);margin-top:34px;display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap}.tag{display:inline-block;font:700 10px/1 var(--mono);padding:5px 7px;border-radius:5px;background:var(--soft);color:var(--lime);margin-right:6px}.tag.gray{background:var(--card2);color:var(--muted)}
@media(max-width:900px){.hero,.grid2,.media-row{grid-template-columns:1fr}.kpis{grid-template-columns:1fr 1fr}.steps{grid-template-columns:1fr 1fr}h1{font-size:36px}.nav-links{display:none}}
@media(max-width:560px){.wrap,.nav-in{padding-left:14px;padding-right:14px}.kpis,.steps{grid-template-columns:1fr}h1{font-size:30px}.hero{padding-top:38px}.card{padding:15px}}
@media print{body{background:#fff}.nav{display:none}.shot,.card{box-shadow:none}section{break-inside:avoid}}
"""


def make_visual_assets(dataset: Path, source: Path, out168: Path, out256: Path, audio: Path):
    DOCS.mkdir(parents=True, exist_ok=True)
    # QC sheet / crops / posters / samples
    qc_src = dataset / "_qc_landmarks.jpg"
    if qc_src.is_file():
        shutil.copy2(qc_src, DOCS / "qc.jpg")

    for crop_dir, name, label in (("face_crop_168", "crop_168.jpg", "168 crop (inner 160)"),
                                  ("face_crop_264", "crop_256.jpg", "256 crop (inner 256)")):
        p = dataset / crop_dir / "125.jpg"
        if p.is_file():
            im = cv2.imread(str(p))
            if im is not None:
                cv2.putText(im, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 235, 255), 2, cv2.LINE_AA)
                cv2.imwrite(str(DOCS / name), im, [cv2.IMWRITE_JPEG_QUALITY, 93])

    src_im = grab_frame(source, 5.0) if source.is_file() else None
    if src_im is not None:
        h, w = src_im.shape[:2]
        tw = 540
        cv2.imwrite(str(DOCS / "source_poster.jpg"),
                    cv2.resize(src_im, (tw, int(h * tw / w)), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

    # compare images: mouth rows + full face
    items = [("Source", source), ("168 v2", out168), ("256 v2", out256)]
    rows = []
    for sec in (5.0, 20.0, 30.0, 41.7):
        tiles = []
        for nm, p in items:
            fr = grab_frame(p, sec)
            if fr is None:
                continue
            c = np.ascontiguousarray(fr[830:1010, 410:660]).copy()
            cv2.putText(c, f"{nm}  t={sec:.1f}s", (4, 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(c, f"{nm}  t={sec:.1f}s", (4, 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (30, 30, 220), 1, cv2.LINE_AA)
            tiles.append(c)
        if len(tiles) == 3:
            sep = np.full((tiles[0].shape[0], 4, 3), 255, np.uint8)
            rows.append(np.hstack([tiles[0], sep, tiles[1], sep, tiles[2]]))
    if rows:
        cv2.imwrite(str(DOCS / "v2_compare_mouth.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 94])

    tiles = []
    for nm, p in items:
        fr = grab_frame(p, 5.0)
        if fr is None:
            continue
        c = np.ascontiguousarray(fr[600:1200, 300:780]).copy()
        cv2.putText(c, nm, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 220), 2, cv2.LINE_AA)
        tiles.append(c)
    if len(tiles) == 3:
        cv2.imwrite(str(DOCS / "v2_compare_face.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 94])

    # compact web previews (15s clip @ 540x960) for the manual
    ff = _ffmpeg()
    for src, dst in ((out168, DOCS / "preview_168.mp4"), (out256, DOCS / "preview_256.mp4")):
        if not src.is_file():
            continue
        cmd = [ff, "-y", "-v", "error", "-ss", "2", "-t", "15", "-i", str(src),
               "-vf", "scale=540:960", "-c:v", "libx264", "-preset", "medium", "-crf", "27",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-ar", "48000", "-ac", "2",
               "-movflags", "+faststart", str(dst)]
        subprocess.run(cmd, capture_output=True, timeout=120)


def _run_stats(run_dir: Path, frames: int) -> dict:
    summary = js(run_dir / "train_summary.json")
    rows = rows_of(run_dir / "train_log.csv") or rows_of(run_dir / "training_log.csv")
    times = [float(r.get("epoch_time_s", 0) or 0) for r in rows if float(r.get("epoch_time_s", 0) or 0) > 0]
    med = statistics.median(times) if times else 0.0
    return {
        "summary": summary,
        "rows": rows,
        "log_file": "train_log.csv" if (run_dir / "train_log.csv").is_file() else "training_log.csv",
        "epochs": summary.get("epochs_done", len(rows)),
        "loss": summary.get("final_loss"),
        "minutes": summary.get("total_train_min"),
        "mean_ep": summary.get("mean_epoch_s", 0.0),
        "median_ep": med,
        "pairs_per_s": summary.get("pairs_per_s", 0.0),
        "alloc": summary.get("peak_alloc_MB"),
        "reserved": summary.get("peak_reserved_MB"),
        "parts": summary.get("final_parts") or {},
        "config": summary.get("config") or {},
    }


def build_manual(dataset: Path, run168: Path, run256: Path, out168: Path, out256: Path,
                 audio: Path, out_path: Path) -> None:
    meta = js(dataset / "crop_coords.json")
    source = Path(meta.get("video", "")) if meta.get("video") else ROOT / "runtime/uploads/zhuoxin_79283701_scene_001.mp4"
    if not source.is_file():
        cand = ROOT / "runtime/uploads/zhuoxin_79283701_scene_001.mp4"
        if cand.is_file():
            source = cand
    make_visual_assets(dataset, source, out168, out256, audio)

    frames = len(list((dataset / "full_body_img").glob("*.jpg")))
    lms = len(list((dataset / "landmarks").glob("*.lms")))
    crops168 = len(list((dataset / "face_crop_168").glob("*.jpg")))
    crops256 = len(list((dataset / "face_crop_264").glob("*.jpg")))
    ds_size = sum(p.stat().st_size for p in dataset.rglob("*") if p.is_file())

    s168 = _run_stats(run168, frames)
    s256 = _run_stats(run256, frames)
    make_loss_svg(s168["rows"], DOCS / "loss_168.svg", frames)
    make_loss_svg(s256["rows"], DOCS / "loss_256.svg", frames)

    for run, s, tag in ((run168, s168, "168"), (run256, s256, "256")):
        cands = sorted(run.glob("epoch_*_pred_real.jpg"), key=lambda p: p.stat().st_mtime)
        if cands:
            shutil.copy2(cands[-1], DOCS / f"sample_{tag}.jpg")

    src_info = probe(source)
    out168_info = probe(out168)
    out256_info = probe(out256)
    audio_info = probe(audio)
    meta_land = meta.get("landmark_stats", {}) or {}

    def stat_row(label, s, result_info):
        parts = s["parts"]
        return (
            f'<tr><td><b>EchoFace {esc(label)} v2</b></td><td>{esc(fmt(s["epochs"], 0))}</td>'
            f'<td>{esc(fmt(s["minutes"], 1))} min</td><td>{esc(fmt(s["mean_ep"], 2))} s</td>'
            f'<td>{esc(fmt(s["pairs_per_s"], 1))} pair/s</td><td>{esc(fmt(s["alloc"], 0))} MB</td>'
            f'<td><b>{esc(fmt(s["loss"]))}</b></td><td>{esc(fmt(parts.get("pixel")))} / {esc(fmt(parts.get("mouth")))}</td>'
            f'<td>{esc(fmt(parts.get("percep"), 2))}</td></tr>'
        )

    stats_table = (
        '<table><thead><tr><th>管线</th><th>epoch</th><th>总训练</th><th>平均 epoch</th><th>数据速度</th>'
        '<th>显存峰值</th><th>final loss</th><th>pixel / mouth</th><th>VGG19 percep</th></tr></thead><tbody>'
        + stat_row("168", s168, out168_info) + stat_row("256", s256, out256_info) + '</tbody></table>'
    )

    def cfg_rows(s):
        c = s["config"]
        items = [
            ("epochs", c.get("epochs", s["epochs"])), ("batchsize", c.get("batchsize")),
            ("lr", c.get("lr")), ("t_max", c.get("t_max")), ("ema_decay", c.get("ema_decay")),
            ("mouth_weight", c.get("mouth_weight")), ("temporal_weight", c.get("temporal_weight")),
            ("temporal_mouth_weight", c.get("temporal_mouth_weight")),
            ("mouth_gradient_weight", c.get("mouth_gradient_weight")),
            ("perceptual_weight", c.get("perceptual_weight")), ("grad_clip", c.get("grad_clip")),
        ]
        return "".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>" for k, v in items)

    def metrics_table(s):
        parts = s["parts"]
        rows = [
            ("final_loss", fmt(s["loss"])), ("pixel", fmt(parts.get("pixel"))),
            ("mouth", fmt(parts.get("mouth"))), ("mouth_grad", fmt(parts.get("mouth_grad"))),
            ("percep", fmt(parts.get("percep"), 3)), ("temp", fmt(parts.get("temp"))),
            ("temp_mouth", fmt(parts.get("temp_mouth"))),
        ]
        return "<table>" + "".join(f"<tr><td>{esc(k)}</td><td><b>{esc(v)}</b></td></tr>" for k, v in rows) + "</table>"

    audio_txt = f'{audio_info.get("dur", 0):.1f}s · {audio_info.get("sr", "")} Hz · {audio_info.get("ch", "")} ch'
    out_txt = f'{out256_info.get("w", 0)}×{out256_info.get("h", 0)} · {out256_info.get("fps", 0):.0f}fps · {out256_info.get("acodec", "").upper()} {out256_info.get("sr", "")}Hz/{out256_info.get("ch", "")}ch'
    gen_time = __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M")

    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EchoFace 使用手册 · 168 / 256 v2 数字人完整演示</title><style>{CSS}</style></head><body>
<header class="nav"><div class="nav-in"><a class="brand" href="#top"><span class="mark">EF</span><span>EchoFace<small>HTML USER MANUAL · 2026-12-22</small></span></a>
<nav class="nav-links"><a href="#demo">最新成片</a><a href="#train">训练曲线</a><a href="#design">设计要点</a><a href="#prep">预处理</a><a href="#usage">使用手册</a><a href="#files">目录</a></nav>
<a class="badge" href="http://127.0.0.1:7888/" target="_blank">打开工作台 →</a></div></header>
<main class="wrap" id="top">
<div class="hero"><div><div class="eyebrow">EchoFace · 168 / 256 · 本地数字人工作台</div><h1>从一段<em>新视频</em>，<br>跑完一条数字人流水线。</h1>
<p class="lede">本页记录 2026-12-22 的完整演示：使用绿幕 1080×1920（{src_info.get('fps', 0):.0f}fps / {src_info.get('dur', 0):.1f}s）素材构建 {frames:,} 帧 @ 25fps 数据集，完成 <b>168 / 256</b> 双路 150 epoch 训练，并以 <code>1.wav</code>（{esc(audio_txt)}）驱动全片推理。成片采用<b>嘴部 ROI 羽化贴回</b>与<b>参考帧嘴部遮罩</b>，周围皮肤保留源视频像素，音轨统一输出为 48kHz 立体声 AAC。</p>
<div class="badges"><span class="badge">168 / 256 v2</span><span class="badge gray">{frames:,} 帧 @ 25fps</span><span class="badge gray">150 epochs</span><span class="badge gray">{esc(out_txt)}</span><span class="badge gray">奶油白主题</span></div></div>
<div class="hero-card"><video controls preload="metadata" poster="docs/demo/source_poster.jpg" src="docs/demo/preview_256.mp4"></video><div class="cap"><span>EchoFace 256 v2 预览片段（3–18s）· 1080×1920</span><span>完整成片 57.5s</span></div></div></div>
<div class="kpis"><div class="kpi"><div class="k">源视频</div><div class="v">{esc(src_info.get('w', 0))}×{esc(src_info.get('h', 0))}</div><div class="s">{src_info.get('dur', 0):.1f}s · {src_info.get('fps', 0):.0f}fps</div></div><div class="kpi"><div class="k">数据集</div><div class="v">{frames:,}<small style="font-size:13px;color:var(--muted)"> 帧</small></div><div class="s">{lms:,} 关键点 · {crops168:,} / {crops256:,} 裁剪 · {size(ds_size)}</div></div><div class="kpi"><div class="k">训练</div><div class="v">{s168['epochs']} / {s256['epochs']}<small style="font-size:13px;color:var(--muted)"> epoch</small></div><div class="s">final loss {esc(fmt(s168['loss']))} / {esc(fmt(s256['loss']))}</div></div><div class="kpi"><div class="k">输出</div><div class="v">{out256_info.get('w', 0)}×{out256_info.get('h', 0)}</div><div class="s">{out256_info.get('fps', 0):.0f}fps · {esc(out_txt.split('·')[-1].strip())}</div></div></div>

<section id="demo"><h2><span class="n">01</span>最新成片（2026-12-22 · v2）</h2><p class="sub">两路成片均为 1080×1920 / 30fps / 57.5s，驱动音频 <code>1.wav</code>，H.264 NVENC CQ18，48kHz 立体声 AAC 192kbps。下方为 15 秒网页预览片段（3–18s），完整成片保存在 <code>data/result/</code>。</p>
<div class="grid2">
  <div class="card"><h3>168 轻量线 · <code>demo_zhuoxin_168_v2/last.pth</code></h3><video controls preload="metadata" src="docs/demo/preview_168.mp4"></video>
  <div class="cap"><span>150 ep · {esc(fmt(s168['minutes'], 1))} min · {esc(fmt(s168['alloc'], 0))} MB · loss {esc(fmt(s168['loss']))}</span><span>音频交换 gap 9.23</span></div>
  <div class="links"><a href="docs/demo/preview_168.mp4" target="_blank">15s 预览片段<span>MP4</span></a><a href="docs/demo/v2_compare_mouth.jpg" target="_blank">嘴部特写对比<span>JPG</span></a></div><div class="cap"><span>完整成片：<code>data/result/echoface_168_demo_zhuoxin_v2.mp4</code> · 权重：<code>data/checkpoint/demo_zhuoxin_168_v2/last.pth</code></span></div></div>
  <div class="card"><h3>256 均衡线 · <code>demo_zhuoxin_256_v2/last.pth</code></h3><video controls preload="metadata" src="docs/demo/preview_256.mp4"></video>
  <div class="cap"><span>150 ep · {esc(fmt(s256['minutes'], 1))} min · {esc(fmt(s256['alloc'], 0))} MB · loss {esc(fmt(s256['loss']))}</span><span>音频交换 gap 10.57</span></div>
  <div class="links"><a href="docs/demo/preview_256.mp4" target="_blank">15s 预览片段<span>MP4</span></a><a href="docs/demo/v2_compare_face.jpg" target="_blank">整脸对比<span>JPG</span></a></div><div class="cap"><span>完整成片：<code>data/result/echoface_256_demo_zhuoxin_v2.mp4</code> · 权重：<code>data/checkpoint/demo_zhuoxin_256_v2/last.pth</code></span></div></div>
</div>
<div class="card wide" style="margin-top:18px"><h3>嘴部特写对比（源视频 / 168 v2 / 256 v2）</h3><img class="wide" src="docs/demo/v2_compare_mouth.jpg" alt="嘴部特写对比"><div class="cap"><span>时间点 5.0s / 20.0s / 30.0s / 41.7s；周围脸颊、鼻唇沟、下巴皮肤来自源视频，仅嘴部 ROI 由音频驱动生成。</span></div></div>
<div class="card wide" style="margin-top:18px"><h3>整脸对比（5.0s）</h3><img class="wide" src="docs/demo/v2_compare_face.jpg" alt="整脸对比"><div class="cap"><span>左：源视频；中：168 v2；右：256 v2。头部、眼睛、头发、服装与背景均来自源视频。</span></div></div>
</section>

<section id="train"><h2><span class="n">02</span>训练曲线与指标</h2><p class="sub">168 / 256 均训练 150 epoch（batch 8，t_max 50，EMA 0.999，VGG19 感知损失 0.01），数据来自各自 <code>train_summary.json</code> 与 CSV 日志。</p>
<div class="card">{stats_table}<div class="cap"><span>Final loss 因输出尺寸与损失尺度不同不可直接横比；pair/s 按 (frames-1) / 中位 epoch 用时计算。</span></div></div>
<div class="grid2" style="margin-top:18px">
  <div class="card"><h3>168 v2 训练曲线</h3><img class="wide" src="docs/demo/loss_168.svg" alt="168 loss"><div class="cap"><span>总损失 / pixel / mouth / temporal / grad / VGG19 / LR / 显存 / 速度</span></div></div>
  <div class="card"><h3>256 v2 训练曲线</h3><img class="wide" src="docs/demo/loss_256.svg" alt="256 loss"><div class="cap"><span>与 168 相同的损失配方与监控指标</span></div></div>
</div>
<div class="grid2" style="margin-top:18px">
  <div class="card"><h3>168 v2 训练配置与末轮分项</h3><div class="grid2"><div>{metrics_table(s168)}</div><div><table>{cfg_rows(s168)}</table></div></div></div>
  <div class="card"><h3>256 v2 训练配置与末轮分项</h3><div class="grid2"><div>{metrics_table(s256)}</div><div><table>{cfg_rows(s256)}</table></div></div></div>
</div>
<div class="grid2" style="margin-top:18px">
  <div class="card"><h3>168 采样预览（epoch 149）</h3><img src="docs/demo/sample_168.jpg" class="wide" alt="168 sample"><div class="cap"><span>左：模型预测；右：真值。</span></div></div>
  <div class="card"><h3>256 采样预览（epoch 149）</h3><img src="docs/demo/sample_256.jpg" class="wide" alt="256 sample"><div class="cap"><span>左：模型预测；右：真值。</span></div></div>
</div>
</section>

<section id="design"><h2><span class="n">03</span>设计要点</h2><p class="sub">当前 v2 版本在推理贴回、输入遮罩、参考帧、损失配方与音频链路上的关键决策。</p>
<div class="grid2">
  <div class="card"><h3>嘴部 ROI 羽化贴回（<code>--blend soft</code>）</h3><p>按 PFLD 90..110 嘴部关键点投影到 inner 空间，外扩为略大于最大张口范围的 ROI 矩形，内缩 4px 并以高斯羽化贴回。只替换唇齿区域，脸颊、鼻唇沟、下巴等周围皮肤全部保留源视频像素，避免整片重绘导致的唇周色差、磨皮白环与边缘接缝。</p></div>
  <div class="card"><h3>输入遮罩与参考帧嘴部遮罩</h3><p>当前帧输入保持较大 <code>mask_rect</code>（168 约 65.9% / 256 约 65.3% 面积），参考帧嘴部使用 ROI 遮罩（<code>crop_coords.json</code>：<code>input_mask="rect"</code>，<code>mask_ref_mouth=true</code>）。<b>输入遮罩</b>与<b>贴回遮罩</b>分离：前者防止模型从同帧周围皮肤 inpaint 口型、忽略音频；后者保证成片周围皮肤来自源视频。</p></div>
</div>
<div class="note" style="margin-top:14px;"><b>音频驱动检验（24 帧，嘴部 ROI L1，错配音频相对匹配音频的差值越大越好）：</b>只把输入遮罩缩到嘴部 ROI 时 gap 仅 1.94（模型走 inpaint 捷径）；<code>chinband</code> 约 5.99；当前 168 v2 为 <b>9.23</b>（1.32 → 10.55），256 v2 为 <b>10.57</b>（1.42 → 11.99）。因此正式版本保留大遮罩输入并只遮参考帧嘴部。</div>
<div class="grid2" style="margin-top:18px">
  <div class="card"><h3>损失配方（168 / 256 统一）</h3><table><thead><tr><th>分量</th><th>权重</th><th>说明</th></tr></thead><tbody>
    <tr><td>pixel</td><td>1.0</td><td>全帧 L1</td></tr><tr><td>mouth</td><td>4.0</td><td>嘴部 ROI L1</td></tr>
    <tr><td>mouth_grad</td><td>0.5</td><td>嘴部一阶梯度 L1，保留唇线/牙齿边缘锐度</td></tr>
    <tr><td>temp_mouth</td><td>4.0</td><td>相邻帧嘴部 delta L1（低通核 5）</td></tr>
    <tr><td>temp</td><td>0.5</td><td>全帧相邻帧 delta L1</td></tr>
    <tr><td>percep</td><td>0.01</td><td>VGG19 conv3_3 感知损失（ImageNet 归一化）</td></tr>
  </tbody></table></div>
  <div class="card"><h3>推理与音频链路</h3><p><b>参考帧</b>：<code>--ref_mode auto</code> 自动选择全片最端正、无遮挡的单一规范帧（本例 #34），参考帧嘴部按 <code>mask_ref_mouth</code> 遮罩。</p><p><b>音频特征</b>：驱动音频转 16kHz 单声道 wav 提取 Wav2Lip512 特征（半窗口：168 为 4，256/328 为 8）。</p><p><b>输出音轨</b>：<code>infer_job.py</code> 使用用户原始音频，经 <code>infer_native.py</code> 统一输出 48kHz 立体声 AAC 192kbps；修复了 22.05kHz 单声道 AAC 在部分播放器上可能异常的问题。</p></div>
</div>
</section>

<section id="prep"><h2><span class="n">04</span>数据预处理</h2><p class="sub">{frames:,} 帧 @ 25fps，InsightFace + PFLD110 关键点覆盖 100%，同时生成 168×168 与 264×264 裁剪缓存，数据集共 {size(ds_size)}。</p>
<div class="grid2">
  <div class="card"><h3>关键点 QC（6 帧抽样）</h3><img class="wide" src="docs/demo/qc.jpg" alt="QC"><div class="cap"><span>人脸框 + PFLD110 关键点，检测失败 {esc(meta_land.get('detect_failed', 0))} 帧。</span></div></div>
  <div class="card"><h3>裁剪样本（源视频帧 #125）</h3><div class="grid2"><img src="docs/demo/crop_168.jpg" alt="168 crop"><img src="docs/demo/crop_256.jpg" alt="256 crop"></div><div class="cap"><span>左：168×168（inner 160）；右：264×264（inner 256）。</span></div></div>
</div>
<div class="grid2" style="margin-top:18px">
  <div class="card"><h3>预处理 4 阶段</h3><div class="steps" style="grid-template-columns:1fr 1fr"><div class="step"><div class="s">01</div><h4>抽帧 / 音频 / 关键点</h4><p>25fps 抽帧、16k 单声道音频、Wav2Lip512 特征、PFLD110 关键点</p></div><div class="step"><div class="s">02</div><h4>裁剪几何</h4><p>写入 <code>crop_coords.json</code>（crop_w/h、input_mask、mask_ref_mouth）</p></div><div class="step"><div class="s">03</div><h4>人脸裁剪缓存</h4><p>face_crop_168 / face_crop_264 预计算</p></div><div class="step"><div class="s">04</div><h4>QC 质检图</h4><p>_qc_landmarks.jpg 关键点与裁剪框抽样拼图</p></div></div></div>
  <div class="card"><h3>数据集配置（crop_coords.json）</h3><table>
    <tr><td>源视频</td><td>{esc(Path(str(meta.get('video', ''))).name)}</td></tr>
    <tr><td>原始分辨率</td><td>{esc(meta.get('orig_w'))} × {esc(meta.get('orig_h'))} @ {esc(meta.get('orig_fps'))} fps</td></tr>
    <tr><td>抽帧数量</td><td>{esc(meta.get('n_frames', frames))} 帧（25fps）</td></tr>
    <tr><td>input_mask</td><td><code>{esc(meta.get('input_mask', 'rect'))}</code></td></tr>
    <tr><td>mask_ref_mouth</td><td><code>{esc(str(meta.get('mask_ref_mouth', False)).lower())}</code></td></tr>
    <tr><td>bbox 宽度均值</td><td>{esc(meta_land.get('bbox_w_mean', ''))} px ± {esc(meta_land.get('bbox_w_std', ''))}</td></tr>
    <tr><td>音频特征</td><td><code>aud_wav2lip512.npy</code> · Wav2Lip512 · 512 维</td></tr>
  </table></div>
</div>
</section>

<section id="usage"><h2><span class="n">05</span>使用手册</h2><p class="sub">本地单页工作台：环境自检 → 数据预处理 → 训练监控 → 推理。</p>
<div class="grid2"><div class="card"><h3>启动</h3><pre>cd /d &lt;EchoFace 目录&gt;
start_echoface.bat
<span class="c"># 或手动启动</span>
python -u app/server.py
<span class="c"># 浏览器打开 http://127.0.0.1:7888/</span></pre></div>
<div class="card"><h3>四步工作流</h3><div class="steps" style="grid-template-columns:1fr 1fr"><div class="step"><div class="s">01</div><h4>环境自检</h4><p>检查 Python / CUDA / FFmpeg / 模型资产</p></div><div class="step"><div class="s">02</div><h4>数据预处理</h4><p>视频 → 25fps 数据集 + 特征 + 关键点 + 裁剪</p></div><div class="step"><div class="s">03</div><h4>训练监控</h4><p>选择数据集 / 运行名 / epochs，实时曲线与采样图</p></div><div class="step"><div class="s">04</div><h4>推理成片</h4><p>选择权重、源视频与驱动音频，输出到 data/result/</p></div></div></div></div>
<h3 style="margin-top:24px">数据根与资产</h3><table><tr><td>数据根</td><td><code>EchoFace/data/</code>（可用 <code>settings.json</code> 或 <code>ECHOFACE_DATA_ROOT</code> 覆盖）</td></tr><tr><td>模型资产</td><td><code>assets/</code>：<code>model_a_general.onnx</code>、<code>checkpoint_epoch_335.pth.tar</code>、<code>mean_face.txt</code>、<code>insightface/models/buffalo_l/</code></td></tr><tr><td>FFmpeg</td><td><code>tools/ffmpeg/bin/</code>（或 PATH / <code>ECHOFACE_FFMPEG</code>）</td></tr><tr><td>Python</td><td><code>ECHOFACE_PYTHON</code> / <code>settings.json["python"]</code> / <code>EchoFace/env/python.exe</code> / 当前解释器</td></tr><tr><td>日志/上传</td><td><code>runtime/logs/</code> · <code>runtime/uploads/</code> · <code>runtime/cache/</code></td></tr></table>
<h3 style="margin-top:24px">API 速查</h3><pre><span class="c"># 预处理</span>
curl -X POST http://127.0.0.1:7888/api/preprocess -H "Content-Type: application/json" \\
  -d '{{"video_path":"...","name":"avatar_01","variant":"256"}}'
<span class="c"># 训练</span>
curl -X POST http://127.0.0.1:7888/api/train -H "Content-Type: application/json" \\
  -d '{{"variant":"256","dataset":"avatar_01","run_name":"run_01","epochs":150,"batchsize":8,"lr":0.0005}}'
<span class="c"># 推理</span>
curl -X POST http://127.0.0.1:7888/api/infer -H "Content-Type: application/json" \\
  -d '{{"variant":"256","dataset":"avatar_01","checkpoint":"...last.pth","source_video":"...","audio_input":"..."}}'</pre>
<div class="note">同一时间只允许一个训练 / 预处理 / 推理任务；停止会杀进程树。训练中断后可从 <code>last.pth</code> 续训。更多 API（<code>/api/env</code>、<code>/api/overview</code>、<code>/api/job</code>、<code>/api/run_metrics</code>、<code>/api/upload</code>、<code>/api/stop</code>）见项目 README。</div>
<h3 style="margin-top:24px">常见问题</h3><table><tr><td>预处理慢</td><td>关键点检测耗时最多（{frames:,} 帧约 4 分钟）；可先用 <code>frame_scale=0.5</code> 试跑。</td></tr><tr><td>显存不足</td><td>256 可将 batch 降到 4；仍不足改用 168（batch 8 约 2.7 GB）。</td></tr><tr><td>嘴部有手</td><td>源视频手部遮挡会影响裁剪与贴回；请换无遮挡片段。</td></tr><tr><td>成片无声 / 音轨异常</td><td>确认推理时提供驱动音频；输出已统一转 48kHz 立体声 AAC。</td></tr><tr><td>端口占用</td><td>服务会顺延端口并写入 <code>runtime/server_url.txt</code>；也可设 <code>ECHOFACE_PORT</code>。</td></tr></table>
</section>

<section id="files"><h2><span class="n">06</span>目录与开源说明</h2><p class="sub">代码自包含在 EchoFace 目录下，第三方大文件与本地运行产物不随 git 提交。</p>
<div class="grid2"><div class="card"><h3>目录结构</h3><pre>EchoFace/
├─ app/                 服务端 + 前端 + 推理 / 预处理包装
├─ pipeline/echoface/   数据集 / 模型 / 训练 / 预处理核心代码
├─ assets/              模型权重（不随 git 提交）
├─ tools/               ffmpeg/bin（不随 git 提交）+ build_manual.py
├─ docs/demo/           手册对比图与 15s 预览片段
├─ data/                dataset / checkpoint / result（不随 git 提交）
├─ runtime/             uploads / cache / logs（不随 git 提交）
├─ manual.html          本离线手册
├─ README.md
├─ requirements.txt
├─ settings.example.json
└─ start_echoface.bat</pre></div>
<div class="card"><h3>资产与数据</h3><p><b>模型资产</b>：<code>assets/</code> 与 <code>tools/ffmpeg/bin/</code> 因体积原因默认被 <code>.gitignore</code> 忽略，所需文件与放置路径见 README 与各目录下的 <code>README.md</code>。</p><p><b>本地数据</b>：<code>data/dataset/</code>、<code>data/checkpoint/</code>、<code>data/result/</code>、<code>runtime/uploads/</code> 同样不随仓库提交；克隆后按使用手册从预处理开始生成即可。</p><p><b>当前产物</b>：<code>data/checkpoint/demo_zhuoxin_168_v2/</code>、<code>demo_zhuoxin_256_v2/</code> 与 <code>data/result/echoface_168_demo_zhuoxin_v2.mp4</code>、<code>echoface_256_demo_zhuoxin_v2.mp4</code>。</p></div></div>
</section>

<div class="footer"><span>EchoFace · 2026-12-22 · 本地离线 HTML 手册</span><span>生成时间：{esc(gen_time)}</span></div>
</main><script>document.querySelectorAll('a[href^="#"]').forEach(a=>a.addEventListener('click',e=>{{const el=document.querySelector(a.getAttribute('href'));if(el){{e.preventDefault();el.scrollIntoView({{behavior:'smooth'}})}}}}));</script></body></html>"""
    out_path.write_text(page, encoding="utf-8")
    print(f"[manual] {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build EchoFace manual.html")
    ap.add_argument("--dataset", default="data/dataset/demo_zhuoxin_scene001")
    ap.add_argument("--run168", default="data/checkpoint/demo_zhuoxin_168_v2")
    ap.add_argument("--run256", default="data/checkpoint/demo_zhuoxin_256_v2")
    ap.add_argument("--result168", default="data/result/echoface_168_demo_zhuoxin_v2.mp4")
    ap.add_argument("--result256", default="data/result/echoface_256_demo_zhuoxin_v2.mp4")
    ap.add_argument("--audio", default="runtime/uploads/1.wav")
    ap.add_argument("--out", default="manual.html")
    a = ap.parse_args()

    def resolve(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (ROOT / q)

    build_manual(resolve(a.dataset), resolve(a.run168), resolve(a.run256),
                 resolve(a.result168), resolve(a.result256), resolve(a.audio),
                 resolve(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
