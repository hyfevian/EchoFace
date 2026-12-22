"""预计算 328 人脸裁剪图（训练用），把 4K 抽帧 + 每item三次裁切的开销提前一次性做掉。

输出 <dataset_dir>/face_crop/{i}.jpg（328x328, quality 95）。
datasetsss_328_roi.py 会自动优先读取该目录。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "datasets"))

from datasetsss_328_roi import (  # noqa: E402
    compute_face_bbox_geo,
    crop_face_image,
    load_geo,
    read_landmarks,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = os.path.abspath(args.dataset_dir)
    img_dir = os.path.join(root, "full_body_img")
    lms_dir = os.path.join(root, "landmarks")
    geo = load_geo(root)
    out_dir = os.path.join(root, geo.crop_subdir)
    os.makedirs(out_dir, exist_ok=True)

    n = len([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
    todo = [
        i for i in range(n)
        if (args.overwrite or not os.path.exists(os.path.join(out_dir, f"{i}.jpg")))
        and os.path.isfile(os.path.join(img_dir, f"{i}.jpg"))
        and os.path.isfile(os.path.join(lms_dir, f"{i}.lms"))
    ]
    print(f"[face_crop] geo={geo.crop_w}x{geo.crop_h} dir={out_dir} "
          f"{n - len(todo)}/{n} exist/skip, processing {len(todo)}")

    def work(i: int):
        img = cv2.imread(os.path.join(img_dir, f"{i}.jpg"))
        if img is None:
            return i
        lms = read_landmarks(os.path.join(lms_dir, f"{i}.lms"))
        crop = crop_face_image(img, compute_face_bbox_geo(lms, geo), geo)
        cv2.imwrite(os.path.join(out_dir, f"{i}.jpg"), crop,
                    [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        return i

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for k, _ in enumerate(ex.map(work, todo), 1):
            if k % 200 == 0:
                print(f"  {k}/{len(todo)} ({time.time() - t0:.0f}s)")
    print(f"[face_crop] done in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
