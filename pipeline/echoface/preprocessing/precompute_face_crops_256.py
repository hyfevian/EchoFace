"""预计算 256 人脸裁剪图（264×264），输出 <dataset>/face_crop_264/。"""
from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "datasets"))
from datasetsss_256_roi import GEO, compute_face_bbox_geo, crop_face_image, read_landmarks  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    root = os.path.abspath(a.dataset_dir); img_dir = os.path.join(root, "full_body_img")
    lms_dir = os.path.join(root, "landmarks"); out_dir = os.path.join(root, "face_crop_264")
    os.makedirs(out_dir, exist_ok=True)
    n = len([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
    todo = [i for i in range(n) if (a.overwrite or not os.path.exists(os.path.join(out_dir, f"{i}.jpg")))
            and os.path.isfile(os.path.join(img_dir, f"{i}.jpg"))
            and os.path.isfile(os.path.join(lms_dir, f"{i}.lms"))]
    print(f"[face_crop] 256 geo={GEO.crop_w}x{GEO.crop_h} dir={out_dir} {n-len(todo)}/{n} skip, processing {len(todo)}")
    def work(i):
        img = cv2.imread(os.path.join(img_dir, f"{i}.jpg"))
        if img is None: return i
        lms = read_landmarks(os.path.join(lms_dir, f"{i}.lms"))
        crop = crop_face_image(img, compute_face_bbox_geo(lms, GEO), GEO)
        cv2.imwrite(os.path.join(out_dir, f"{i}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        return i
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, _ in enumerate(ex.map(work, todo), 1):
            if k % 200 == 0: print(f"  {k}/{len(todo)} ({time.time()-t0:.0f}s)")
    print(f"[face_crop] done in {time.time()-t0:.1f}s -> {out_dir}")

if __name__ == "__main__":
    main()
