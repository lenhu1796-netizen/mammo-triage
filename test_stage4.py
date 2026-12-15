"""Bước 4: chạy bộ ảnh thử lỗi (make_test_images.py) qua read_meta + analyze_one với YOLO giả. Chạy: python make_test_images.py && python test_stage4.py"""
import sys, types, time, json, io
try:
    import resource
except ImportError:
    resource = None
from pathlib import Path
import numpy as np
exec(open("test_pipeline.py").read().split("from inference import")[0])   # nạp YOLO giả
import batch, inference
from inference import MammoDetector, load_image_gray, run_pipeline
det = MammoDetector("default"); det.warmup()
rows = []
for f in sorted(Path("test_images").iterdir()):
    data = f.read_bytes()
    t = time.time(); meta = batch.read_meta(data); t_meta = time.time() - t
    t = time.time(); r = batch.analyze_one(f.name, data, det, "default", 0.25, (0, 1), 0.5); t_an = time.time() - t
    rows.append((f.name, meta["w"], meta["h"], meta["small"], meta["error"], r["ok"], r["error"],
                 r["report"]["priority"] if r["ok"] else "-", round(t_an, 2)))
    print(f"{f.name:34s} meta_err={meta['error']!s:55.55s} small={meta['small']!s:5s} ok={r['ok']!s:5s} pri={rows[-1][7]:10s} {t_an:.2f}s")
if resource is not None:
    print("peak RSS MB:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
# trùng ảnh: file_id
d = Path("test_images/01_binh_thuong_gia_lap.png").read_bytes()
assert batch.file_id("a.png", d) == batch.file_id("a.png", d) and batch.file_id("a.png", d) != batch.file_id("a.png", d + b"x")
# lặp 2 lần cho kết quả giống nhau
a = run_pipeline(load_image_gray("test_images/08_rgb.jpg"), det.raw_predict, det.cfg)
b = run_pipeline(load_image_gray("test_images/08_rgb.jpg"), det.raw_predict, det.cfg)
assert [(d.cls_id, d.score, d.box) for d in a.detections] == [(d.cls_id, d.score, d.box) for d in b.detections]
# tăng ngưỡng 0.25 -> 0.40 không tăng số khung
arr = load_image_gray("test_images/01_binh_thuong_gia_lap.png")
n25 = len(run_pipeline(arr, det.raw_predict, det.cfg, 0.25).detections); n40 = len(run_pipeline(arr, det.raw_predict, det.cfg, 0.40).detections)
print("ngưỡng 0.25 ->", n25, "khung; 0.40 ->", n40); assert n40 <= n25
# khung về đúng toạ độ ảnh gốc
r = run_pipeline(arr, det.raw_predict, det.cfg, 0.25); x0, y0, *_ = r.crop_box
assert r.detections[0].box[:2] == [50 + x0, 60 + y0]; print("crop_box:", r.crop_box, "-> box gốc đúng offset")
# bỏ hết lớp
print("bỏ hết lớp ->", run_pipeline(arr, det.raw_predict, det.cfg, 0.25, classes=()).priority)
