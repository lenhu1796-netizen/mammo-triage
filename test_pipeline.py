"""Kiểm thử không cần torch: dùng 'ultralytics' giả để kiểm tra cả MammoDetector."""
import sys, types, json, numpy as np, cv2
from pathlib import Path

# ---- ultralytics giả ----
class _T:                                   # giả lập tensor: .cpu().numpy()
    def __init__(s, a): s.a = np.array(a)
    def cpu(s): return s
    def numpy(s): return s.a
class _Boxes:
    def __init__(s, rows):
        s.xyxy = _T([r[2] for r in rows]); s.cls = _T([r[0] for r in rows]); s.conf = _T([r[1] for r in rows]); s._n = len(rows)
    def __len__(s): return s._n
class _Res:
    def __init__(s, rows): s.boxes = _Boxes(rows) if rows else None
CALLS = []
class FakeYOLO:
    def __init__(s, path): s.path = Path(path).name
    def predict(s, source, imgsz, conf, **kw):
        CALLS.append((s.path, imgsz)); assert source.ndim == 3 and source.shape[2] == 3
        rows = [(0, 0.8, [50, 60, 150, 160]), (1, 0.3, [200, 300, 230, 330]), (1, 0.05, [10, 10, 20, 20])]
        return [_Res([r for r in rows if r[1] >= conf])]
sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=FakeYOLO)

from inference import (MammoDetector, run_pipeline, draw_result, draw_detections_on_gray,
                       crop_rois, breast_bbox, load_profiles, result_to_dict,
                       guess_view, apply_clahe, enhance_gray)

img = np.zeros((1600, 1200), np.uint8)
cv2.ellipse(img, (400, 800), (350, 600), 0, 0, 360, 140, -1); img = cv2.GaussianBlur(img, (0, 0), 5)
assert breast_bbox(img)[2] < 1200

for name in load_profiles():
    CALLS.clear(); MammoDetector._YOLO_CACHE.clear()
    det = MammoDetector(name); det.warmup(); CALLS.clear()
    r = run_pipeline(img, det.raw_predict, det.cfg, 0.25)
    n_calls = len(CALLS)
    print(f"{name:11s} calls={n_calls} priority={r.priority} dets={[(d.cls_name[:4], d.score) for d in r.detections]}")
    assert r.priority == "CAO" and len(r.detections) == 2          # box 0.05 bị loại
    assert n_calls == (1 if name != "default" else 2)               # 1 mô hình => 1 lần suy luận
    d = r.detections[0]; assert d.box[0] == 50 + r.crop_box[0]      # box về toạ độ ảnh gốc
    # lọc lớp
    r0 = run_pipeline(img, det.raw_predict, det.cfg, 0.25, classes=(1,))
    assert [x.cls_id for x in r0.detections] == [1] and r0.priority == "TRUNG BÌNH"
    json.dumps(result_to_dict(r, "a.png", name, 0.25, (1200, 1600)), ensure_ascii=False)
    assert draw_result(img, r, True).shape == (1600, 1200, 3) and len(crop_rois(img, r)) == 2

# ngưỡng ưu tiên CAO điều chỉnh được (điểm cao nhất của giả lập = 0.8)
assert run_pipeline(img, det.raw_predict, det.cfg, 0.25, priority_high=0.9).priority == "TRUNG BÌNH"
assert run_pipeline(img, det.raw_predict, det.cfg, 0.25, priority_high=0.7).priority == "CAO"
assert run_pipeline(img, det.raw_predict, det.cfg, 0.5, priority_high=0.1).priority == "CAO"      # ph < conf -> dùng conf
assert run_pipeline(img, det.raw_predict, det.cfg, 0.9).priority == "THƯỜNG"
rep_ = result_to_dict(r, "a.png", "default", 0.25, (1200, 1600), 0.5, {"code": "03", "name": "LM", "age": 40})
assert rep_["patient"]["code"] == "03" and rep_["priority_high"] == 0.5
# thiếu weights -> báo lỗi rõ ràng
import shutil, tempfile
tmp = Path(tempfile.mkdtemp()); shutil.copytree("models", tmp / "m", ignore=shutil.ignore_patterns("*.pt"))
try: MammoDetector("default", base_dir=tmp / "m"); raise SystemExit("phải lỗi")
except FileNotFoundError as e: print("thiếu weights ->", str(e)[:60])
for z in (np.zeros((500, 500), np.uint8), np.full((500, 500), 255, np.uint8)):
    run_pipeline(z, det.raw_predict, det.cfg)

# ---- sửa lỗi calc_min_conf=0.1 khi conf=0.05 + CLAHE + ẩn/hiện box + guess_view ----
r_low = run_pipeline(img, det.raw_predict, det.cfg, 0.05)
assert any(d.cls_id == 1 and abs(d.score - 0.05) < 1e-6 for d in r_low.detections), "conf=0.05 phải giữ được Calc >= 0.05"
assert guess_view("BN03_L_CC.png") == "L-CC" and guess_view("01-rmlo.jpg") == "R-MLO" and guess_view("normal.png") == ""
clahe_img = apply_clahe(img, clip_limit=2.5)
assert clahe_img.shape == img.shape and clahe_img.dtype == np.uint8 and clahe_img[0, 0] == 0
enh = enhance_gray(img, use_clahe=True, invert=True)
assert enh.shape == img.shape and enh[0, 0] == 255
no_box = draw_result(img, r, show_crop=False, show_boxes=False)
with_box = draw_result(img, r, show_crop=False, show_boxes=True)
assert np.array_equal(no_box, cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)) and not np.array_equal(with_box, no_box)
dict_vis = draw_detections_on_gray(img, result_to_dict(r, "a.png", "yolo11s_hn", 0.25, (1200, 1600))["detections"], orig_size=(1200, 1600), show_boxes=False)
assert np.array_equal(dict_vis, no_box)
print("ALL TESTS PASSED")
