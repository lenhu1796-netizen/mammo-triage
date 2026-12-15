"""Kiểm thử phân tích hàng loạt + tổng hợp + xuất báo cáo (không cần torch/Streamlit/trọng số thật)."""
import csv, io, json, shutil, sys, tempfile, types, zipfile
from pathlib import Path
import cv2, numpy as np

# ---- ultralytics giả: điểm số phụ thuộc độ sáng ảnh để mỗi ảnh ra kết quả khác nhau ----
class _T:
    def __init__(s, a): s.a = np.array(a)
    def cpu(s): return s
    def numpy(s): return s.a
class _Boxes:
    def __init__(s, rows):
        s.xyxy = _T([r[2] for r in rows]); s.cls = _T([r[0] for r in rows]); s.conf = _T([r[1] for r in rows]); s._n = len(rows)
    def __len__(s): return s._n
class _Res:
    def __init__(s, rows): s.boxes = _Boxes(rows) if rows else None
class FakeYOLO:
    def __init__(s, path): pass
    def predict(s, source, imgsz, conf, **kw):
        m = float(source.mean())
        if m < 5: rows = []                                            # ảnh warmup (đen)
        elif m < 40: rows = [(0, 0.80, [50, 60, 150, 160]), (1, 0.30, [200, 300, 230, 330])]   # ưu tiên CAO
        elif m < 90: rows = [(1, 0.35, [100, 100, 140, 140])]                                  # TRUNG BÌNH
        else: rows = []                                                                         # THƯỜNG
        return [_Res([r for r in rows if r[1] >= conf])]
sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=FakeYOLO)

import batch, db
from inference import MammoDetector

# thư mục mô hình tạm có weights rỗng
tmp = Path(tempfile.mkdtemp()); shutil.copytree("models", tmp / "m", ignore=shutil.ignore_patterns("*.pt"))
(tmp / "m" / "weights").mkdir(exist_ok=True)
for w in ("baseline_yolov5nu", "improved_yolo11s", "improved_yolo11s_hn"): (tmp / "m" / "weights" / f"{w}.pt").write_bytes(b"x")
det = MammoDetector("yolo11s", base_dir=tmp / "m"); det.warmup()

def make_img(level, fmt=".png", size=(1600, 1200)):
    img = np.zeros(size, np.uint8)
    cv2.ellipse(img, (400, 800), (350, 600), 0, 0, 360, level, -1)
    img = cv2.GaussianBlur(img, (0, 0), 5)
    img[img > 0] = np.clip(img[img > 0], 12, 255)       # nền vú đủ sáng để qua ngưỡng Otsu
    ok, buf = cv2.imencode(fmt, img); assert ok
    return buf.tobytes()

# độ sáng trung bình của vùng cắt phụ thuộc `level` (vú chiếm gần hết vùng cắt)
files_raw = [("a_cao.png", make_img(40)), ("b_tb.jpg", make_img(75, ".jpg")), ("c_thuong.png", make_img(200)),
             ("hong.png", b"day-khong-phai-anh"), ("<script>x</script>&.png", make_img(40))]

# ---- file_id / meta ----
assert batch.file_id("a.png", b"1") != batch.file_id("a.png", b"2") and batch.file_id("a.png", b"1") == batch.file_id("a.png", b"1")
files, metas = [], {}
for name, data in files_raw:
    fid = batch.file_id(name, data); metas[fid] = batch.read_meta(data); files.append((fid, name, data))
assert metas[files[0][0]]["w"] == 1200 and metas[files[0][0]]["h"] == 1600 and metas[files[0][0]]["thumb"].startswith("data:image/jpeg;base64,")
assert metas[files[3][0]]["error"] and metas[files[3][0]]["thumb"] is None
assert batch.human_size(500) == "500 B" and batch.human_size(2048) == "2.0 KB" and batch.human_size(5 * 1024 ** 2) == "5.0 MB"

# ---- phân tích lần lượt (ảnh hỏng không làm dừng cả lô) ----
settings = batch.settings_key("yolo11s", 0.25, 0.5, (0, 1))
store, order = {}, []
assert all(batch.status_of(store.get(f[0]), settings) == "pending" for f in files)
for fid, name, data in files:
    store[fid] = batch.analyze_one(name, data, det, "yolo11s", 0.25, (0, 1), 0.5); order.append(name)
assert order == [f[1] for f in files]                                 # đúng thứ tự tải lên
st_ = [batch.status_of(store[f[0]], settings) for f in files]
print("status:", st_, "priority:", [store[f[0]]["report"]["priority"] if store[f[0]]["ok"] else "-" for f in files])
assert st_ == ["done", "done", "done", "error", "done"]
assert store[files[0][0]]["report"]["priority"] == "CAO" and store[files[1][0]]["report"]["priority"] == "TRUNG BÌNH" \
       and store[files[2][0]]["report"]["priority"] == "THƯỜNG"
assert "Error" in store[files[3][0]]["error"] or "Exception" in store[files[3][0]]["error"] or store[files[3][0]]["error"]
assert store[files[0][0]]["overlay_jpg"][:2] == b"\xff\xd8"
# đổi cài đặt -> outdated; đổi lớp -> outdated
assert batch.status_of(store[files[0][0]], batch.settings_key("yolo11s", 0.4, 0.5, (0, 1))) == "outdated"
assert batch.status_of(store[files[0][0]], batch.settings_key("yolo11s", 0.25, 0.5, (1,))) == "outdated"

# ---- thứ tự theo thời gian khám ----
assert all(store[f[0]]["analyzed_at"] and store[f[0]]["report"] is None or store[f[0]]["report"]["analyzed_at"] == store[f[0]]["analyzed_at"] for f in files)
assert [r[0] for r in batch.order_files(files, store, "asc")] == [1, 2, 3, 4, 5]          # phân tích lần lượt => cũ → mới
assert [r[0] for r in batch.order_files(files, store, "desc")] == [5, 4, 3, 2, 1]
assert [r[0] for r in batch.order_files(files, store, "upload")] == [1, 2, 3, 4, 5]
part_store = {files[2][0]: store[files[2][0]], files[0][0]: store[files[0][0]]}            # chỉ phân tích ảnh 3 rồi 1
part_store[files[2][0]] = dict(part_store[files[2][0]], analyzed_ts=1.0); part_store[files[0][0]] = dict(part_store[files[0][0]], analyzed_ts=2.0)
assert [r[0] for r in batch.order_files(files, part_store, "asc")] == [3, 1, 2, 4, 5]      # chưa phân tích xếp cuối, giữ thứ tự tải lên
assert [r[0] for r in batch.order_files(files, part_store, "desc")] == [1, 3, 2, 4, 5]

# ---- tổng hợp ----
entries = batch.make_entries(files, metas, store, settings)
assert [e["index"] for e in entries] == [1, 2, 3, 4, 5]
s = batch.summarize(entries)
print(s)
assert (s["n_images"], s["n_ok"], s["n_error"]) == (5, 4, 1) and s["overall"] == "CAO"
assert (s["n_cao"], s["n_tb"], s["n_thuong"]) == (2, 1, 1) and s["n_mass"] == 2 and s["n_calc"] == 3 and s["n_lesions"] == 5
assert s["top_score"] == 0.8 and len(s["high_images"]) == 2
rows = batch.summary_rows(entries)
assert [r["Ưu tiên"] for r in rows] == ["CAO", "CAO", "TRUNG BÌNH", "THƯỜNG", "—"]      # ưu tiên cao lên đầu, lỗi cuối
assert rows[-1]["Trạng thái"].startswith("Lỗi")
assert len(batch.detection_rows(entries)) == 5 and all(r["Thời gian khám"] for r in rows)
# chỉ lấy ảnh đã có kết quả: bỏ 1 ảnh khỏi store
part = batch.make_entries(files, metas, {k: v for k, v in store.items() if k != files[0][0]}, settings)
assert len(part) == 4 and batch.summarize(part)["n_cao"] == 1
assert batch.summarize([])["overall"] is None and batch.summarize([e for e in entries if not e["ok"]])["overall"] is None

# ---- xuất báo cáo ----
patient = {"code": "03", "name": "Nguyễn <b>A</b>", "age": 47}
info = batch.make_info("yolo11s", "YOLO11s", 0.25, 0.5, ["Mass", "Suspicious Calcification"])
h = batch.build_html(entries, patient, info)
assert h.startswith("<!doctype html>") and "Mức ưu tiên chung của ca" in h and "data:image/jpeg;base64," in h
assert "<script>x</script>" not in h and "&lt;script&gt;" in h and "Nguyễn <b>A</b>" not in h        # chống chèn HTML
assert h.count("<section class=\"img\">") == 5 and "hong.png" in h and "Chỉ dùng cho nghiên cứu" in h
j = json.loads(batch.build_json(entries, patient, info))
assert j["summary"]["overall"] == "CAO" and len(j["images"]) == 5 and j["images"][3]["status"] == "error" and j["patient"]["code"] == "03"
for blob, n in ((batch.build_summary_csv(entries), 5), (batch.build_detections_csv(entries), 5)):
    assert blob[:3] == b"\xef\xbb\xbf"                                                               # BOM cho Excel
    assert len(list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig"))))) == n
zb = batch.build_zip(entries, patient, info)
z = zipfile.ZipFile(io.BytesIO(zb)); names = z.namelist(); print(names)
assert {"bao_cao_tong_hop.html", "bao_cao_tong_hop.json", "tong_hop_anh.csv", "chi_tiet_ton_thuong.csv"} <= set(names)
imgs = [n for n in names if n.startswith("anh_ket_qua/")]
assert len(imgs) == 4 and all(".." not in n and n.count("/") == 1 for n in imgs) and z.testzip() is None
# báo cáo rỗng không được lỗi
batch.build_html([], patient, info); batch.build_zip([], patient, info); batch.build_json([], patient, info)
assert batch.safe_name("../../etc/passwd") == "etc_passwd" and batch.safe_name("***") == "anh"

# ---- lưu DB bằng bytes JPEG đã mã hoá ----
dbp = Path(tempfile.mkdtemp()) / "t.db"
cid = db.add_case(entries[0]["report"], store[entries[0]["fid"]]["overlay_jpg"], "03", "A", "n", dbp, age=47)
g = db.get_case(cid, dbp); assert g["overlay_jpg"][:2] == b"\xff\xd8" and g["priority"] == "CAO" and g["age"] == 47

# ---- CSV formula injection + orig_jpg + thế chụp ----
inj_files = [("=cmd|calc.png", make_img(40)), ("+SUM(1,1).jpg", make_img(75, ".jpg")), ("-test.png", make_img(200)), ("@at.png", make_img(200))]
inj_items, inj_metas, inj_store, inj_views = [], {}, {}, {}
for fn, dt in inj_files:
    fid_ = batch.file_id(fn, dt); inj_metas[fid_] = batch.read_meta(dt); inj_items.append((fid_, fn, dt))
    inj_store[fid_] = batch.analyze_one(fn, dt, det, "yolo11s", 0.25, (0, 1), 0.5)
    inj_views[fid_] = "L-CC"
inj_entries = batch.make_entries(inj_items, inj_metas, inj_store, settings, views=inj_views)
assert inj_store[inj_items[0][0]]["orig_jpg"][:2] == b"\xff\xd8"
for blob in (batch.build_summary_csv(inj_entries), batch.build_detections_csv(inj_entries)):
    parsed = list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig"))))
    assert all(r["Ảnh"].startswith("'") for r in parsed), parsed
    assert all(r["Thế chụp"] == "L-CC" for r in parsed)
print("BATCH TESTS PASSED")
