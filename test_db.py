import tempfile, numpy as np
from pathlib import Path
import db
p = Path(tempfile.mkdtemp()) / "t.db"
img = (np.random.rand(2000, 1500, 3) * 255).astype(np.uint8)
def rep(pri, sc, n): return {"image": f"{pri}.png", "size_wh": [1500, 2000], "profile": "default", "conf": 0.25,
                             "priority": pri, "top_score": sc, "detections": [{"class": "Mass", "score": sc, "box_xyxy": [1, 2, 3, 4], "roi_xyxy": [0, 0, 5, 5]}] * n}
a = db.add_case(rep("THƯỜNG", 0.0, 0), img, "CA-1", "A", "n1", p)
b = db.add_case(rep("CAO", 0.9, 2), img, "CA-2", "B", "khối u", p, age=52)
c = db.add_case(rep("TRUNG BÌNH", 0.4, 1), img, "CA-3", "C", "", p)
rows = db.list_cases(path=p, order="priority"); print([(r["case_code"], r["priority"]) for r in rows])
assert [r["priority"] for r in rows] == ["CAO", "TRUNG BÌNH", "THƯỜNG"]
assert len(db.list_cases(["CAO"], path=p)) == 1 and len(db.list_cases(search="khối", path=p)) == 1
g = db.get_case(b, p); assert g["age"] == 52 and db.get_case(a, p)["age"] is None; assert g["n_det"] == 2 and len(g["detections"]) == 2 and g["overlay_jpg"][:2] == b"\xff\xd8"
print("jpeg size KB:", len(g["overlay_jpg"]) // 1024)
db.update_case(b, "CA-2X", "B2", "mới", p, age=53); assert db.get_case(b, p)["age"] == 53; assert db.get_case(b, p)["case_code"] == "CA-2X"
db.delete_case(a, p); assert len(db.list_cases(path=p)) == 2
db.delete_all(p); assert db.list_cases(path=p) == [] and db.get_case(999, p) is None
# nâng cấp DB cũ (chưa có cột age)
import sqlite3
old = Path(tempfile.mkdtemp()) / "old.db"
cn = sqlite3.connect(old); cn.execute("CREATE TABLE cases (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, case_code TEXT, patient_name TEXT, note TEXT, image_name TEXT, width INTEGER, height INTEGER, profile TEXT, conf REAL, priority TEXT NOT NULL, top_score REAL, n_det INTEGER, detections_json TEXT, overlay_jpg BLOB)"); cn.commit(); cn.close()
x = db.add_case(rep("CAO", 0.9, 1), img, "OLD", "", "", old, age=40); assert db.get_case(x, old)["age"] == 40
# sắp theo thời gian khám (thời điểm phân tích), khác thời điểm lưu
q = Path(tempfile.mkdtemp()) / "time.db"
def rt(at): r = rep("THƯỜNG", 0.0, 0); r["analyzed_at"] = at; return r
i1 = db.add_case(rt("2026-12-07 09:00:05"), img, "T1", "", "", q)
i2 = db.add_case(rt("2026-12-07 09:00:01"), img, "T2", "", "", q)      # khám sớm hơn nhưng lưu sau
i3 = db.add_case(rep("CAO", 0.9, 1), img, "T3", "", "", q)             # không có analyzed_at -> lấy lúc lưu (mới nhất)
assert [r["case_code"] for r in db.list_cases(path=q, order="time_asc")][:2] == ["T2", "T1"]
assert [r["case_code"] for r in db.list_cases(path=q)] == ["T3", "T1", "T2"]            # mặc định: mới nhất trước
assert [r["case_code"] for r in db.list_cases(path=q, order="priority")][0] == "T3"
assert db.list_cases(path=q)[1]["exam_time"] == "2026-12-07 09:00:05"
# DB cũ chưa có cột analyzed_at: ca cũ dùng thời điểm lưu
cn = sqlite3.connect(old); cn.execute("UPDATE cases SET created_at='2020-01-01 00:00:00', analyzed_at=NULL"); cn.commit(); cn.close()
assert db.list_cases(path=old)[0]["exam_time"] == "2020-01-01 00:00:00"

# ---- Ca khám (Study) 4 phim + Hàng đợi ưu tiên + Trạng thái đọc ----
sp = Path(tempfile.mkdtemp()) / "studies.db"
s1_items = [
    {"report": rep("THƯỜNG", 0.0, 0), "overlay_jpg": img, "orig_jpg": img, "view_pos": "L-CC", "image_hash": "h1"},
    {"report": rep("TRUNG BÌNH", 0.42, 1), "overlay_jpg": img, "orig_jpg": img, "view_pos": "L-MLO", "image_hash": "h2"},
]
sid1, add1, skip1 = db.save_study("BN-01", "A", 45, "theo dõi", s1_items, created_by="ktv1", path=sp)
assert (add1, skip1) == (2, 0)
# chống lưu trùng image_hash khi bổ sung vào cùng ca
sid1b, add1b, skip1b = db.save_study("BN-01", "A", 45, "", [s1_items[0], {"report": rep("CAO", 0.88, 1), "overlay_jpg": img, "orig_jpg": img, "view_pos": "R-CC", "image_hash": "h3"}], study_id=sid1, path=sp)
assert sid1b == sid1 and (add1b, skip1b) == (1, 1)
assert "h3" in db.study_existing_hashes("BN-01", path=sp)

# Study 2: CAO điểm 0.70, Chờ đọc; Study 1: CAO điểm 0.88, Đã đọc -> hàng đợi mặc định đưa Study 2 (Chờ đọc) lên trước Study 1 (Đã đọc)
sid2, _, _ = db.save_study("BN-02", "B", 50, "", [{"report": rep("CAO", 0.70, 1), "overlay_jpg": img, "orig_jpg": img, "view_pos": "R-MLO", "image_hash": "h4"}], path=sp)
sid3, _, _ = db.save_study("BN-03", "C", 38, "", [{"report": rep("THƯỜNG", 0.0, 0), "overlay_jpg": img, "orig_jpg": img, "view_pos": "L-CC", "image_hash": "h5"}], path=sp)
assert [r["study_code"] for r in db.list_studies(path=sp)] == ["BN-01", "BN-02", "BN-03"]
db.set_study_status(sid1, "Đã đọc", reviewed_by="bacsi1", path=sp)
assert [r["study_code"] for r in db.list_studies(path=sp)] == ["BN-02", "BN-03", "BN-01"]
assert [r["study_code"] for r in db.list_studies(order="priority", path=sp)] == ["BN-01", "BN-02", "BN-03"]
st1 = db.get_study(sid1, path=sp)
assert st1["triage_status"] == "Đã đọc" and st1["reviewed_by"] == "bacsi1" and st1["n_images"] == 3
assert [im["view_pos"] for im in st1["images"]] == ["L-CC", "L-MLO", "R-CC"]
print("DB TESTS PASSED")
