"""Lưu danh sách ca phân tích bằng SQLite (file data/mammo.db, tạo tự động)."""
from __future__ import annotations
import io
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

VN_TZ = timezone(timedelta(hours=7))                     # giờ Việt Nam (máy chủ cloud chạy UTC)


def now_vn() -> datetime:
    return datetime.now(VN_TZ)

DB_PATH = Path(__file__).parent / "data" / "mammo.db"
PRIORITY_ORDER = {"CAO": 0, "TRUNG BÌNH": 1, "THƯỜNG": 2}

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    case_code TEXT, patient_name TEXT, age INTEGER, note TEXT,
    image_name TEXT, width INTEGER, height INTEGER,
    profile TEXT, conf REAL,
    priority TEXT NOT NULL, top_score REAL, n_det INTEGER,
    detections_json TEXT, overlay_jpg BLOB, analyzed_at TEXT
)"""


def _conn(path: Path | None = None):
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    c.execute(SCHEMA)
    cols = {r[1] for r in c.execute("PRAGMA table_info(cases)")}
    for col, typ in (("age", "INTEGER"), ("analyzed_at", "TEXT")):                # nâng cấp DB cũ
        if col not in cols:
            c.execute(f"ALTER TABLE cases ADD COLUMN {col} {typ}")
            c.commit()
    return c


def _jpg(overlay_rgb: np.ndarray, max_side: int = 1200, quality: int = 85) -> bytes:
    h, w = overlay_rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        overlay_rgb = cv2.resize(overlay_rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def add_case(report: dict, overlay_rgb: "np.ndarray | bytes", case_code: str = "", patient_name: str = "",
             note: str = "", path: Path | None = None, age: int | None = None) -> int:
    """report: kết quả từ inference.result_to_dict(). overlay_rgb: mảng RGB hoặc bytes JPEG đã mã hoá sẵn."""
    with closing(_conn(path)) as c:
        cur = c.execute(
            "INSERT INTO cases (created_at, case_code, patient_name, age, note, image_name, width, height, profile, conf,"
            " priority, top_score, n_det, detections_json, overlay_jpg, analyzed_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (now_vn().strftime("%Y-%m-%d %H:%M:%S"), case_code.strip(), patient_name.strip(), age, note.strip(),
             report["image"], report["size_wh"][0], report["size_wh"][1], report["profile"], report["conf"],
             report["priority"], report["top_score"], len(report["detections"]),
             json.dumps(report["detections"], ensure_ascii=False),
             bytes(overlay_rgb) if isinstance(overlay_rgb, (bytes, bytearray)) else _jpg(overlay_rgb),
             report.get("analyzed_at") or now_vn().strftime("%Y-%m-%d %H:%M:%S")))
        c.commit()
        return cur.lastrowid


ORDERS = {"time_desc": "Thời gian khám (mới nhất trước)", "time_asc": "Thời gian khám (cũ nhất trước)",
          "priority": "Mức ưu tiên (cao trước)"}


def list_cases(priorities=None, search: str = "", path: Path | None = None, order: str = "time_desc") -> list[dict]:
    """exam_time = thời điểm phân tích ảnh (ca cũ chưa có thì lấy thời điểm lưu)."""
    q, args = "SELECT id, COALESCE(NULLIF(analyzed_at, ''), created_at) AS exam_time, created_at, case_code, patient_name, age, image_name, profile, priority, top_score, n_det, note FROM cases", []
    where = []
    if priorities:
        where.append("priority IN (%s)" % ",".join("?" * len(priorities))); args += list(priorities)
    if search.strip():
        where.append("(case_code LIKE ? OR patient_name LIKE ? OR image_name LIKE ? OR note LIKE ?)")
        args += [f"%{search.strip()}%"] * 4
    if where:
        q += " WHERE " + " AND ".join(where)
    with closing(_conn(path)) as c:
        rows = [dict(r) for r in c.execute(q, args)]
    if order == "priority":
        rows.sort(key=lambda r: (PRIORITY_ORDER.get(r["priority"], 9), -r["id"]))      # ca ưu tiên cao lên đầu
    else:
        rows.sort(key=lambda r: (r["exam_time"], r["id"]), reverse=(order != "time_asc"))
    return rows


def get_case(case_id: int, path: Path | None = None) -> dict | None:
    with closing(_conn(path)) as c:
        r = c.execute("SELECT * FROM cases WHERE id=?", (case_id,)).fetchone()
    if r is None:
        return None
    d = dict(r)
    d["detections"] = json.loads(d.pop("detections_json") or "[]")
    return d


def update_case(case_id: int, case_code: str, patient_name: str, note: str, path: Path | None = None,
                age: int | None = None):
    with closing(_conn(path)) as c:
        c.execute("UPDATE cases SET case_code=?, patient_name=?, age=?, note=? WHERE id=?",
                  (case_code.strip(), patient_name.strip(), age, note.strip(), case_id))
        c.commit()


def delete_case(case_id: int, path: Path | None = None):
    with closing(_conn(path)) as c:
        c.execute("DELETE FROM cases WHERE id=?", (case_id,))
        c.commit()


def delete_all(path: Path | None = None):
    with closing(_conn(path)) as c:
        c.execute("DELETE FROM cases")
        c.commit()
