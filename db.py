"""Lưu danh sách Ca khám (Study) và từng phim nhũ ảnh bằng SQLite (file data/mammo.db)."""
from __future__ import annotations
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from inference import guess_view

VN_TZ = timezone(timedelta(hours=7))                     # giờ Việt Nam (máy chủ cloud chạy UTC)


def now_vn() -> datetime:
    return datetime.now(VN_TZ)


DB_PATH = Path(__file__).parent / "data" / "mammo.db"
PRIORITY_ORDER = {"CAO": 0, "TRUNG BÌNH": 1, "THƯỜNG": 2}
TRIAGE_STATUSES = ("Chờ đọc", "Đang đọc", "Đã đọc")
STATUS_ORDER = {"Chờ đọc": 0, "Đang đọc": 1, "Đã đọc": 2}
VIEW_ORDER = {"L-CC": 0, "L-MLO": 1, "R-CC": 2, "R-MLO": 3, "Khác": 4, "": 5}

STUDY_ORDERS = {
    "triage": "Hàng đợi ưu tiên (Chờ đọc & CAO trước)",
    "priority": "Mức ưu tiên (CAO → THƯỜNG)",
    "time_asc": "Thời gian chờ (cũ nhất trước)",
    "time_desc": "Thời gian khám (mới nhất trước)",
}
ORDERS = {
    "time_desc": "Thời gian khám (mới nhất trước)",
    "time_asc": "Thời gian khám (cũ nhất trước)",
    "priority": "Mức ưu tiên (cao trước)",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS studies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    exam_time TEXT NOT NULL,
    study_code TEXT NOT NULL,
    patient_name TEXT DEFAULT '',
    age INTEGER,
    note TEXT DEFAULT '',
    profile TEXT DEFAULT '',
    priority TEXT NOT NULL DEFAULT 'THƯỜNG',
    top_score REAL DEFAULT 0.0,
    n_images INTEGER DEFAULT 0,
    n_det INTEGER DEFAULT 0,
    triage_status TEXT NOT NULL DEFAULT 'Chờ đọc',
    reviewed_at TEXT DEFAULT '',
    reviewed_by TEXT DEFAULT '',
    created_by TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    study_id INTEGER,
    created_at TEXT NOT NULL,
    case_code TEXT, patient_name TEXT, age INTEGER, note TEXT,
    view_pos TEXT DEFAULT '',
    image_name TEXT, image_hash TEXT DEFAULT '',
    width INTEGER, height INTEGER,
    profile TEXT, conf REAL,
    priority TEXT NOT NULL, top_score REAL, n_det INTEGER,
    detections_json TEXT, overlay_jpg BLOB, orig_jpg BLOB,
    analyzed_at TEXT
);
"""


def _sync_study(c: sqlite3.Connection, study_id: int) -> None:
    """Tính lại mức ưu tiên, điểm cao nhất, số phim và số tổn thương của một Ca khám."""
    rows = c.execute(
        "SELECT COALESCE(NULLIF(analyzed_at, ''), created_at) AS et, priority, top_score, n_det, profile "
        "FROM cases WHERE study_id=?",
        (study_id,),
    ).fetchall()
    if not rows:
        c.execute("DELETE FROM studies WHERE id=?", (study_id,))
        return
    pri = min((r["priority"] for r in rows), key=lambda p: PRIORITY_ORDER.get(p, 9))
    top = max(float(r["top_score"] or 0.0) for r in rows)
    n_det = sum(int(r["n_det"] or 0) for r in rows)
    exam_time = min(str(r["et"]) for r in rows)
    prof = next((r["profile"] for r in reversed(rows) if r["profile"]), "")
    c.execute(
        "UPDATE studies SET exam_time=?, profile=?, priority=?, top_score=?, n_images=?, n_det=? WHERE id=?",
        (exam_time, prof, pri, round(top, 4), len(rows), n_det, study_id),
    )


def _migrate_legacy_cases(c: sqlite3.Connection) -> None:
    """Gom các dòng cũ chưa có study_id vào bảng studies theo (mã bệnh nhân, ngày khám, mô hình)."""
    orphans = c.execute(
        "SELECT id, created_at, COALESCE(NULLIF(analyzed_at, ''), created_at) AS et, "
        "case_code, patient_name, age, note, view_pos, image_name, profile "
        "FROM cases WHERE study_id IS NULL ORDER BY et ASC, id ASC"
    ).fetchall()
    if not orphans:
        return
    groups: dict[tuple[str, str, str], list] = {}
    for r in orphans:
        code = (r["case_code"] or "").strip() or f"LEGACY-{r['id']}"
        day = str(r["et"])[:10]
        prof = (r["profile"] or "").strip()
        groups.setdefault((code, day, prof), []).append(r)

    for (code, _day, prof), rows in groups.items():
        first = rows[0]
        name = next(((r["patient_name"] or "").strip() for r in rows if (r["patient_name"] or "").strip()), "")
        age = next((r["age"] for r in rows if r["age"] is not None), None)
        cur = c.execute(
            "INSERT INTO studies (created_at, exam_time, study_code, patient_name, age, note, profile, triage_status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 'Chờ đọc')",
            (first["created_at"], first["et"], code, name, age, "", prof),
        )
        sid = cur.lastrowid
        for r in rows:
            vp = (r["view_pos"] or "").strip() or guess_view(r["image_name"] or "")
            c.execute("UPDATE cases SET study_id=?, view_pos=? WHERE id=?", (sid, vp, r["id"]))
        _sync_study(c, sid)


def _conn(path: Path | None = None):
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    cols = {r[1] for r in c.execute("PRAGMA table_info(cases)")}
    for col, typ in (
        ("age", "INTEGER"),
        ("analyzed_at", "TEXT"),
        ("study_id", "INTEGER"),
        ("view_pos", "TEXT DEFAULT ''"),
        ("image_hash", "TEXT DEFAULT ''"),
        ("orig_jpg", "BLOB"),
    ):
        if col not in cols:
            c.execute(f"ALTER TABLE cases ADD COLUMN {col} {typ}")
    _migrate_legacy_cases(c)
    c.commit()
    return c


def _jpg(overlay_rgb: np.ndarray, max_side: int = 1200, quality: int = 85) -> bytes:
    h, w = overlay_rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        overlay_rgb = cv2.resize(overlay_rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def _blob(img_or_bytes) -> bytes:
    if img_or_bytes is None:
        return b""
    if isinstance(img_or_bytes, (bytes, bytearray)):
        return bytes(img_or_bytes)
    return _jpg(img_or_bytes)


# ------------------------- API theo Ca khám (Study) -------------------------
def save_study(
    study_code: str,
    patient_name: str = "",
    age: int | None = None,
    note: str = "",
    items: list[dict] | None = None,
    study_id: int | None = None,
    created_by: str = "",
    path: Path | None = None,
) -> tuple[int, int, int]:
    """Lưu hoặc bổ sung ảnh vào 1 Ca khám (Study). Trả về (study_id, số ảnh đã lưu, số ảnh trùng bỏ qua)."""
    items = items or []
    code = study_code.strip()
    pname = patient_name.strip()
    now_str = now_vn().strftime("%Y-%m-%d %H:%M:%S")
    added = skipped = 0

    with closing(_conn(path)) as c:
        if study_id is None:
            first_et = next(
                (it["report"].get("analyzed_at") for it in items if it.get("report", {}).get("analyzed_at")),
                now_str,
            )
            cur = c.execute(
                "INSERT INTO studies (created_at, exam_time, study_code, patient_name, age, note, triage_status, created_by) "
                "VALUES (?, ?, ?, ?, ?, ?, 'Chờ đọc', ?)",
                (now_str, first_et, code, pname, age, note.strip(), created_by.strip()),
            )
            study_id = cur.lastrowid
            existing_hashes: set[str] = set()
        else:
            existing_hashes = {
                r[0]
                for r in c.execute(
                    "SELECT image_hash FROM cases WHERE study_id=? AND image_hash != ''",
                    (study_id,),
                )
            }
            if note.strip():
                c.execute(
                    "UPDATE studies SET note=CASE WHEN note='' THEN ? ELSE note || char(10) || ? END WHERE id=?",
                    (note.strip(), note.strip(), study_id),
                )

        for it in items:
            rep = it["report"]
            ihash = str(it.get("image_hash") or "").strip()
            if ihash and ihash in existing_hashes:
                skipped += 1
                continue
            if ihash:
                existing_hashes.add(ihash)
            view_pos = str(it.get("view_pos") or "").strip()
            inote = str(it.get("note") if it.get("note") is not None else note).strip()
            c.execute(
                "INSERT INTO cases (study_id, created_at, case_code, patient_name, age, note, view_pos, "
                "image_name, image_hash, width, height, profile, conf, priority, top_score, n_det, "
                "detections_json, overlay_jpg, orig_jpg, analyzed_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    study_id,
                    now_str,
                    code,
                    pname,
                    age,
                    inote,
                    view_pos,
                    rep["image"],
                    ihash,
                    rep["size_wh"][0],
                    rep["size_wh"][1],
                    rep["profile"],
                    rep["conf"],
                    rep["priority"],
                    rep["top_score"],
                    len(rep["detections"]),
                    json.dumps(rep["detections"], ensure_ascii=False),
                    _blob(it.get("overlay_jpg")),
                    _blob(it.get("orig_jpg")),
                    rep.get("analyzed_at") or now_str,
                ),
            )
            added += 1

        _sync_study(c, study_id)
        c.commit()
        return study_id, added, skipped


def study_existing_hashes(study_code: str, path: Path | None = None) -> set[str]:
    """Lấy tập image_hash đã lưu trong DB cho mã bệnh nhân này (chống lưu trùng sau F5)."""
    code = study_code.strip()
    if not code:
        return set()
    with closing(_conn(path)) as c:
        return {
            r[0]
            for r in c.execute(
                "SELECT DISTINCT c.image_hash FROM cases c "
                "LEFT JOIN studies s ON c.study_id = s.id "
                "WHERE (s.study_code=? OR c.case_code=?) AND c.image_hash != ''",
                (code, code),
            )
        }


def list_studies(
    priorities=None,
    statuses=None,
    search: str = "",
    path: Path | None = None,
    order: str = "triage",
) -> list[dict]:
    """Lấy danh sách Ca khám (mặc định sắp theo Hàng đợi ưu tiên: Chờ đọc & CAO trước)."""
    q = (
        "SELECT s.*, "
        "COALESCE((SELECT GROUP_CONCAT(CASE WHEN c.view_pos != '' THEN c.view_pos ELSE '—' END, ', ') "
        "          FROM cases c WHERE c.study_id = s.id), '') AS views_text "
        "FROM studies s"
    )
    where, args = [], []
    if priorities:
        where.append("s.priority IN (%s)" % ",".join("?" * len(priorities)))
        args += list(priorities)
    if statuses:
        where.append("s.triage_status IN (%s)" % ",".join("?" * len(statuses)))
        args += list(statuses)
    if search.strip():
        like = f"%{search.strip()}%"
        where.append(
            "(s.study_code LIKE ? OR s.patient_name LIKE ? OR s.note LIKE ? "
            "OR EXISTS (SELECT 1 FROM cases c WHERE c.study_id = s.id AND (c.image_name LIKE ? OR c.note LIKE ?)))"
        )
        args += [like] * 5
    if where:
        q += " WHERE " + " AND ".join(where)

    with closing(_conn(path)) as c:
        rows = [dict(r) for r in c.execute(q, args)]

    if order == "triage":
        rows.sort(
            key=lambda r: (
                1 if r["triage_status"] == "Đã đọc" else 0,
                PRIORITY_ORDER.get(r["priority"], 9),
                -(r["top_score"] or 0.0),
                r["exam_time"],
                r["id"],
            )
        )
    elif order == "priority":
        rows.sort(
            key=lambda r: (
                PRIORITY_ORDER.get(r["priority"], 9),
                -(r["top_score"] or 0.0),
                r["exam_time"],
                r["id"],
            )
        )
    elif order == "time_asc":
        rows.sort(key=lambda r: (r["exam_time"], r["id"]))
    else:
        rows.sort(key=lambda r: (r["exam_time"], r["id"]), reverse=True)
    return rows


def get_study(study_id: int, path: Path | None = None) -> dict | None:
    """Lấy đầy đủ thông tin một Ca khám kèm danh sách các phim sắp theo thứ tự chuẩn."""
    with closing(_conn(path)) as c:
        s = c.execute("SELECT * FROM studies WHERE id=?", (study_id,)).fetchone()
        if s is None:
            return None
        imgs = []
        for r in c.execute("SELECT * FROM cases WHERE study_id=? ORDER BY id ASC", (study_id,)):
            d = dict(r)
            d["detections"] = json.loads(d.pop("detections_json") or "[]")
            imgs.append(d)
    imgs.sort(key=lambda x: (VIEW_ORDER.get(x.get("view_pos") or "", 9), x["id"]))
    out = dict(s)
    out["images"] = imgs
    return out


def set_study_status(
    study_id: int,
    status: str,
    reviewed_by: str = "",
    note: str | None = None,
    path: Path | None = None,
) -> None:
    if status not in TRIAGE_STATUSES:
        raise ValueError(f"Trạng thái không hợp lệ: {status}")
    rev_at = now_vn().strftime("%Y-%m-%d %H:%M:%S") if status == "Đã đọc" else ""
    rev_by = reviewed_by.strip() if status in ("Đang đọc", "Đã đọc") else ""
    with closing(_conn(path)) as c:
        if note is None:
            c.execute(
                "UPDATE studies SET triage_status=?, reviewed_at=?, reviewed_by=? WHERE id=?",
                (status, rev_at, rev_by, study_id),
            )
        else:
            c.execute(
                "UPDATE studies SET triage_status=?, reviewed_at=?, reviewed_by=?, note=? WHERE id=?",
                (status, rev_at, rev_by, note.strip(), study_id),
            )
        c.commit()


def update_study(
    study_id: int,
    study_code: str,
    patient_name: str,
    age: int | None,
    note: str,
    triage_status: str | None = None,
    reviewed_by: str = "",
    path: Path | None = None,
) -> None:
    code = study_code.strip()
    pname = patient_name.strip()
    with closing(_conn(path)) as c:
        c.execute(
            "UPDATE studies SET study_code=?, patient_name=?, age=?, note=? WHERE id=?",
            (code, pname, age, note.strip(), study_id),
        )
        c.execute(
            "UPDATE cases SET case_code=?, patient_name=?, age=? WHERE study_id=?",
            (code, pname, age, study_id),
        )
        if triage_status is not None:
            if triage_status not in TRIAGE_STATUSES:
                raise ValueError(f"Trạng thái không hợp lệ: {triage_status}")
            rev_at = now_vn().strftime("%Y-%m-%d %H:%M:%S") if triage_status == "Đã đọc" else ""
            rev_by = reviewed_by.strip() if triage_status in ("Đang đọc", "Đã đọc") else ""
            c.execute(
                "UPDATE studies SET triage_status=?, reviewed_at=?, reviewed_by=? WHERE id=?",
                (triage_status, rev_at, rev_by, study_id),
            )
        c.commit()


def update_case_view(case_id: int, view_pos: str, path: Path | None = None) -> None:
    with closing(_conn(path)) as c:
        c.execute("UPDATE cases SET view_pos=? WHERE id=?", (view_pos.strip(), case_id))
        c.commit()


def delete_study(study_id: int, path: Path | None = None) -> None:
    with closing(_conn(path)) as c:
        c.execute("DELETE FROM cases WHERE study_id=?", (study_id,))
        c.execute("DELETE FROM studies WHERE id=?", (study_id,))
        c.commit()


# ------------------------- API tương thích từng phim (cases) -------------------------
def add_case(
    report: dict,
    overlay_rgb: "np.ndarray | bytes",
    case_code: str = "",
    patient_name: str = "",
    note: str = "",
    path: Path | None = None,
    age: int | None = None,
    view_pos: str = "",
    orig_jpg: "np.ndarray | bytes | None" = None,
    image_hash: str = "",
    study_id: int | None = None,
) -> int:
    """Lưu 1 phim đơn lẻ (tự tạo hoặc gắn vào Study). Giữ tương thích với bộ test cũ."""
    code = case_code.strip() or report.get("image", "CASE")
    vp = view_pos.strip() or guess_view(report.get("image", ""))
    sid, _added, _skipped = save_study(
        code,
        patient_name=patient_name,
        age=age,
        note=note,
        items=[
            {
                "report": report,
                "overlay_jpg": overlay_rgb,
                "orig_jpg": orig_jpg,
                "view_pos": vp,
                "image_hash": image_hash,
                "note": note,
            }
        ],
        study_id=study_id,
        path=path,
    )
    with closing(_conn(path)) as c:
        row = c.execute("SELECT MAX(id) FROM cases WHERE study_id=?", (sid,)).fetchone()
        return int(row[0])


def list_cases(priorities=None, search: str = "", path: Path | None = None, order: str = "time_desc") -> list[dict]:
    """exam_time = thời điểm phân tích ảnh (ca cũ chưa có thì lấy thời điểm lưu)."""
    q = (
        "SELECT id, study_id, COALESCE(NULLIF(analyzed_at, ''), created_at) AS exam_time, created_at, "
        "case_code, patient_name, age, view_pos, image_name, profile, priority, top_score, n_det, note FROM cases"
    )
    args, where = [], []
    if priorities:
        where.append("priority IN (%s)" % ",".join("?" * len(priorities)))
        args += list(priorities)
    if search.strip():
        where.append("(case_code LIKE ? OR patient_name LIKE ? OR image_name LIKE ? OR note LIKE ?)")
        args += [f"%{search.strip()}%"] * 4
    if where:
        q += " WHERE " + " AND ".join(where)
    with closing(_conn(path)) as c:
        rows = [dict(r) for r in c.execute(q, args)]
    if order == "priority":
        rows.sort(key=lambda r: (PRIORITY_ORDER.get(r["priority"], 9), -r["id"]))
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


def update_case(
    case_id: int,
    case_code: str,
    patient_name: str,
    note: str,
    path: Path | None = None,
    age: int | None = None,
):
    with closing(_conn(path)) as c:
        c.execute(
            "UPDATE cases SET case_code=?, patient_name=?, age=?, note=? WHERE id=?",
            (case_code.strip(), patient_name.strip(), age, note.strip(), case_id),
        )
        row = c.execute("SELECT study_id FROM cases WHERE id=?", (case_id,)).fetchone()
        if row and row["study_id"]:
            c.execute(
                "UPDATE studies SET study_code=?, patient_name=?, age=? WHERE id=?",
                (case_code.strip(), patient_name.strip(), age, row["study_id"]),
            )
        c.commit()


def delete_case(case_id: int, path: Path | None = None):
    with closing(_conn(path)) as c:
        row = c.execute("SELECT study_id FROM cases WHERE id=?", (case_id,)).fetchone()
        c.execute("DELETE FROM cases WHERE id=?", (case_id,))
        if row and row["study_id"]:
            _sync_study(c, row["study_id"])
        c.commit()


def delete_all(path: Path | None = None):
    with closing(_conn(path)) as c:
        c.execute("DELETE FROM cases")
        c.execute("DELETE FROM studies")
        c.commit()
