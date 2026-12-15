"""Phân tích hàng loạt nhiều ảnh: xử lý lần lượt, tổng hợp kết quả và xuất báo cáo.
Không phụ thuộc Streamlit nên kiểm thử được độc lập (xem test_batch.py).
Chỉ dùng cho nghiên cứu/học tập, KHÔNG dùng để chẩn đoán."""
from __future__ import annotations
import base64
import csv
import hashlib
import html
import io
import json
import re
import time
import zipfile
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

from inference import load_image_gray, run_pipeline, draw_result, result_to_dict

VN_TZ = timezone(timedelta(hours=7))                     # giờ Việt Nam (máy chủ cloud chạy UTC)


def now_vn() -> datetime:
    return datetime.now(VN_TZ)

PRIORITY_ORDER = {"CAO": 0, "TRUNG BÌNH": 1, "THƯỜNG": 2}
PRIORITY_ICON = {"CAO": "🔴", "TRUNG BÌNH": "🟠", "THƯỜNG": "🟢"}
DISCLAIMER = "Chỉ dùng cho nghiên cứu, không dùng để chẩn đoán."


# ------------------------- tiện ích -------------------------
def file_id(name: str, data: bytes) -> str:
    """Định danh ảnh theo tên + dung lượng + băm nội dung (2 file trùng tên khác nội dung vẫn phân biệt được)."""
    return f"{name}|{len(data)}|{hashlib.md5(data).hexdigest()[:10]}"


def settings_key(profile: str, conf: float, priority_high: float, classes) -> tuple:
    return (profile, round(float(conf), 4), round(float(priority_high), 4), tuple(classes))


def safe_name(s: str, default: str = "anh", max_len: int = 60) -> str:
    s = re.sub(r"[^\w.\-]+", "_", str(s), flags=re.UNICODE).strip("._")
    return (s or default)[:max_len]


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def encode_jpg(rgb: np.ndarray, max_side: int = 1600, quality: int = 85) -> bytes:
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def encode_gray_jpg(gray: np.ndarray, max_side: int = 1600, quality: int = 88) -> bytes:
    """Lưu ảnh xám gốc dạng JPEG để phục vụ soi lại (CLAHE / ẩn-hiện box) trong hàng đợi."""
    h, w = gray.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def _thumb_uri(gray: np.ndarray, side: int = 96) -> str:
    h, w = gray.shape
    s = side / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def err_text(e: Exception) -> str:
    from PIL import UnidentifiedImageError
    if isinstance(e, UnidentifiedImageError):
        return "Không đọc được ảnh (tệp hỏng hoặc sai định dạng)"
    return f"{type(e).__name__}: {e}"


def read_meta(data: bytes) -> dict:
    """Đọc nhanh thông tin ảnh để hiển thị danh sách (kích thước, ảnh xem trước). Gọi 1 lần cho mỗi ảnh."""
    try:
        arr = load_image_gray(io.BytesIO(data))
        h, w = arr.shape
        return {"w": w, "h": h, "thumb": _thumb_uri(arr), "error": None, "small": min(h, w) < 256}
    except Exception as e:
        return {"w": 0, "h": 0, "thumb": None, "error": err_text(e), "small": False}


# ------------------------- phân tích -------------------------
def analyze_one(name: str, data: bytes, det, profile: str, conf: float, classes, priority_high: float) -> dict:
    """Phân tích 1 ảnh. Không ném lỗi: lỗi ở ảnh nào chỉ đánh dấu ảnh đó để cả lô vẫn chạy tiếp."""
    settings = settings_key(profile, conf, priority_high, classes)
    ts = time.time()                                       # thời điểm khám = lúc bắt đầu phân tích ảnh này
    at = datetime.fromtimestamp(ts, VN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    try:
        arr = load_image_gray(io.BytesIO(data))
        H, W = arr.shape
        res = run_pipeline(arr, det.raw_predict, det.cfg, conf, classes, priority_high)
        report = result_to_dict(res, name, profile, conf, (W, H), priority_high)
        report["analyzed_at"] = at
        return {"ok": True, "error": "", "analyzed_at": at, "analyzed_ts": ts, "settings": settings, "res": res, "report": report,
                "overlay_jpg": encode_jpg(draw_result(arr, res, False)), "orig_jpg": encode_gray_jpg(arr), "saved": {}}
    except Exception as e:
        return {"ok": False, "error": err_text(e), "analyzed_at": at, "analyzed_ts": ts, "settings": settings, "res": None,
                "report": None, "overlay_jpg": b"", "orig_jpg": b"", "saved": {}}


def status_of(item: dict | None, settings: tuple) -> str:
    """pending (chưa chạy) | outdated (đã đổi cài đặt) | done | error"""
    if item is None:
        return "pending"
    if item["settings"] != settings:
        return "outdated"
    return "done" if item["ok"] else "error"


SORT_MODES = {"asc": "Thời gian khám (cũ → mới)", "desc": "Thời gian khám (mới → cũ)", "upload": "Thứ tự tải lên"}


def order_files(files, results: dict, mode: str = "asc") -> list[tuple]:
    """Trả [(stt, fid, name, data)], stt = số thứ tự khi tải lên. Ảnh chưa phân tích (chưa có thời gian khám)
    luôn xếp cuối theo thứ tự tải lên."""
    rows = [(i, fid, name, data) for i, (fid, name, data) in enumerate(files, 1)]
    if mode == "upload":
        return rows
    done = [r for r in rows if r[1] in results and results[r[1]].get("analyzed_ts")]
    rest = [r for r in rows if r not in done]
    done.sort(key=lambda r: (results[r[1]]["analyzed_ts"], r[0]), reverse=(mode == "desc"))
    return done + rest


def make_entries(files, metas: dict, results: dict, settings: tuple, views: dict | None = None) -> list[dict]:
    """files: [(fid, name, data)] theo thứ tự tải lên. Chỉ lấy ảnh đã có kết quả (done/error) ứng với cài đặt hiện tại."""
    out = []
    for i, (fid, name, _data) in enumerate(files, 1):
        item = results.get(fid)
        if status_of(item, settings) not in ("done", "error"):
            continue
        m = metas.get(fid, {})
        out.append({"index": i, "fid": fid, "name": name, "view": (views or {}).get(fid, ""),
                    "w": m.get("w", 0), "h": m.get("h", 0),
                    "ok": item["ok"], "error": item["error"], "report": item["report"],
                    "analyzed_at": item.get("analyzed_at", ""),
                    "overlay_jpg": item["overlay_jpg"], "orig_jpg": item.get("orig_jpg", b"")})
    return out


# ------------------------- tổng hợp -------------------------
def _count_classes(report: dict) -> tuple[int, int]:
    mass = sum(1 for d in report["detections"] if d["class"] == "Mass")
    return mass, len(report["detections"]) - mass


def sort_entries(entries: list[dict]) -> list[dict]:
    """Ưu tiên cao lên đầu, điểm cao hơn trước; ảnh lỗi xuống cuối."""
    return sorted(entries, key=lambda e: (not e["ok"],
                                          PRIORITY_ORDER.get(e["report"]["priority"], 9) if e["ok"] else 9,
                                          -(e["report"]["top_score"] if e["ok"] else 0), e["index"]))


def summarize(entries: list[dict]) -> dict:
    ok = [e for e in entries if e["ok"]]
    by_pri = {p: [e for e in ok if e["report"]["priority"] == p] for p in PRIORITY_ORDER}
    n_mass = n_calc = 0
    for e in ok:
        m, c = _count_classes(e["report"])
        n_mass += m
        n_calc += c
    overall = next((p for p in PRIORITY_ORDER if by_pri[p]), None)
    top = max(ok, key=lambda e: e["report"]["top_score"], default=None)
    return {"n_images": len(entries), "n_ok": len(ok), "n_error": len(entries) - len(ok),
            "n_cao": len(by_pri["CAO"]), "n_tb": len(by_pri["TRUNG BÌNH"]), "n_thuong": len(by_pri["THƯỜNG"]),
            "n_lesions": n_mass + n_calc, "n_mass": n_mass, "n_calc": n_calc,
            "overall": overall, "top_image": top["name"] if top else None,
            "top_score": top["report"]["top_score"] if top else 0.0,
            "elapsed_s": round(sum(e["report"]["elapsed_s"] for e in ok), 2),
            "high_images": [e["name"] for e in by_pri["CAO"]]}


def summary_rows(entries: list[dict]) -> list[dict]:
    rows = []
    for e in sort_entries(entries):
        view = e.get("view") or "—"
        if e["ok"]:
            r = e["report"]
            m, c = _count_classes(r)
            rows.append({"STT": e["index"], "Ảnh": e["name"], "Thế chụp": view, "Thời gian khám": e["analyzed_at"],
                         "Kích thước": f"{e['w']}×{e['h']}", "Ưu tiên": r["priority"], "Điểm cao nhất": r["top_score"],
                         "Mass": m, "Calc": c, "Tổng tổn thương": m + c, "Thời gian (s)": r["elapsed_s"], "Trạng thái": "Hoàn tất"})
        else:
            rows.append({"STT": e["index"], "Ảnh": e["name"], "Thế chụp": view, "Thời gian khám": e["analyzed_at"],
                         "Kích thước": f"{e['w']}×{e['h']}", "Ưu tiên": "—", "Điểm cao nhất": None,
                         "Mass": None, "Calc": None, "Tổng tổn thương": None,
                         "Thời gian (s)": None, "Trạng thái": f"Lỗi: {e['error']}"})
    return rows


def detection_rows(entries: list[dict]) -> list[dict]:
    rows = []
    for e in sort_entries([x for x in entries if x["ok"]]):
        view = e.get("view") or "—"
        for d in e["report"]["detections"]:
            x1, y1, x2, y2 = d["box_xyxy"]
            rows.append({"STT": e["index"], "Ảnh": e["name"], "Thế chụp": view, "Ưu tiên ảnh": e["report"]["priority"],
                         "Lớp": d["class"], "Điểm": d["score"], "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return rows


# ------------------------- xuất báo cáo -------------------------
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def csv_safe_cell(val):
    """Chặn CSV formula injection (Excel/Calc thực thi ô bắt đầu bằng =, +, -, @, tab, cr)."""
    if val is None:
        return ""
    if isinstance(val, str):
        s = val.lstrip()
        if val.startswith(("\t", "\r")) or s.startswith(_CSV_FORMULA_PREFIXES):
            return "'" + val
    return val


def _csv_bytes(rows: list[dict], columns: list[str] | None = None) -> bytes:
    cols = columns or (list(rows[0]) if rows else [])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: csv_safe_cell(r.get(k)) for k in cols})
    return buf.getvalue().encode("utf-8-sig")            # utf-8-sig để Excel đọc đúng tiếng Việt


def dataframe_to_csv_bytes(df) -> bytes:
    """Xuất DataFrame thành CSV có BOM UTF-8 và chống CSV injection."""
    cols = list(df.columns)
    return _csv_bytes(df.to_dict(orient="records"), cols)


SUMMARY_COLS = ["STT", "Ảnh", "Thế chụp", "Thời gian khám", "Kích thước", "Ưu tiên", "Điểm cao nhất", "Mass", "Calc", "Tổng tổn thương",
                "Thời gian (s)", "Trạng thái"]
DET_COLS = ["STT", "Ảnh", "Thế chụp", "Ưu tiên ảnh", "Lớp", "Điểm", "x1", "y1", "x2", "y2"]


def build_summary_csv(entries) -> bytes:
    return _csv_bytes(summary_rows(entries), SUMMARY_COLS)


def build_detections_csv(entries) -> bytes:
    return _csv_bytes(detection_rows(entries), DET_COLS)


def build_json(entries: list[dict], patient: dict, info: dict) -> str:
    s = summarize(entries)
    images = []
    for e in sorted(entries, key=lambda x: x["index"]):
        if e["ok"]:
            images.append({"index": e["index"], "status": "done", "view": e.get("view", ""),
                           **{k: v for k, v in e["report"].items() if k not in ("patient", "disclaimer")}})
        else:
            images.append({"index": e["index"], "status": "error", "view": e.get("view", ""),
                           "image": e["name"], "error": e["error"]})
    return json.dumps({"report_type": "batch_summary", "created_at": info.get("created_at"), "patient": patient,
                       "model": {"profile": info.get("profile"), "label": info.get("profile_label")},
                       "settings": {"conf": info.get("conf"), "priority_high": info.get("priority_high"),
                                    "classes": info.get("classes")},
                       "summary": s, "images": images, "disclaimer": DISCLAIMER}, ensure_ascii=False, indent=2)


_CSS = """
body{font-family:Segoe UI,Roboto,Arial,sans-serif;color:#1a1a1a;max-width:980px;margin:24px auto;padding:0 16px;line-height:1.45}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px;border-bottom:2px solid #ddd;padding-bottom:4px}
h3{font-size:15px;margin:0 0 6px}.muted{color:#666;font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0}
th,td{border:1px solid #ccc;padding:5px 8px;text-align:left}th{background:#f1f3f5}
.kv td:first-child{width:200px;background:#f8f9fa;font-weight:600}
.badge{display:inline-block;white-space:nowrap;padding:1px 9px;border-radius:10px;font-weight:700;font-size:12px;color:#fff}
.p-cao{background:#d62828}.p-tb{background:#f08c00}.p-th{background:#2b9348}.p-err{background:#868e96}
.box{border-left:5px solid #888;background:#f8f9fa;padding:8px 12px;margin:10px 0}
.box.p-cao-b{border-color:#d62828}.box.p-tb-b{border-color:#f08c00}.box.p-th-b{border-color:#2b9348}
section.img{page-break-inside:avoid;margin:16px 0 22px}
section.img img{max-width:100%;max-height:560px;border:1px solid #bbb;display:block;margin:6px 0}
.warn{border:1px solid #d62828;color:#d62828;padding:6px 10px;margin-top:28px;font-size:13px}
@media print{body{margin:0;max-width:none}}
"""
_PCLS = {"CAO": "p-cao", "TRUNG BÌNH": "p-tb", "THƯỜNG": "p-th"}


def _badge(p: str) -> str:
    return f'<span class="badge {_PCLS.get(p, "p-err")}">{html.escape(p)}</span>'


def build_html(entries: list[dict], patient: dict, info: dict) -> str:
    e_ = html.escape
    s = summarize(entries)
    rows_p = [("Mã bệnh nhân", patient.get("code") or "—"),            # báo cáo không kèm họ tên, tuổi
              ("Thời gian lập báo cáo", info.get("created_at", "")),
              ("Mô hình", info.get("profile_label") or info.get("profile") or ""),
              ("Ngưỡng hiển thị / ưu tiên CAO", f"{info.get('conf')} / {info.get('priority_high')}"),
              ("Lớp được xét", ", ".join(info.get("classes") or []))]
    head = "".join(f"<tr><td>{e_(str(k))}</td><td>{e_(str(v))}</td></tr>" for k, v in rows_p)

    if s["overall"]:
        names = ", ".join(s["high_images"]) if s["overall"] == "CAO" else ""
        concl = (f'<div class="box {_PCLS[s["overall"]]}-b"><b>Mức ưu tiên chung của ca: {_badge(s["overall"])}</b><br>'
                 f'Điểm cao nhất {s["top_score"]:.2f} (ảnh <i>{e_(s["top_image"] or "")}</i>). '
                 f'Tổng {s["n_lesions"]} tổn thương ({s["n_mass"]} Mass, {s["n_calc"]} Calc) trên {s["n_ok"]} ảnh.'
                 + (f'<br>Ảnh ưu tiên CAO: {e_(names)}.' if names else "") + "</div>")
    else:
        concl = '<div class="box">Không có ảnh nào được phân tích thành công.</div>'

    counts = (f"Tổng {s['n_images']} ảnh · hoàn tất {s['n_ok']} · lỗi {s['n_error']} · "
              f"CAO {s['n_cao']} · TRUNG BÌNH {s['n_tb']} · THƯỜNG {s['n_thuong']}")

    trs = []
    for r in summary_rows(entries):
        pri = r["Ưu tiên"]
        trs.append("<tr>" + "".join(
            f"<td>{_badge(pri) if k == 'Ưu tiên' and pri != '—' else e_('' if r[k] is None else str(r[k]))}</td>"
            for k in SUMMARY_COLS) + "</tr>")
    table = ("<table><tr>" + "".join(f"<th>{e_(c)}</th>" for c in SUMMARY_COLS) + "</tr>" + "".join(trs) + "</table>")

    secs = []
    for e in sorted(entries, key=lambda x: x["index"]):
        view_tag = f" [{e_(e['view'])}]" if e.get("view") else ""
        title = f"{e['index']}. {e_(e['name'])}{view_tag}"
        if not e["ok"]:
            secs.append(f'<section class="img"><h3>{title} {_badge("LỖI")}</h3><p class="muted">{e_(e["error"])}</p></section>')
            continue
        r = e["report"]
        img = (f'<img alt="{e_(e["name"])}" src="data:image/jpeg;base64,{base64.b64encode(e["overlay_jpg"]).decode()}">'
               if e["overlay_jpg"] else "")
        if r["detections"]:
            dt = ("<table><tr><th>Lớp</th><th>Điểm</th><th>Box (x1, y1, x2, y2)</th></tr>" + "".join(
                f"<tr><td>{e_(d['class'])}</td><td>{d['score']:.3f}</td><td>{e_(str(d['box_xyxy']))}</td></tr>"
                for d in r["detections"]) + "</table>")
        else:
            dt = '<p class="muted">Không có tổn thương nào vượt ngưỡng hiển thị.</p>'
        secs.append(f'<section class="img"><h3>{title} {_badge(r["priority"])}</h3>'
                    f'<div class="muted">{e["w"]}×{e["h"]} px · điểm cao nhất {r["top_score"]:.2f} · '
                    f'{len(r["detections"])} tổn thương · {r["elapsed_s"]}s</div>{img}{dt}</section>')

    return (f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Báo cáo tổng hợp nhũ ảnh</title>'
            f'<style>{_CSS}</style></head><body><h1>Báo cáo tổng hợp phân tích nhũ ảnh</h1>'
            f'<div class="muted">Mammo AI Triage · {e_(info.get("created_at", ""))}</div>'
            f'<h2>Thông tin ca</h2><table class="kv">{head}</table>'
            f'<h2>Kết luận tổng hợp</h2>{concl}<div class="muted">{e_(counts)}</div>'
            f'<h2>Tổng hợp từng ảnh</h2>{table}<h2>Chi tiết từng ảnh</h2>{"".join(secs)}'
            f'<div class="warn">⚠️ {e_(DISCLAIMER)} Kết quả chỉ mang tính tham khảo, không thay thế kết luận của bác sĩ.</div>'
            f'</body></html>')


def build_zip(entries: list[dict], patient: dict, info: dict) -> bytes:
    """Gói đầy đủ: báo cáo HTML, JSON, 2 file CSV và ảnh kết quả đã vẽ khung."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("bao_cao_tong_hop.html", build_html(entries, patient, info))
        z.writestr("bao_cao_tong_hop.json", build_json(entries, patient, info))
        z.writestr("tong_hop_anh.csv", build_summary_csv(entries))
        z.writestr("chi_tiet_ton_thuong.csv", build_detections_csv(entries))
        for e in sorted(entries, key=lambda x: x["index"]):
            if e["ok"] and e["overlay_jpg"]:
                stem = safe_name(e["name"].rsplit(".", 1)[0])
                z.writestr(f"anh_ket_qua/{e['index']:02d}_{stem}.jpg", e["overlay_jpg"])
    return buf.getvalue()


def auto_note(report: dict) -> str:
    """Ghi chú tự động theo mức độ phát hiện của một ảnh (dùng khi lưu vào danh sách ca)."""
    pri, n, top = report["priority"], len(report["detections"]), report["top_score"]
    if n == 0:
        return f"Mức {pri}: không có tổn thương vượt ngưỡng hiển thị."
    n_mass, n_calc = _count_classes(report)
    detail = ", ".join(x for x in (f"{n_mass} Mass" if n_mass else "", f"{n_calc} Calc" if n_calc else "") if x)
    advice = {"CAO": "Nên được bác sĩ xem xét sớm.", "TRUNG BÌNH": "Nên được bác sĩ xem lại."}.get(pri, "")
    return f"Mức {pri}: phát hiện {n} tổn thương ({detail}), điểm cao nhất {top:.2f}. {advice}".strip()


def make_info(profile: str, profile_label: str, conf: float, priority_high: float, class_names: list[str]) -> dict:
    return {"created_at": now_vn().strftime("%Y-%m-%d %H:%M:%S"), "profile": profile,
            "profile_label": profile_label, "conf": conf, "priority_high": priority_high, "classes": class_names}
