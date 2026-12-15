"""Lõi suy luận cho Web App: cắt nền -> YOLO (Mass + Calc) -> ROI -> mức ưu tiên.
Tái hiện đúng pipeline trong notebook (breast_bbox, roi_window, hybrid Mass/Calc).
Chỉ dùng cho nghiên cứu/học tập, KHÔNG dùng để chẩn đoán."""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).parent / "models"
STD_VIEWS = ("L-CC", "L-MLO", "R-CC", "R-MLO")
VIEWS = STD_VIEWS + ("Khác",)
_VIEW_RE = re.compile(r"(?:^|[^a-z0-9])([lr])[\s_-]*(cc|mlo)(?:[^a-z0-9]|$)", re.IGNORECASE)


def guess_view(filename: str) -> str:
    """Đoán thế chụp nhũ ảnh chuẩn (L-CC, L-MLO, R-CC, R-MLO) từ tên file nếu có."""
    stem = Path(str(filename)).stem
    m = _VIEW_RE.search(stem)
    if not m:
        return ""
    return f"{m.group(1).upper()}-{m.group(2).upper()}"


def apply_clahe(arr: np.ndarray, clip_limit: float = 2.5, tile_size: int = 8) -> np.ndarray:
    """Tăng tương phản cục bộ CLAHE cho ảnh xám, giữ nguyên nền đen ngoài vùng vú."""
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    if gray.dtype != np.uint8:
        gray = gray.astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=max(0.5, float(clip_limit)), tileGridSize=(tile_size, tile_size))
    out = clahe.apply(gray)
    out[gray <= 2] = 0
    return out


def enhance_gray(arr: np.ndarray, use_clahe: bool = False, clip_limit: float = 2.5, invert: bool = False) -> np.ndarray:
    """Chuẩn bị ảnh xám để bác sĩ soi tổn thương (tùy chọn CLAHE + đảo màu âm bản)."""
    out = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr.copy()
    if use_clahe:
        out = apply_clahe(out, clip_limit=clip_limit)
    if invert:
        out = 255 - out
    return out


# ------------------------- tiền xử lý -------------------------
def breast_bbox(arr: np.ndarray, margin: float = 0.02, otsu_clamp=(5, 30)):
    """Gaussian -> Otsu (có chặn) -> closing -> contour lớn nhất. Trả (x0, y0, x1, y1)."""
    H, W = arr.shape
    blur = cv2.GaussianBlur(arr, (5, 5), 0)
    t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = float(np.clip(t, *otsu_clamp))
    mask = (blur > t).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0, 0, W, H
    x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    mx, my = int(margin * W), int(margin * H)
    return max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my)


def roi_window(bb, W, H, margin=0.25, min_size=64):
    x1, y1, x2, y2 = bb
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = max(bw * (1 + 2 * margin), min_size) / 2, max(bh * (1 + 2 * margin), min_size) / 2
    return int(max(0, cx - hw)), int(max(0, cy - hh)), int(min(W, cx + hw)), int(min(H, cy + hh))


def load_image_gray(file_or_path) -> np.ndarray:
    """Đọc PNG/JPG -> mảng xám uint8. (DICOM xem phần Giai đoạn mở rộng trong hướng dẫn.)"""
    img = Image.open(file_or_path)
    if img.mode in ("I;16", "I", "F"):          # ảnh 16-bit: chuẩn hoá về 8-bit
        a = np.asarray(img).astype(np.float32)
        a = (a - a.min()) / max(1e-6, a.max() - a.min()) * 255
        return a.astype(np.uint8)
    return np.asarray(img.convert("L"))


# ------------------------- kết quả -------------------------
@dataclass
class Detection:
    cls_id: int
    cls_name: str
    score: float
    box: list            # [x1, y1, x2, y2] trên ảnh GỐC
    roi_box: list = field(default_factory=list)


@dataclass
class Result:
    detections: list
    priority: str        # "CAO" | "TRUNG BÌNH" | "THƯỜNG"
    top_score: float
    crop_box: tuple
    elapsed_s: float = 0.0


# ------------------------- bộ phát hiện -------------------------
def load_profiles(base_dir: Path = BASE_DIR) -> dict:
    return json.loads((base_dir / "profiles.json").read_text(encoding="utf-8"))


class MammoDetector:
    """Nạp mô hình theo profile (models/profiles.json). Nếu Mass và Calc dùng cùng weights + imgsz
    thì chỉ suy luận 1 lần. Mass (lớp 0) lấy từ nguồn mass; Calc (lớp 1) lấy từ nguồn calc, bỏ box < calc_min_conf."""

    _YOLO_CACHE: dict = {}                       # weights -> YOLO (mỗi file chỉ nạp 1 lần)

    def __init__(self, profile: str = "default", base_dir: Path = BASE_DIR, device: str = "cpu"):
        self.cfg = json.loads((base_dir / "model_config.json").read_text(encoding="utf-8"))
        self.profile_name = profile
        self.profile = load_profiles(base_dir)[profile]
        self.device = device
        self.base_dir = base_dir
        for role in ("mass", "calc"):
            w = base_dir / self.profile[role]["weights"]
            if not w.exists():
                raise FileNotFoundError(f"Thiếu file trọng số: {w}")
        self.mass_model = self._load(self.profile["mass"]["weights"])
        self.calc_model = self._load(self.profile["calc"]["weights"])

    def _load(self, rel: str):
        if rel not in self._YOLO_CACHE:
            from ultralytics import YOLO           # import muộn: test được khi chưa cài torch
            self._YOLO_CACHE[rel] = YOLO(str(self.base_dir / rel))
        return self._YOLO_CACHE[rel]

    def _raw(self, model, img, imgsz, conf):
        r = model.predict(source=img, imgsz=imgsz, conf=conf, iou=0.6, max_det=100,
                          device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        return [(int(c), float(s), [float(v) for v in bb]) for bb, c, s in
                zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]

    def raw_predict(self, crop_rgb: np.ndarray, conf_min: float):
        m, c = self.profile["mass"], self.profile["calc"]
        if m == c:                                           # 1 mô hình cho cả 2 lớp
            both = self._raw(self.mass_model, crop_rgb, m["imgsz"], conf_min)
            mass = [q for q in both if q[0] == 0]
            calc = [q for q in both if q[0] == 1]
        else:
            mass = [q for q in self._raw(self.mass_model, crop_rgb, m["imgsz"], conf_min) if q[0] == 0]
            calc = [q for q in self._raw(self.calc_model, crop_rgb, c["imgsz"], conf_min) if q[0] == 1]
        calc_floor = min(float(conf_min), float(self.cfg.get("calc_min_conf", conf_min)))
        return mass + [q for q in calc if q[1] >= calc_floor]

    def warmup(self):
        """Chạy thử 1 ảnh đen để lần dự đoán thật đầu tiên không bị chậm."""
        self.raw_predict(np.zeros((640, 640, 3), np.uint8), 0.5)


def run_pipeline(arr: np.ndarray, raw_predict, cfg: dict, conf: float | None = None, classes=(0, 1),
                 priority_high: float | None = None) -> Result:
    """arr: ảnh xám gốc. raw_predict(crop_rgb, conf_min) -> [(cls, score, [x1,y1,x2,y2])] trên ảnh đã cắt.
    classes: các lớp được hiển thị/tính mức ưu tiên (0 = Mass, 1 = Calc).
    conf: ngưỡng hiển thị (CONF_REPORT); priority_high: ngưỡng ưu tiên CAO (luôn >= conf)."""
    import time
    t0 = time.time()
    conf = cfg["conf_report"] if conf is None else conf
    ph = max(conf, cfg["priority_high"] if priority_high is None else priority_high)
    names = {int(k): v for k, v in cfg["class_names"].items()}
    H, W = arr.shape
    cr = cfg["crop"]
    x0, y0, x1, y1 = breast_bbox(arr, cr["margin"], cr["otsu_clamp"]) if cr["enabled"] else (0, 0, W, H)
    crop_rgb = cv2.cvtColor(arr[y0:y1, x0:x1], cv2.COLOR_GRAY2RGB)
    dets = []
    for c, s, b in sorted(raw_predict(crop_rgb, min(conf, 0.1)), key=lambda t: -t[1]):
        if s < conf or c not in classes:
            continue
        box = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]            # về toạ độ ảnh gốc
        roi = roi_window(box, W, H, cfg["roi"]["margin"], cfg["roi"]["min_size"])
        dets.append(Detection(c, names[c], s, box, list(roi)))
    top = max([d.score for d in dets], default=0.0)
    priority = "CAO" if top >= ph else ("TRUNG BÌNH" if top >= conf else "THƯỜNG")
    return Result(dets, priority, top, (x0, y0, x1, y1), time.time() - t0)


def result_to_dict(res: Result, image_name: str, profile: str, conf: float, size,
                   priority_high: float | None = None, patient: dict | None = None) -> dict:
    return {"patient": patient or {}, "image": image_name, "size_wh": list(size), "profile": profile, "conf": conf,
            "priority_high": priority_high,
            "priority": res.priority, "top_score": round(res.top_score, 4),
            "elapsed_s": round(res.elapsed_s, 2), "crop_box": list(res.crop_box),
            "detections": [{"class": d.cls_name, "score": round(d.score, 4),
                            "box_xyxy": [round(v, 1) for v in d.box], "roi_xyxy": d.roi_box} for d in res.detections],
            "disclaimer": "Chỉ dùng cho nghiên cứu, không dùng để chẩn đoán."}


# ------------------------- vẽ kết quả -------------------------
COLORS = {0: (255, 80, 80), 1: (80, 200, 255)}      # RGB: Mass đỏ, Calc xanh


def _draw_boxes(img_rgb: np.ndarray, items, show_boxes: bool = True, crop_box=None, show_crop: bool = False) -> np.ndarray:
    """Vẽ khung cắt vùng vú và khung tổn thương lên ảnh RGB. items: [(cls_id, cls_name, score, box_xyxy)]."""
    line = max(2, int(round(max(img_rgb.shape[:2]) / 500)))
    fs = max(0.6, max(img_rgb.shape[:2]) / 1800)
    if show_crop and crop_box is not None:
        x0, y0, x1, y1 = map(int, crop_box)
        cv2.rectangle(img_rgb, (x0, y0), (x1, y1), (120, 255, 120), line)
    if not show_boxes:
        return img_rgb
    for cls_id, cls_name, score, box in items:
        x1, y1, x2, y2 = map(int, box)
        col = COLORS.get(cls_id, (255, 255, 0))
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), col, line)
        label = f"{cls_name.split()[0]} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        top = max(0, y1 - th - 10)
        cv2.rectangle(img_rgb, (x1, top), (x1 + tw + 8, top + th + 10), col, -1)
        cv2.putText(img_rgb, label, (x1 + 4, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 2, cv2.LINE_AA)
    return img_rgb


def draw_result(arr: np.ndarray, res: Result, show_crop: bool = False, show_boxes: bool = True) -> np.ndarray:
    img = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB) if arr.ndim == 2 else arr.copy()
    items = [(d.cls_id, d.cls_name, d.score, d.box) for d in res.detections]
    return _draw_boxes(img, items, show_boxes=show_boxes, crop_box=res.crop_box, show_crop=show_crop)


def draw_detections_on_gray(arr: np.ndarray, detections: list[dict], orig_size: tuple[int, int] | None = None,
                            show_boxes: bool = True, crop_box=None, show_crop: bool = False) -> np.ndarray:
    """Vẽ danh sách detection dạng dict (từ DB/JSON) lên ảnh xám, tự co tỷ lệ nếu ảnh đã resize."""
    H, W = arr.shape[:2]
    sx = (W / orig_size[0]) if orig_size and orig_size[0] else 1.0
    sy = (H / orig_size[1]) if orig_size and orig_size[1] else 1.0
    img = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB) if arr.ndim == 2 else arr.copy()
    items = []
    for d in detections or []:
        cname = str(d.get("class", ""))
        cid = 0 if cname.lower().startswith("mass") else 1
        bx = d.get("box_xyxy") or [0, 0, 0, 0]
        scaled = [bx[0] * sx, bx[1] * sy, bx[2] * sx, bx[3] * sy]
        items.append((cid, cname, float(d.get("score", 0.0)), scaled))
    sc_crop = None
    if crop_box is not None:
        sc_crop = [crop_box[0] * sx, crop_box[1] * sy, crop_box[2] * sx, crop_box[3] * sy]
    return _draw_boxes(img, items, show_boxes=show_boxes, crop_box=sc_crop, show_crop=show_crop)


def crop_rois(arr: np.ndarray, res: Result):
    out = []
    for d in res.detections:
        rx1, ry1, rx2, ry2 = d.roi_box
        if rx2 - rx1 >= 4 and ry2 - ry1 >= 4:
            out.append((d, arr[ry1:ry2, rx1:rx2]))
    return out


def crop_roi_dicts(arr: np.ndarray, detections: list[dict], orig_size: tuple[int, int] | None = None):
    """Cắt các vùng ROI từ detection dạng dict (lưu trong DB)."""
    H, W = arr.shape[:2]
    sx = (W / orig_size[0]) if orig_size and orig_size[0] else 1.0
    sy = (H / orig_size[1]) if orig_size and orig_size[1] else 1.0
    out = []
    for d in detections or []:
        r = d.get("roi_xyxy") or d.get("box_xyxy")
        if not r or len(r) < 4:
            continue
        rx1, ry1 = max(0, int(r[0] * sx)), max(0, int(r[1] * sy))
        rx2, ry2 = min(W, int(r[2] * sx)), min(H, int(r[3] * sy))
        if rx2 - rx1 >= 4 and ry2 - ry1 >= 4:
            out.append((d, arr[ry1:ry2, rx1:rx2]))
    return out
