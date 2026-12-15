"""Chấm TP/FP/FN trên tập ảnh thật có nhãn YOLO (Bước 4.3 – Kiểm tra kết quả trên ảnh thật).
Chạy đúng pipeline của app (cắt nền -> YOLO -> lọc ngưỡng) và so với nhãn.

Dùng:  python eval_images.py --images duong_dan/images --labels duong_dan/labels
       python eval_images.py --images ... --labels ... --profiles yolo11s yolo11s_hn --conf 0.25 --iou 0.5 --save-vis

Nhãn: file .txt cùng tên ảnh, mỗi dòng "class cx cy w h" (chuẩn hoá 0-1, theo ảnh đang đưa vào app);
class 0 = Mass, 1 = Suspicious Calcification. Ảnh không có file .txt (hoặc file rỗng) = ảnh không tổn thương.
Kết quả: eval_per_image_<mô hình>.csv, eval_summary.csv và (nếu --save-vis) ảnh eval_vis/<mô hình>/ (xanh lá = nhãn thật)."""
import argparse, csv, sys
from pathlib import Path

import cv2

from inference import MammoDetector, load_profiles, load_image_gray, run_pipeline, draw_result

CLASSES = {0: "Mass", 1: "Calc"}


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def read_gt(path: Path, W: int, H: int):
    gts = []
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            p = ln.split()
            if len(p) >= 5:
                c, cx, cy, w, h = int(float(p[0])), *map(float, p[1:5])
                gts.append((c, [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
    return gts


def match(dets, gts, thr):
    """Ghép tham lam theo điểm giảm dần, cùng lớp, IoU >= thr, mỗi nhãn chỉ ghép 1 lần. Trả (TP, FP, FN) theo lớp."""
    used, out = set(), {c: [0, 0, 0] for c in CLASSES}
    for d in sorted(dets, key=lambda d: -d.score):
        best, bi = 0.0, None
        for i, (c, box) in enumerate(gts):
            if i in used or c != d.cls_id:
                continue
            v = iou(d.box, box)
            if v > best:
                best, bi = v, i
        if bi is not None and best >= thr:
            used.add(bi); out[d.cls_id][0] += 1
        else:
            out[d.cls_id][1] += 1
    for i, (c, _b) in enumerate(gts):
        if i not in used and c in out:
            out[c][2] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--profiles", nargs="*", default=list(load_profiles()))
    ap.add_argument("--conf", type=float, default=0.25, help="ngưỡng hiển thị, như thanh bên của app")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU tối thiểu để tính là phát hiện đúng")
    ap.add_argument("--save-vis", action="store_true")
    a = ap.parse_args()
    imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not imgs:
        sys.exit("Không thấy ảnh PNG/JPG trong thư mục --images.")
    labels = Path(a.labels)
    n_lab = sum((labels / f"{p.stem}.txt").exists() for p in imgs)
    print(f"{len(imgs)} ảnh, {n_lab} ảnh có file nhãn (ảnh còn lại coi là không tổn thương). conf={a.conf}, IoU>={a.iou}\n")
    if n_lab == 0:
        sys.exit("Không tìm thấy file nhãn nào khớp tên ảnh – kiểm tra lại đường dẫn --labels.")
    summary = []
    for prof in a.profiles:
        det = MammoDetector(prof, device="cpu"); det.warmup()
        rows = []; tot = {c: [0, 0, 0] for c in CLASSES}
        pos_hit = pos = neg = neg_fp_imgs = neg_fp = 0
        if a.save_vis:
            (Path("eval_vis") / prof).mkdir(parents=True, exist_ok=True)
        for p in imgs:
            arr = load_image_gray(p); H, W = arr.shape
            gts = read_gt(labels / f"{p.stem}.txt", W, H)
            res = run_pipeline(arr, det.raw_predict, det.cfg, a.conf)
            m = match(res.detections, gts, a.iou)
            tp = sum(v[0] for v in m.values()); fp = sum(v[1] for v in m.values()); fn = sum(v[2] for v in m.values())
            for c in CLASSES:
                for k in range(3):
                    tot[c][k] += m[c][k]
            if gts:
                pos += 1; pos_hit += tp > 0
            else:
                neg += 1; neg_fp += fp; neg_fp_imgs += fp > 0
            rows.append({"image": p.name, "gt_mass": sum(c == 0 for c, _ in gts), "gt_calc": sum(c == 1 for c, _ in gts),
                         "TP": tp, "FP": fp, "FN": fn, "priority": res.priority, "top_score": round(res.top_score, 3),
                         "TP_mass": m[0][0], "FP_mass": m[0][1], "FN_mass": m[0][2],
                         "TP_calc": m[1][0], "FP_calc": m[1][1], "FN_calc": m[1][2]})
            if a.save_vis:
                v = draw_result(arr, res)
                for c, b in gts:
                    cv2.rectangle(v, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 255, 0), max(2, max(H, W) // 400))
                cv2.imwrite(str(Path("eval_vis") / prof / f"{p.stem}.jpg"), cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
        with open(f"eval_per_image_{prof}.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"=== {prof} ===")
        for c, n in CLASSES.items():
            tp, fp, fn = tot[c]
            pr = tp / (tp + fp) if tp + fp else float("nan"); rc = tp / (tp + fn) if tp + fn else float("nan")
            print(f"  {n:5s} TP {tp:3d} FP {fp:3d} FN {fn:3d} | precision {pr:.2f} | recall {rc:.2f}")
            summary.append({"profile": prof, "class": n, "TP": tp, "FP": fp, "FN": fn,
                            "precision": "" if pr != pr else round(pr, 3), "recall": "" if rc != rc else round(rc, 3)})
        tp, fp, fn = (sum(tot[c][k] for c in CLASSES) for k in range(3))
        print(f"  Tổng  TP {tp:3d} FP {fp:3d} FN {fn:3d}")
        print(f"  Ảnh có tổn thương: phát hiện đúng ≥1 khung ở {pos_hit}/{pos} ảnh")
        print(f"  Ảnh không tổn thương: {neg_fp_imgs}/{neg} ảnh có báo động giả; {neg_fp / neg if neg else 0:.2f} khung giả/ảnh\n")
        summary.append({"profile": prof, "class": "ALL", "TP": tp, "FP": fp, "FN": fn,
                        "precision": round(tp / (tp + fp), 3) if tp + fp else "", "recall": round(tp / (tp + fn), 3) if tp + fn else "",
                        "pos_images_hit": f"{pos_hit}/{pos}", "neg_images_with_fp": f"{neg_fp_imgs}/{neg}",
                        "fp_per_neg_image": round(neg_fp / neg, 3) if neg else ""})
    cols = ["profile", "class", "TP", "FP", "FN", "precision", "recall", "pos_images_hit", "neg_images_with_fp", "fp_per_neg_image"]
    with open("eval_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", restval=""); w.writeheader(); w.writerows(summary)
    print("Đã lưu eval_summary.csv và eval_per_image_<mô hình>.csv")


if __name__ == "__main__":
    main()
