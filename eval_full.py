"""Bước 4 – đánh giá TOÀN BỘ tập test (không qua giao diện), dùng đúng pipeline của app.
Chạy:  python eval_full.py vindr_detection_v1_folds.csv thu_muc_anh_912x1520 --profiles default yolo11s yolo11s_hn
Tuỳ chọn: --split test (mặc định) · --conf 0.25 · --priority-high 0.5 · --limit 0 (0 = tất cả ảnh có file)
Đầu ra: in bảng + lưu eval_full_summary.csv, eval_full_per_image.csv.
Ảnh phải là bản resize 912x1520 (cùng hệ toạ độ cột resized_* của CSV), tên file = image_id.png."""
import argparse, csv, math, sys
from pathlib import Path

import numpy as np
import pandas as pd

from eval_labels import load_gt, match
from inference import MammoDetector, load_image_gray, load_profiles, run_pipeline

W, H = 912, 1520


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("images")
    ap.add_argument("--profiles", nargs="+", default=["default", "yolo11s", "yolo11s_hn"])
    ap.add_argument("--split", default="test"); ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--priority-high", type=float, default=0.5); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_csv(a.csv, low_memory=False)
    df["id"] = df.image_id.str.replace(".png", "", regex=False)
    ids = sorted(set(df[df.split == a.split].id))
    folder = Path(a.images)
    ids = [i for i in ids if (folder / f"{i}.png").exists()]
    if a.limit:
        ids = ids[: a.limit]
    if not ids:
        sys.exit(f"Không thấy ảnh nào của split='{a.split}' trong {folder} (tên file phải là <image_id>.png)")
    gt = load_gt(a.csv, ids, W, H)
    n_pos = sum(bool(gt[i]) for i in ids)
    print(f"{len(ids)} ảnh split={a.split} · {n_pos} có Mass/Calc · {len(ids) - n_pos} không có\n")

    cfg_base = None
    summary, per_image = [], []
    for prof in a.profiles:
        det = MammoDetector(prof, device="cpu"); det.warmup()
        cfg = det.cfg
        T = {t: {0: [0, 0, 0], 1: [0, 0, 0]} for t in (0.5, 0.1)}
        tpi = fni = fpi = tni = 0; nbox_neg = 0; cao = cao_true = 0
        for k, i in enumerate(ids, 1):
            arr = load_image_gray(folder / f"{i}.png")
            if arr.shape != (H, W):
                sys.exit(f"{i}.png có kích thước {arr.shape[::-1]}, cần {W}x{H}")
            res = run_pipeline(arr, det.raw_predict, cfg, conf=a.conf, priority_high=a.priority_high)
            dets = [(d.cls_id, d.score, d.box) for d in res.detections]
            for t in T:
                for c in (0, 1):
                    tp, fp, fn = match([d for d in dets if d[0] == c], [g for g in gt[i] if g[0] == c], t)
                    T[t][c][0] += tp; T[t][c][1] += fp; T[t][c][2] += fn
            flag, pos = bool(dets), bool(gt[i])
            tpi += flag and pos; fni += (not flag) and pos; fpi += flag and not pos; tni += (not flag) and not pos
            nbox_neg += len(dets) if not pos else 0
            if res.priority == "CAO":
                cao += 1; cao_true += pos
            per_image.append({"profile": prof, "image": i, "gt_lesions": len(gt[i]), "priority": res.priority,
                              "top_score": round(res.top_score, 3), "n_det": len(dets)})
            if k % 50 == 0:
                print(f"  [{prof}] {k}/{len(ids)}")
        row = {"profile": prof, "n_images": len(ids), "n_pos_images": n_pos}
        for t in T:
            tp = sum(v[0] for v in T[t].values()); fp = sum(v[1] for v in T[t].values()); fn = sum(v[2] for v in T[t].values())
            row[f"TP@{t}"], row[f"FP@{t}"], row[f"FN@{t}"] = tp, fp, fn
            row[f"recall@{t}"] = round(tp / (tp + fn), 3) if tp + fn else ""
            row[f"precision@{t}"] = round(tp / (tp + fp), 3) if tp + fp else ""
        lo, hi = wilson(tpi, tpi + fni)
        row.update({"img_sens": f"{tpi}/{tpi + fni}", "img_sens_CI95": f"{lo:.2f}-{hi:.2f}",
                    "img_false_alarm": f"{fpi}/{fpi + tni}", "box_per_neg_img": round(nbox_neg / max(1, fpi + tni), 3),
                    "CAO": cao, "CAO_true": cao_true})
        summary.append(row)
        print(f"== {prof}: " + " · ".join(f"{k}={v}" for k, v in row.items() if k not in ("profile",)) + "\n")

    with open("eval_full_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    with open("eval_full_per_image.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0])); w.writeheader(); w.writerows(per_image)
    print("Đã lưu eval_full_summary.csv, eval_full_per_image.csv")


if __name__ == "__main__":
    main()
