"""Bước 4 – Bảng B: đối chiếu kết quả app (JSON xuất từ app) với nhãn bác sĩ (VinDr-Mammo, toạ độ resized_*).
Chạy: python eval_labels.py vindr_detection_v1_folds.csv default.json yolo11s.json yolo11s_hn.json
Tên mô hình lấy từ trường model.profile trong JSON. Lớp: Mass(0), Suspicious Calcification(1).
Khớp theo lớp, ghép tham lam theo điểm giảm dần; ngưỡng IoU 0.5 (chặt) và 0.1 (lỏng, hợp với bài toán sàng lọc)."""
import sys, json
import numpy as np, pandas as pd

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0.0

def load_gt(csv, ids, W=912, H=1520):
    g = pd.read_csv(csv, low_memory=False)
    g["id"] = g.image_id.str.replace(".png", "", regex=False)
    g = g[g.id.isin(ids)]
    gt = {i: [] for i in ids}
    for _, r in g.iterrows():
        for cls, col in ((0, "Mass"), (1, "Suspicious_Calcification")):
            if r[col] == 1 and not np.isnan(r.resized_xmin):
                b = [max(0, r.resized_xmin), max(0, r.resized_ymin), min(W, r.resized_xmax), min(H, r.resized_ymax)]
                gt[r.id].append((cls, b))
    return gt

def match(dets, gts, thr):
    """dets: [(cls, score, box)], gts: [(cls, box)] -> tp, fp, fn"""
    used, tp = set(), 0
    for cls, sc, b in sorted(dets, key=lambda d: -d[1]):
        best, bj = 0, None
        for j, (gc, gb) in enumerate(gts):
            if gc == cls and j not in used and iou(b, gb) > best:
                best, bj = iou(b, gb), j
        if bj is not None and best >= thr:
            used.add(bj); tp += 1
    return tp, len(dets) - tp, len(gts) - tp

def main(csv, *jsons):
    runs = {}
    for f in jsons:
        j = json.load(open(f, encoding="utf-8")); runs[j["model"]["profile"]] = {i["image"].replace(".png", ""): i for i in j["images"]}
    ids = list(next(iter(runs.values())))
    gt = load_gt(csv, ids)
    pos = [i for i in ids if gt[i]]
    print(f"{len(ids)} ảnh · {len(pos)} ảnh có Mass/Calc theo bác sĩ · {len(ids)-len(pos)} ảnh không có (gồm ảnh chỉ có Asymmetry/Distortion…)")
    print(f"Số khung nhãn: Mass {sum(c==0 for i in ids for c,_ in gt[i])}, Calc {sum(c==1 for i in ids for c,_ in gt[i])}\n")
    for name, run in runs.items():
        print(f"=== {name}")
        for thr in (0.5, 0.1):
            T = {0: [0, 0, 0], 1: [0, 0, 0]}
            for i in ids:
                dets = [(0 if d["class"] == "Mass" else 1, d["score"], d["box_xyxy"]) for d in run[i]["detections"]]
                for c in (0, 1):
                    tp, fp, fn = match([d for d in dets if d[0] == c], [g for g in gt[i] if g[0] == c], thr)
                    T[c][0] += tp; T[c][1] += fp; T[c][2] += fn
            tp = sum(v[0] for v in T.values()); fp = sum(v[1] for v in T.values()); fn = sum(v[2] for v in T.values())
            r = lambda a, b: f"{a/(a+b):.2f}" if a + b else "–"
            print(f"IoU≥{thr}: TP {tp} · FP {fp} · FN {fn} | recall {r(tp,fn)} · precision {r(tp,fp)} | Mass TP/FP/FN {T[0]} · Calc {T[1]}")
        flag = {i: len(run[i]["detections"]) > 0 for i in ids}
        tpi = sum(flag[i] and bool(gt[i]) for i in ids); fni = sum((not flag[i]) and bool(gt[i]) for i in ids)
        fpi = sum(flag[i] and not gt[i] for i in ids); tni = sum((not flag[i]) and not gt[i] for i in ids)
        print(f"Mức ảnh: nhạy {tpi}/{tpi+fni} · đặc hiệu {tni}/{tni+fpi} · ảnh báo giả {fpi}/{len(ids)-len(pos)} · ảnh bỏ sót {fni}/{len(pos)}")
        cao = [i for i in ids if run[i]["priority"] == "CAO"]
        print(f"CAO: {len(cao)} ảnh, trong đó có tổn thương thật {sum(bool(gt[i]) for i in cao)}")
        print(f"FP/ảnh không tổn thương (khung, IoU bất kỳ): {sum(len(run[i]['detections']) for i in ids if not gt[i])/max(1,len(ids)-len(pos)):.2f}\n")
    print("Chi tiết từng ảnh: GT | " + " | ".join(runs))
    for k, i in enumerate(ids, 1):
        g = "".join("M" if c == 0 else "C" for c, _ in gt[i]) or "–"
        print(f"{k:2d} {i[:6]} GT[{g:5s}]", *[f"{n[:5]}:{run[i]['priority'][:3]}({','.join(d['class'][:1]+format(d['score'],'.2f')[1:] for d in run[i]['detections'])})" for n, run in runs.items()])

if __name__ == "__main__":
    main(*sys.argv[1:])
