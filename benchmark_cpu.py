"""Đo hiệu năng CPU của từng cấu hình mô hình (Bước 4 – Kiểm thử).
Chạy:  python benchmark_cpu.py thu_muc_anh_hoac_file1.png file2.png ...
       python benchmark_cpu.py test_images/ --profiles yolo11s yolo11s_hn --repeat 2
Kết quả in ra màn hình và lưu benchmark_cpu.csv (mở bằng Excel để đưa vào báo cáo)."""
import argparse, csv, platform, statistics as stt, sys, time
from pathlib import Path

from inference import MammoDetector, load_profiles, load_image_gray, run_pipeline


def rss_mb():
    """RAM tiến trình hiện tại (MB). Cần psutil (pip install psutil); không có thì trả None."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1024 ** 2
    except Exception:
        return None


def collect(paths):
    out = []
    for p in map(Path, paths):
        out += sorted(x for x in p.iterdir() if x.suffix.lower() in (".png", ".jpg", ".jpeg")) if p.is_dir() else [p]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--profiles", nargs="*", default=list(load_profiles()))
    ap.add_argument("--repeat", type=int, default=1, help="số lần chạy lại mỗi ảnh (tăng độ tin cậy)")
    a = ap.parse_args()
    files = collect(a.paths)
    if not files:
        sys.exit("Không tìm thấy ảnh PNG/JPG nào.")
    try:
        import torch
        info = f"torch {torch.__version__}, {torch.get_num_threads()} luồng CPU"
    except Exception:
        info = "không có torch"
    print(f"Máy: {platform.processor() or platform.machine()} | {platform.system()} {platform.release()} | "
          f"Python {platform.python_version()} | {info}")
    print(f"{len(files)} ảnh × {a.repeat} lần\n")
    rows = []
    for prof in a.profiles:
        t0 = time.time(); det = MammoDetector(prof, device="cpu"); det.warmup(); load = time.time() - t0
        times, n_det = [], []
        for f in files:
            try:
                arr = load_image_gray(f)
            except Exception:
                if prof == a.profiles[0]:
                    print(f"  (bỏ qua {Path(f).name}: không đọc được ảnh)")
                continue
            for _ in range(a.repeat):
                t = time.time(); res = run_pipeline(arr, det.raw_predict, det.cfg); times.append(time.time() - t)
            n_det.append(len(res.detections))
        if not times:
            sys.exit("Không có ảnh nào đọc được.")
        ts = sorted(times); ram = rss_mb()
        r = {"profile": prof, "load_s": round(load, 1), "n_runs": len(ts), "mean_s": round(stt.mean(ts), 2),
             "median_s": round(stt.median(ts), 2), "p90_s": round(ts[int(0.9 * (len(ts) - 1))], 2),
             "max_s": round(ts[-1], 2), "avg_detections": round(stt.mean(n_det), 2),
             "ram_mb": round(ram) if ram else "n/a"}
        rows.append(r)
        print(f"{prof:11s} nạp {r['load_s']}s | TB {r['mean_s']}s | trung vị {r['median_s']}s | p90 {r['p90_s']}s | "
              f"chậm nhất {r['max_s']}s | RAM {r['ram_mb']} MB")
    with open("benchmark_cpu.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\nĐã lưu benchmark_cpu.csv")


if __name__ == "__main__":
    main()
