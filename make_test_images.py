"""Tạo bộ ảnh thử lỗi/ngoại lệ vào thư mục test_images/ (Bước 4 – Kiểm thử xử lý lỗi).
Chạy:  python make_test_images.py
Sau đó tải cả thư mục test_images/ vào app và đối chiếu kết quả mong đợi trong docs/KIEM_THU.md."""
from pathlib import Path
import cv2, numpy as np
from PIL import Image

out = Path("test_images"); out.mkdir(exist_ok=True)


def breast(h=1600, w=1200, level=140):
    img = np.zeros((h, w), np.uint8)
    cv2.ellipse(img, (w // 3, h // 2), (int(w * 0.29), int(h * 0.38)), 0, 0, 360, level, -1)
    img = cv2.GaussianBlur(img, (0, 0), 5)
    img[img > 0] = np.clip(img[img > 0], 12, 255)
    return img


cv2.imwrite(str(out / "01_binh_thuong_gia_lap.png"), breast())
cv2.imwrite(str(out / "02_toan_den.png"), np.zeros((1600, 1200), np.uint8))
cv2.imwrite(str(out / "03_toan_trang.png"), np.full((1600, 1200), 255, np.uint8))
cv2.imwrite(str(out / "04_qua_nho_128px.png"), breast(128, 96))
(out / "05_gia_anh_thuc_ra_la_txt.png").write_bytes("day khong phai la anh".encode())
cv2.imwrite(str(out / "06_16bit.png"), (breast().astype(np.uint16) * 257))
Image.fromarray(np.dstack([breast()] * 3 + [np.full((1600, 1200), 255, np.uint8)]), "RGBA").save(out / "07_rgba.png")
Image.fromarray(np.dstack([breast()] * 3), "RGB").save(out / "08_rgb.jpg", quality=90)
cv2.imwrite(str(out / "09_rat_lon_6000x4500.png"), breast(6000, 4500))
(out / "10_file_rong.png").write_bytes(b"")
print("Đã tạo", len(list(out.iterdir())), "file trong", out)
