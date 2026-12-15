# Mammo AI Triage – Web App

Ứng dụng web hỗ trợ phát hiện tổn thương nhũ ảnh (`Mass`, `Suspicious Calcification`) và phân luồng ưu tiên ca khám theo mô hình **Study 4 phim (L-CC, L-MLO, R-CC, R-MLO)**.

## Chạy trên máy
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Mở http://localhost:8501 → **🔬 Phân tích ca khám** → nhập **Mã bệnh nhân / Mã ca** → tải bộ ảnh PNG/JPG.

Ứng dụng dùng mặc định mô hình **YOLO11s-HN** (`PROFILE = "yolo11s_hn"` trong `app.py`).

## Luồng phân tích & Hàng đợi ưu tiên
1. **Gán thế chụp chuẩn**: tự động nhận diện từ tên file (`L-CC`, `L-MLO`, `R-CC`, `R-MLO`) hoặc chọn/gán nhanh trực tiếp trên giao diện.
2. **Tự động phân tích lần lượt**: hỗ trợ phân tích lô ảnh, báo tiến độ và không dừng khi gặp ảnh hỏng.
3. **Soi đối xứng & Công cụ bác sĩ**:
   - Xem đối xứng 4 phim (`R-CC | L-CC`, `R-MLO | L-MLO`).
   - Bật/tắt **khung phát hiện (Box)**, **tăng tương phản CLAHE**, và **đảo màu âm bản** (cả ảnh gốc, lưới 4 phim và vùng ROI).
4. **Lưu Ca khám (Study) & Hàng đợi ưu tiên**:
   - Gom các phim của lượt chụp thành 1 Ca khám trong `data/mammo.db` (lưu kèm ảnh gốc để bật/tắt box và dùng CLAHE khi đọc lại; chống lưu trùng theo mã băm ảnh).
   - Trang **📋 Hàng đợi ưu tiên** mặc định xếp các ca **Chờ đọc / Đang đọc** có mức ưu tiên **CAO** lên đầu, hỗ trợ cập nhật trạng thái `Chờ đọc → Đang đọc → Đã đọc`.
5. **Xuất báo cáo tổng hợp**: HTML (in PDF), ZIP, CSV (có chống CSV formula injection), JSON. Báo cáo xuất ra từ trang Phân tích **không kèm họ tên và tuổi**.

## Kiểm thử
```bash
python test_db.py
python test_batch.py
python test_pipeline.py
python test_esp.py
```

## Cấu trúc
- `app.py` – giao diện Streamlit (Trang chủ, Phân tích ca khám, Hàng đợi ưu tiên)
- `auth.py` – đăng nhập PBKDF2-SHA256 từ `.streamlit/secrets.toml`
- `batch.py` – xử lý hàng loạt, tổng hợp, xuất báo cáo (không phụ thuộc Streamlit)
- `inference.py` – cắt nền Otsu, YOLO (Mass + Calc), CLAHE/âm bản, vẽ khung, ROI
- `db.py` – SQLite quản lý `studies` (Ca khám) và `cases` (từng phim), tự migrate dữ liệu cũ
- `esp_alert.py` – gửi cảnh báo HTTP tùy chọn tới ESP32
- `models/` – `model_config.json`, `profiles.json` và `weights/*.pt`
- `test_*.py`, `eval_*.py`, `benchmark_cpu.py`, `make_test_images.py` – bộ kiểm thử và đánh giá

Chỉ dùng cho nghiên cứu, không dùng chẩn đoán.
