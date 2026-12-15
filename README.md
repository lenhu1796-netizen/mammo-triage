# Mammo AI Triage – Web App (Giai đoạn 5: phân tích hàng loạt + sắp theo thời gian khám)

## Chạy trên máy
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Mở http://localhost:8501 → **Phân tích ảnh** → nhập Mã bệnh nhân → tải **một hoặc nhiều** ảnh PNG/JPG.

Ứng dụng dùng cố định 1 mô hình **YOLO11s-HN** (đổi `PROFILE` đầu `app.py` nếu muốn mô hình khác); giao diện không còn ô chọn mô hình.

**Cảnh báo ESP32:** nhập địa chỉ ESP32 ở thanh bên; app tự gửi mức ưu tiên chung của ca sau mỗi lượt phân tích, hoặc bấm *Gửi cảnh báo tới ESP32*. Token đặt bằng biến môi trường `MAMMO_ESP_TOKEN` (trùng `TOKEN` trong file `.ino`).

## Luồng phân tích nhiều ảnh
1. **Danh sách ảnh đã tải**: bảng gồm ảnh xem trước, tên, kích thước, dung lượng, trạng thái và kết quả tóm tắt.
2. **Tự động phân tích lần lượt**: ảnh mới tải lên được xử lý từng ảnh một (có thể tắt bằng ô *Tự động phân tích...*, khi đó bấm **🚀 Phân tích**).
   Ảnh đã có kết quả không bị chạy lại; đổi mô hình/ngưỡng/lớp thì ảnh cũ chuyển sang *⚠️ Cần phân tích lại*.
3. **Trạng thái xử lý**: ⏳ Chờ → 🔄 Đang xử lý → ✅ Hoàn tất / ❌ Lỗi, kèm thanh tiến độ. Ảnh lỗi/hỏng không làm dừng cả lô.
4. **Tổng hợp kết quả**: mức ưu tiên chung của ca (cao nhất trong các ảnh), số ảnh theo từng mức, tổng số tổn thương (Mass/Calc), bảng từng ảnh (ưu tiên cao lên đầu) và xem chi tiết từng ảnh (khung phát hiện, ROI).
5. **Xuất báo cáo tổng hợp**:
   - Báo cáo xuất ra **không kèm họ tên và tuổi**.
   - **HTML** (báo cáo đọc/in được; in ra PDF bằng Ctrl+P), **ZIP** (HTML + JSON + 2 CSV + ảnh kết quả), **CSV tổng hợp**, **CSV tổn thương**, **JSON**.
   - Hoặc **lưu từng ảnh vào danh sách ca** (SQLite), không lưu trùng.

## Thời gian khám và sắp xếp
- **Thời gian khám** = thời điểm ảnh được phân tích trong app; được lưu cùng ca khi bấm *Lưu vào danh sách* (ca cũ chưa có thì dùng thời điểm lưu).
- Danh sách ảnh đã tải: sắp theo thời gian khám (cũ → mới, mới → cũ) hoặc theo thứ tự tải lên; ảnh chưa phân tích xếp cuối.
- Danh sách ca đã lưu: sắp theo thời gian khám (mới nhất trước – mặc định, hoặc cũ nhất trước) hoặc theo mức ưu tiên.
- Bảng tổng hợp và CSV báo cáo có thêm cột *Thời gian khám*.

## Cấu trúc
- `app.py` – giao diện Streamlit (trang chủ, phân tích nhiều ảnh, danh sách ca)
- `batch.py` – phân tích hàng loạt, tổng hợp, xuất báo cáo (không phụ thuộc Streamlit)
- `inference.py` – cắt nền, YOLO (Mass + Calc), ROI, mức ưu tiên, vẽ box
- `db.py` – lưu danh sách ca bằng SQLite
- `esp_alert.py` – gửi cảnh báo tới ESP32
- `models/` – `model_config.json`, `profiles.json` và `weights/*.pt`

Chỉ dùng cho nghiên cứu, không dùng chẩn đoán.

## Đăng nhập

App yêu cầu đăng nhập (`auth.py`). Tài khoản nằm trong Secrets, mật khẩu được băm PBKDF2, không lưu mật khẩu thật.

1. Tạo chuỗi băm: `python make_password_hash.py`
2. Dán vào Secrets (local: `.streamlit/secrets.toml`; Streamlit Cloud: Settings > Secrets):
   ```toml
   [users]
   bacsi1 = "pbkdf2_sha256$200000$...$..."
   ```
3. Không đưa `secrets.toml` lên GitHub (đã có trong `.gitignore`). Mẫu: `secrets.toml.example`.
