# Bước 4 – Kiểm thử (checklist ghi kết quả)

Ghi lại số liệu vào các bảng dưới đây để đưa vào báo cáo Capstone (Bước 6).

**Thông tin môi trường** (điền 1 lần): CPU ………… · RAM ………… · Hệ điều hành ………… · Python ………… · streamlit ………… · ultralytics …………

## A. Test tự động
```bash
python test_db.py          # kỳ vọng: DB TESTS PASSED
python test_batch.py       # kỳ vọng: BATCH TESTS PASSED
python test_pipeline.py    # kỳ vọng: ALL TESTS PASSED (cần file .pt trong models/weights/)
```
| Test | Đạt / Không | Ghi chú |
|---|---|---|
| test_db.py | | |
| test_batch.py | | |
| test_pipeline.py | | |

## B. Kiểm tra kết quả trên ảnh thật
Chọn khoảng 20–30 ảnh từ tập **test** (có Mass, có Calc, không có tổn thương). Tải vào app, ghi từng ảnh:

| Ảnh | Nhãn thật | App phát hiện (lớp, điểm) | Khung đúng vị trí? | TP / FN / FP |
|---|---|---|---|---|
| | | | | |

Tổng hợp: TP …… · FN …… · FP …… · báo động giả trên ảnh không tổn thương: …… / ……  ảnh = ……/ảnh.
Có thể chấm tự động bằng `python eval_images.py --images <thư mục ảnh> --labels <thư mục nhãn YOLO> --save-vis` (xem hướng dẫn trong README).
Lưu ý: app lọc theo ngưỡng (mặc định 0.25) nên không so trực tiếp với AP@0.50 trong `profiles.json`.

Kiểm tra bổ sung:
| Việc | Kỳ vọng | Đạt? |
|---|---|---|
| Chạy cùng 1 ảnh 2 lần | Kết quả giống nhau | |
| Khung vẽ đúng vị trí trên ảnh gốc (không lệch do bước cắt nền) | Khung trùng vùng tổn thương | |
| Tăng ngưỡng hiển thị 0.25 → 0.40 | Số khung giảm hoặc bằng | |
| So 3 mô hình trên cùng bộ ảnh | Ghi số TP/FP của từng mô hình | |
| Lô 5–10 ảnh | Xử lý lần lượt, trạng thái đúng, bảng tổng hợp đúng | |
| Mức ưu tiên chung của ca | Bằng mức cao nhất trong các ảnh | |
| Sắp xếp theo thời gian khám (ảnh và ca đã lưu) | Đúng thứ tự cũ→mới / mới→cũ | |
| Xuất HTML, ZIP, CSV, JSON | Mở được; CSV mở bằng Excel không lỗi tiếng Việt | |
| Lưu vào danh sách ca, bấm lưu lần 2 | Không lưu trùng | |

## C. Hiệu năng CPU
```bash
python benchmark_cpu.py duong_dan_thu_muc_anh_test --repeat 2
# RAM chính xác hơn khi đo riêng từng mô hình (cần: pip install psutil):
python benchmark_cpu.py duong_dan_thu_muc_anh_test --profiles yolo11s
```
Kết quả được lưu `benchmark_cpu.csv`. (Khi chạy nhiều mô hình trong một lần, cột RAM là mức tích luỹ nên chỉ mang tính tham khảo.)

| Mô hình | Nạp (s) | TB (s/ảnh) | Trung vị | p90 | Chậm nhất | RAM (MB) |
|---|---|---|---|---|---|---|
| default | | | | | | |
| yolo11s | | | | | | |
| yolo11s_hn | | | | | | |

Đo thêm: thời gian cả lô 5 / 10 / 20 ảnh trên app ………; RAM đỉnh (Task Manager) ………; thời gian trên Streamlit Cloud (sau khi deploy) ……….
Mục tiêu tự đặt (ví dụ: ≤ ……… s/ảnh): Đạt / Không đạt.

## D. Xử lý lỗi
Tạo bộ ảnh thử: `python make_test_images.py` (ra thư mục `test_images/`), tải cả thư mục vào app.

| Tình huống | Kỳ vọng | Kết quả thực tế | Đạt? |
|---|---|---|---|
| Chưa nhập Mã bệnh nhân | Nút Phân tích bị khóa, có cảnh báo | | |
| `05_gia_anh_thuc_ra_la_txt.png`, `10_file_rong.png` | Báo "Không đọc được ảnh"; các ảnh khác vẫn chạy | | |
| `04_qua_nho_128px.png` | Cảnh báo ảnh nhỏ (<256 px), vẫn chạy | | |
| `02_toan_den.png`, `03_toan_trang.png` | Không treo, không lỗi | | |
| `06_16bit.png`, `07_rgba.png`, `08_rgb.jpg` | Đọc và phân tích được | | |
| `09_rat_lon_6000x4500.png` | Chạy được; ghi thời gian + RAM | | |
| Tải ảnh trùng nhau | Tự bỏ ảnh trùng, có thông báo | | |
| Tạm đổi tên 1 file `.pt` | Hiện "Thiếu file trọng số…", app không sập | | |
| Bỏ chọn hết "Lớp hiển thị" | Có cảnh báo | | |
| Đổi mô hình/ngưỡng sau khi chạy | Ảnh chuyển "Cần phân tích lại" | | |
| Xóa `data/mammo.db` | Tự tạo lại | | |
| File > 50 MB | Bị từ chối (giới hạn `maxUploadSize`) | | |

## E. Lỗi phát hiện và cách xử lý
| # | Mô tả lỗi | Cách tái hiện | Đã sửa? |
|---|---|---|---|
| | | | |

## F. Kết luận
- Mô hình mặc định đề xuất cho bản public: ………… (lý do: …………)
- Giới hạn đã biết: …………
- Việc cần làm trước khi sang Bước 5 (deploy): …………
