# Kết quả Bước 4 – Kiểm thử (đã điền)

Môi trường chạy kiểm thử tự động: Intel Xeon 2.3 GHz, 1 vCPU, 4 GB RAM · Linux · Python 3.12.3 · numpy 2.5 · opencv 5.0 · **không có torch/ultralytics và không có file `.pt`** (YOLO được giả lập như `test_pipeline.py` đã thiết kế).

> **Phạm vi:** phần dưới đánh dấu ✅ là đã chạy thật trong môi trường này (logic, xử lý lỗi, xuất báo cáo). Phần đánh dấu ⏳ **cần chạy trên máy của bạn** vì cần trọng số thật, ảnh test thật hoặc giao diện Streamlit. Không có số liệu TP/FN/FP hay thời gian CPU nào được bịa ra.

## A. Test tự động
| Test | Kết quả | Ghi chú |
|---|---|---|
| test_db.py | ✅ Đạt | DB TESTS PASSED |
| test_batch.py | ✅ Đạt | BATCH TESTS PASSED + test mới chống CSV injection |
| test_pipeline.py | ✅ Đạt (với `.pt` rỗng) | Gói zip không chứa `models/weights/`, nên test này báo `FileNotFoundError` nếu chưa chép 3 file `.pt` vào. Khi có file thật sẽ chạy bình thường. |

## B. Kiểm tra kết quả trên ảnh thật  ⏳
Cần 20–30 ảnh từ tập test + 3 file `.pt`; chưa thể làm ở đây. Đã kiểm tra phần logic quanh nó:

| Việc | Kết quả |
|---|---|
| Chạy cùng 1 ảnh 2 lần cho kết quả giống nhau | ✅ Đạt |
| Khung về đúng toạ độ ảnh gốc (cộng offset `crop_box`) | ✅ Đạt (crop_box (24,156,777,1445) → box = box_crop + offset) |
| Tăng ngưỡng 0.25 → 0.40 | ✅ Số khung giảm (2 → 1) |
| Mức ưu tiên chung = mức cao nhất trong các ảnh | ✅ Đạt (test_batch) |
| Sắp xếp theo thời gian khám (ảnh, ca đã lưu) | ✅ Đạt (test_batch, test_db) |
| Xuất HTML/ZIP/CSV/JSON; CSV có BOM UTF-8 cho Excel | ✅ Đạt; HTML escape đúng (`<script>` trong tên file) |
| Lưu ca lần 2 không trùng | ✅ Logic đạt (test_batch); ⏳ bấm thử trên giao diện |
| So 3 mô hình, lô 5–10 ảnh trên giao diện | ⏳ |

### Kết quả chạy lô 30 ảnh `ANH_TEST` trên giao diện (profile `default`, ngưỡng 0.25 / ưu tiên CAO 0.5)
Nguồn: `baocao_06_2026-12-07.json` và file CSV xuất từ app.

| Chỉ số | Kết quả |
|---|---|
| Ảnh hoàn tất / lỗi | 30 / 0 |
| Mức ưu tiên | CAO 8 · TRUNG BÌNH 6 · THƯỜNG 16 |
| Tổn thương phát hiện | 18 (9 Mass, 9 Calc); 14/30 ảnh có ít nhất 1 khung |
| Mức ưu tiên chung của ca | CAO = mức cao nhất trong các ảnh ✅ |
| Tổng khớp (8+6+16 = 30; 9+9 = 18) | ✅ |
| Sắp xếp bảng: ưu tiên cao lên đầu, điểm giảm dần | ✅ |
| Thời gian khám tăng dần theo thứ tự xử lý (17:38:18 → 17:38:29) | ✅ |
| Cả lô 30 ảnh trên app | ≈ 11 s (≈ 0.34 s/ảnh trong app, cao hơn benchmark 0.29 s do chạy cùng Streamlit) |
| Khung nằm trong ảnh | ✅ 0 khung vượt biên |
| Xuất CSV, JSON | ✅ mở và đọc được |

### So sánh `default` và `yolo11s` trên cùng 30 ảnh (ngưỡng 0.25 / 0.5)
| Chỉ số | default | yolo11s |
|---|---|---|
| CAO / TRUNG BÌNH / THƯỜNG | 8 / 6 / 16 | 7 / 6 / 17 |
| Tổn thương (Mass / Calc) | 18 (9 / 9) | 16 (7 / 9) |
| Thời gian TB trong app | 0.34 s/ảnh | 0.29 s/ảnh |
| Tổng thời gian pipeline cả lô | 10.3 s | 8.75 s |

- **Calc giống hệt nhau trên cả 30 ảnh** (cùng điểm, cùng số khung) vì cả hai profile dùng `improved_yolo11s.pt` cho Calc → xác nhận cấu hình profile và tính tái lập ✅.
- **Mass khác nhau ở 7/30 ảnh**: default phát hiện nhưng yolo11s bỏ sót hoặc hạ điểm ở ảnh 4, 6, 12, 28; yolo11s phát hiện mà default không thấy ở ảnh 13, 14, 24 (và điểm khác ở ảnh 8, 30). Hai mô hình Mass bất đồng nhiều → cần nhãn thật để biết bên nào đúng.

### So sánh cả 3 mô hình trên cùng 30 ảnh (ngưỡng 0.25 / 0.5, đều 30/30 ảnh hoàn tất, 0 lỗi)
| Chỉ số | default | yolo11s | yolo11s_hn |
|---|---|---|---|
| CAO / TRUNG BÌNH / THƯỜNG | 8 / 6 / 16 | 7 / 6 / 17 | 9 / 8 / 13 |
| Số ảnh bị đánh dấu có tổn thương | 14 | 13 | 17 |
| Tổn thương (Mass / Calc) | 18 (9 / 9) | 16 (7 / 9) | 21 (12 / 9) |
| Thời gian TB trong app | 0.34 s | 0.29 s | 0.32 s |

- `yolo11s_hn` đánh dấu **nhiều ảnh nhất** (17/30) và nhiều Mass nhất (12), trái với mô tả "ít báo động giả" trong `profiles.json` (FP/ảnh 0.06 trên tập test gốc). Chưa kết luận được là sai: nếu `ANH_TEST` có nhiều ảnh dương tính thật thì đây có thể là phát hiện đúng. Cần nhãn thật.
- Ảnh 1, 3, 7: chỉ `yolo11s_hn` đánh dấu (default và yolo11s đều THƯỜNG) – nghi báo động giả. Ảnh 8: chỉ `yolo11s_hn` bỏ sót Mass (default 0.54, yolo11s 0.79). Ảnh 4: `yolo11s_hn` thấy Calc 0.73 và 3 Mass trong khi 2 mô hình kia không thấy Calc.
- Chỉ ảnh 2, 5, 9, 10, 11, 16, 20, 22, 23, 25, 26 (11 ảnh) cả 3 mô hình cùng THƯỜNG; các ảnh còn lại ít nhất một mô hình khác ý kiến.

**Hạn chế phát hiện:** cả 30 ảnh có `crop_box` = toàn ảnh (912×1520, cùng kích thước), cho thấy ảnh test đã được cắt sẵn nên bước cắt nền chưa được kiểm chứng trên ảnh thật chưa cắt. Cần thử 1–2 nhũ ảnh gốc (nhiều nền đen) để xác nhận khung vẫn đúng vị trí.
**Chưa tính được TP/FN/FP** vì chưa có nhãn thật của 30 ảnh.

### Bảng B – Đối chiếu với nhãn bác sĩ (VinDr-Mammo, tập test, 30 ảnh) ✅
Nhãn lấy từ `vindr_detection_v1_folds.csv` (cột `resized_*`, cùng hệ toạ độ 912×1520 của ảnh trong app). Chỉ xét 2 lớp mô hình học: Mass và Suspicious Calcification. Có **18/30 ảnh** có Mass/Calc theo bác sĩ (17 khung Mass, 12 khung Calc); 12 ảnh còn lại gồm 6 ảnh "No Finding" và 6 ảnh chỉ có tổn thương khác (Asymmetry, Focal Asymmetry, Architectural Distortion). Ngưỡng hiển thị 0.25; khớp theo lớp, IoU ≥ 0.5.

| Mô hình | TP | FP | FN | Recall | Precision | Mass TP/FP/FN | Calc TP/FP/FN |
|---|---|---|---|---|---|---|---|
| default | 13 | 5 | 16 | 0.45 | 0.72 | 8/1/9 | 5/4/7 |
| yolo11s | 11 | 5 | 18 | 0.38 | 0.69 | 6/1/11 | 5/4/7 |
| yolo11s_hn | 14 | 7 | 15 | 0.48 | 0.67 | 7/5/10 | 7/2/5 |

(Với IoU ≥ 0.1, `yolo11s_hn` lên TP 15 / FP 6 vì 1 khung Mass định vị lệch; hai mô hình kia không đổi.)

| Mức ảnh (có/không tổn thương Mass-Calc) | default | yolo11s | yolo11s_hn |
|---|---|---|---|
| Nhạy (ảnh có tổn thương được đánh dấu) | 13/18 | 11/18 | **14/18** |
| Ảnh không có Mass/Calc bị đánh dấu | **1/12** | 2/12 | 3/12 |
| Ảnh "No Finding" bị đánh dấu | 0/6 | 0/6 | 0/6 |
| Ảnh xếp CAO / trong đó có tổn thương thật | 8 / 8 | 7 / 6 | 9 / 9 |
| Khung/ảnh trên 12 ảnh không tổn thương | 0.25 | 0.33 | 0.25 |

**Khung đúng vị trí?** ✅ Trung vị IoU của các khung khớp nhãn là 0.73–0.78 → khung vẽ trùng vùng bác sĩ đánh dấu, không lệch hệ toạ độ.
**Ảnh cả 3 mô hình đều bỏ sót:** `383e82…` (Mass) và `b50b59…` (Mass + Calc).
**Báo động giả "ảnh không tổn thương":** tất cả đều nằm trên ảnh bác sĩ ghi Asymmetry/Focal Asymmetry (không phải ảnh bình thường). Trên 6 ảnh "No Finding", cả 3 mô hình đều không báo động nào.

**Lưu ý thống kê:** chỉ 30 ảnh và 29 khung nhãn, nên chênh 1–2 khung (ví dụ 13 so với 14 TP) nằm trong sai số, không đủ kết luận mô hình nào "tốt hơn" một cách chắc chắn. Tỉ lệ ảnh có tổn thương trong mẫu (60%) cao hơn thực tế sàng lọc, nên precision ở đây thường cao hơn khi dùng thật. Recall 0.4–0.5 phù hợp với AP50 thấp đã biết: **không được dùng để chẩn đoán**.

Bảng TP/FN/FP, FP/ảnh: **cần điền sau khi chạy ảnh thật** (cột AP50 trong `profiles.json` không so trực tiếp được vì app lọc theo ngưỡng 0.25).

## C. Hiệu năng CPU ✅ (đo trên máy thật)
Máy: Intel64 Family 6 Model 140 (4 luồng CPU), Windows 11, Python 3.14.7, torch 2.15.0+cpu · 30 ảnh từ `ANH_TEST`, mỗi mô hình đo riêng 1 lần (RAM chính xác); lần chạy chung 3 mô hình × 2 lần cho kết quả thời gian tương tự.

| Mô hình | Nạp (s) | TB (s/ảnh) | Trung vị | p90 | Chậm nhất | RAM (MB) |
|---|---|---|---|---|---|---|
| default (2 mô hình) | 2.8 | 0.29 | 0.30 | 0.30 | 0.33 | 575 |
| yolo11s | 2.5 | 0.25 | 0.25 | 0.27 | 0.28 | 523 |
| yolo11s_hn | 2.5 | 0.26 | 0.26 | 0.28 | 0.35 | 516 |

(Lần chạy chung: default 0.28 · yolo11s 0.23 · yolo11s_hn 0.25 s/ảnh. Cột "Nạp" và RAM của lần chạy chung bị ảnh hưởng bởi bộ nhớ đệm/tích luỹ nên không dùng.)

- Mục tiêu tự đặt ≤ 1 s/ảnh trên CPU: **Đạt** cả 3 mô hình (≈ 0.25–0.3 s, chậm nhất 0.35 s).
- Chênh lệch tốc độ giữa 3 mô hình nhỏ (≈ 15%); `default` chậm nhất vì suy luận 2 lần.
- Chưa đo: thời gian lô 5/10/20 ảnh trên giao diện, RAM đỉnh khi chạy cả Streamlit (RAM trên là của tiến trình benchmark), và thời gian trên Streamlit Cloud.
- Tiền xử lý (không YOLO) trên ảnh 6000×4500: 0.39 s (đo ở môi trường thử nghiệm).

## D. Xử lý lỗi (bộ `test_images/`)
| Tình huống | Kết quả thực tế | Đạt? |
|---|---|---|
| `05` giả ảnh (txt), `10` file rỗng | "Không đọc được ảnh (tệp hỏng hoặc sai định dạng)", các ảnh khác vẫn chạy | ✅ |
| `04` 128×96 px | `small=True` (cảnh báo <256 px), vẫn phân tích | ✅ |
| `02` toàn đen, `03` toàn trắng | Không treo, không lỗi | ✅ |
| `06` 16-bit, `07` RGBA, `08` RGB .jpg | Đọc và phân tích được | ✅ |
| `09` 6000×4500 | Chạy được, 0.39 s (không YOLO) | ✅ |
| Ảnh trùng nhau | `file_id` phân biệt theo nội dung; app bỏ trùng + thông báo (mã nguồn dòng 78–89) | ✅ logic · ⏳ UI |
| Thiếu file `.pt` | `FileNotFoundError("Thiếu file trọng số…")`, app bắt và hiện `st.error` (app.py dòng 158) | ✅ logic · ⏳ UI |
| Chưa nhập Mã bệnh nhân / bỏ hết lớp | Có cảnh báo, nút bị khóa (app.py dòng 71, 128–137) | ✅ mã nguồn · ⏳ UI |
| Xóa `data/mammo.db` | Tự tạo lại | ✅ |
| File > 50 MB | Do `maxUploadSize = 50` trong config | ⏳ UI |

Lưu ý: ở `02/03/04` mức "CAO" trong log là do YOLO **giả** luôn trả về khung; với mô hình thật cần xác nhận ảnh đen/trắng cho ra "THƯỜNG" (⏳).

## E. Lỗi phát hiện và cách xử lý
| # | Mô tả | Tái hiện | Đã sửa? |
|---|---|---|---|
| 1 | **CSV formula injection**: tên file bắt đầu bằng `=`, `+`, `-`, `@` được ghi nguyên vào CSV, Excel có thể thực thi như công thức | Tải ảnh tên `=cmd\|calc.png` → xuất CSV | ✅ Đã sửa trong `batch._csv_bytes` (thêm `'` đứng trước) + test hồi quy |
| 2 | Gói zip thiếu `models/weights/` nên `test_pipeline.py` lỗi trên máy sạch | Chạy test sau khi giải nén | ✅ Ghi chú ở A; cần chép 3 file `.pt` (hoặc dùng Git LFS khi lên GitHub, file > 100 MB sẽ bị GitHub từ chối) |

## F. Kết luận
- **Mô hình mặc định đề xuất:** `yolo11s_hn` hoặc `default`; **không chọn `yolo11s`** (recall thấp nhất 0.38, nhạy 11/18, 1 ảnh CAO không có tổn thương). `yolo11s_hn` nhạy nhất (14/18), recall Calc cao nhất (7/12), mọi ảnh CAO đều có tổn thương, đổi lại nhiều báo động giả hơn (FP 7 và 3/12 ảnh). `default` ít báo động giả nhất (1/12) nhưng nhạy thấp hơn (13/18) và chậm hơn chút. Vì ứng dụng là sàng lọc/ưu tiên (bỏ sót nghiêm trọng hơn báo thừa) và tốc độ 3 mô hình ngang nhau, đề xuất **`yolo11s_hn`**; cần xác nhận lại trên mẫu lớn hơn (xem bên dưới).
- **Giới hạn đã biết:** mẫu đánh giá chỉ 30 ảnh (sai số lớn; có thể chạy lại toàn bộ tập test bằng `eval_labels.py`); AP50 thấp (0.19–0.23) → chỉ dùng nghiên cứu/demo; chưa có đánh giá TP/FN/FP ở ngưỡng 0.25 trên ảnh thật; chưa đo thời gian trên CPU thật.
- **Cần làm trước Bước 5:** (1) chép `.pt`, chạy `test_pipeline.py` bản thật; (2) chạy `benchmark_cpu.py` và điền bảng C; (3) chạy 20–30 ảnh test, điền bảng B; (4) duyệt tay bảng D trên giao diện; (5) kiểm tra dung lượng `.pt` để chọn Git LFS hoặc tải trọng số khi khởi động.
