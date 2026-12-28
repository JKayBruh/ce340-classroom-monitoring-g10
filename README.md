# Quản Lý Phòng Học (CE340.R11 - Nhóm 10)

Hệ thống giám sát mức độ đông lớp học (`trong`, `vang`, `dong`, `rat_dong`) và nhiệt độ/độ ẩm (DHT22) dùng ESP32-CAM + TensorFlow Lite Micro + MQTT (`broker.emqx.io`).

## Cấu trúc chính
- `ESP32_Classroom_AI/`: Firmware `.ino`, `classroom_model.h`, `classroom_model.cpp`, `secrets.example.h`.
- `train_classroom.py`: Script chia khối dữ liệu, huấn luyện và xuất mô hình INT8.
- `model_out_B_v2/`: `classroom_model.tflite`, `classroom_model.keras`, `classroom_model.cc`, `labels.txt`, `confusion_matrix_videotest.png`.

## Cấu hình & chạy nhanh
1. Copy `secrets.example.h` thành `secrets.h` cạnh file `.ino`, điền `WIFI_SSID` và `WIFI_PASS` (2.4GHz).
2. Mở bằng Arduino IDE (Board: AI Thinker ESP32-CAM, bật PSRAM) và nạp code.
3. Huấn luyện lại bản B v2 (nếu cần): `python train_classroom.py --skip-split --color-aug --out model_out_B_v2`.

## Ghi chú về minh chứng & demo
Nhóm đã thực hiện demo trực tiếp trong buổi báo cáo đồ án cuối kỳ. Do đặc thù đề tài cần tiếp cận trực tiếp lớp học đang hoạt động để ghi nhận đủ cả 4 trạng thái (`trong`, `vang`, `dong`, `rat_dong`), việc xin phép và quay lại video demo hoàn chỉnh gặp rất nhiều hạn chế nên repo không đính kèm video demo.

Các tài liệu và kết quả đối chiếu đi kèm trong repo:
- Ma trận nhầm lẫn trên tập video kiểm thử: `model_out_B_v2/confusion_matrix_videotest.png`
- Mã nguồn huấn luyện, lượng tử hóa INT8 và xuất mảng C: `train_classroom.py`
- Firmware ESP32-CAM tích hợp TFLite Micro, DHT22, MQTT và trang gỡ lỗi `/status`: `ESP32_Classroom_AI/`
- Số liệu đánh giá chi tiết được trình bày trong file báo cáo PDF.
