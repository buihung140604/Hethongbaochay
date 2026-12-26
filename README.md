# ESP32 Fire & Smoke Detection (Edge Impulse)

ESP32 chạy mô hình CNN phân loại ảnh 3 lớp (**fire**, **smoke**, **neutral**) ngay trên thiết bị.
Người dùng tải ảnh qua trang web do ESP32 phát; ESP32 trả xác suất từng lớp và điều khiển buzzer.

| Kết quả AI | Mức cảnh báo | Buzzer |
|---|---|---|
| P(fire) ≥ ngưỡng fire | Cháy | kêu liên tục |
| P(smoke) ≥ ngưỡng smoke | Nghi ngờ | kêu ngắt quãng |
| còn lại | An toàn | im lặng |

## Phần cứng
ESP32 DevKit (38 chân) + buzzer chủ động ở **GPIO 26**.

## Mô hình
- Edge Impulse project `fire-smoke-esp32` (ID 1191321)
- Ảnh 96×96 RGB, resize *fit shortest axis*, Transfer Learning MobileNetV1 96×96 0.2
- Xuất Arduino library, lượng tử hóa **int8**, EON Compiler → thư mục `lib/fire-smoke-esp32_inferencing`
- Dữ liệu: Fire-Smoke-Dataset (DeepQuestAI), 3 lớp, nhãn lấy từ tên file

## Build và nạp (VS Code + PlatformIO)
1. Mở thư mục dự án, bấm **Build** rồi **Upload**.
2. Serial Monitor 115200. Lần đầu kết nối Wi-Fi qua mạng `ESP32-SETUP`.
3. Mở địa chỉ IP in ra, bấm **Chụp ảnh** hoặc **Chọn ảnh từ máy**.

Trang web hiển thị xác suất 3 lớp, thời gian suy luận, RAM trống và khối RAM liền lớn nhất.
Ngưỡng cảnh báo (`IMG_TH_FIRE`, `IMG_TH_SMOKE`) nằm ở đầu `src/main.cpp`.

## Giai đoạn 2 (chưa triển khai)
Thêm cảm biến DHT22, MQ-2 và ESP32-CAM làm mô hình 2 tầng: cảm biến phát hiện nghi ngờ, AI ảnh xác minh.
Bản code tham khảo nằm ở `phase2_sensors/main_with_sensors.cpp` (không được biên dịch).
