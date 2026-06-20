# 🧠 AI Server - IoT Trash AI

Server này đóng vai trò nhận ảnh từ ESP32-CAM, phân loại rác bằng mô hình AI MobileNetV2, lưu trữ lịch sử, thống kê lượng rác và hiển thị thông tin thời gian thực qua giao diện Web Dashboard (WebSocket).

---

## 🛠️ Yêu Cầu Cài Đặt

### 1. Cài đặt Python
*   Cần cài đặt **Python 3.10** hoặc mới hơn.
*   Hãy chắc chắn rằng bạn đã tích vào ô **"Add Python to PATH"** khi cài đặt trên Windows.

### 2. Cài đặt các thư viện
Mở Command Prompt (cmd) hoặc Terminal trong thư mục `ai_server` và chạy lệnh sau:
```bash
pip install -r requirements.txt
```

---

## 🚀 Hướng Dẫn Chạy Server

### Bước 1: Huấn luyện mô hình AI (Train Model)
Trước khi chạy server chính, bạn cần huấn luyện mô hình để tạo ra file `.tflite`. Chúng tôi đã tích hợp sẵn cơ chế tự động tạo **ảnh giả lập (synthetic dataset)** để bạn chạy thử nghiệm được ngay mà không cần tải dữ liệu lớn:

```bash
python train/train_model.py
```
*   Sau khi chạy xong, các tệp sau sẽ xuất hiện:
    *   `model/trash_classifier.tflite` (mô hình nhẹ)
    *   `model/labels.txt` (nhãn lớp phân loại)
*   *Lưu ý:* Khi muốn làm dự án thực tế, bạn chỉ cần thay thế các ảnh giả lập trong thư mục `dataset/` (gồm 4 thư mục con: `recyclable`, `organic`, `non_recyclable`, `hazardous`) bằng ảnh thật do bạn chụp và chạy lại lệnh trên.

### Bước 2: Chạy Server chính
Khởi động server FastAPI:
```bash
python app.py
```
*   Server sẽ chạy tại địa chỉ: `http://localhost:5000` (hoặc `http://<IP_MÁY_TÍNH>:5000` đối với các thiết bị trong cùng mạng WiFi).
*   Giao diện Web Dashboard sẽ tự động mở khi bạn truy cập địa chỉ trên bằng trình duyệt web.

---

## 🛜 Kết nối với ESP32
*   **Địa chỉ IP máy tính:** Bạn gõ `ipconfig` trên cmd (Windows) để tìm địa chỉ IP trong mạng WiFi (ví dụ: `192.168.1.50`).
*   **Cấu hình trên ESP32:** Cập nhật địa chỉ IP này vào file `wifi_config.h` của cả `esp32_cam_firmware` và `esp32_controller_firmware`.
