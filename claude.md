# 🗑️ IOT Trash AI — Nhận Diện Rác Bằng AI Với ESP32-CAM

> **Trạng thái dự án:** 🟡 Đang lên kế hoạch  
> **Ngày bắt đầu:** 2026-06-03  
> **Nền tảng:** ESP32-CAM + Arduino IDE  
> **Mục tiêu:** Nhận diện loại rác (hữu cơ / vô cơ / tái chế) bằng AI và tự động phân loại vào thùng đúng

---

## 📋 Mục Lục

1. [Tổng Quan Dự Án](#1-tổng-quan-dự-án)
2. [Kiến Trúc Hệ Thống](#2-kiến-trúc-hệ-thống)
3. [Phần Cứng](#3-phần-cứng)
4. [Phần Mềm](#4-phần-mềm)
5. [Cấu Trúc Thư Mục](#5-cấu-trúc-thư-mục)
6. [Tiến Độ Dự Án](#6-tiến-độ-dự-án)
7. [Hướng Dẫn Cài Đặt & Chạy](#7-hướng-dẫn-cài-đặt--chạy)
8. [API & Giao Thức](#8-api--giao-thức)
9. [Mô Hình AI](#9-mô-hình-ai)
10. [Quy Tắc Phát Triển](#10-quy-tắc-phát-triển)
11. [Rủi Ro & Giải Pháp](#11-rủi-ro--giải-pháp)
12. [Nhật Ký Thay Đổi](#12-nhật-ký-thay-đổi)

---

## 1. Tổng Quan Dự Án

### Bài toán
Phân loại rác thải tự động bằng hình ảnh, giúp người dùng chỉ cần đưa rác trước camera, hệ thống sẽ:
1. **Chụp ảnh** rác bằng ESP32-CAM
2. **Nhận diện** loại rác thông qua mô hình AI
3. **Điều khiển servo** mở đúng ngăn thùng rác tương ứng
4. **Hiển thị kết quả** trên LCD/LED hoặc giao diện web

### Phân loại rác (3 loại)

| Loại | Ví dụ | Màu thùng |
|------|-------|-----------|
| ♻️ **Tái chế** | Chai nhựa, lon nhôm, giấy, bìa carton | 🔵 Xanh dương |
| 🌿 **Hữu cơ** | Vỏ trái cây, thức ăn thừa, lá cây | 🟢 Xanh lá |
| 🚫 **Không tái chế** | Túi nilon, xốp, tã, khẩu trang | 🔴 Đỏ |

> [!NOTE]
> Số lượng loại rác có thể mở rộng tùy theo yêu cầu. Hiện tại giữ 3 loại để mô hình AI đạt độ chính xác cao nhất.

---

## 2. Kiến Trúc Hệ Thống

```
┌──────────────────────────────────────────────────────────┐
│              LUỒNG HOẠT ĐỘNG (V2 — Khay Xoay)            │
│                                                           │
│  [HC-SR04] Phát hiện rác trên khay                       │
│         │                                                 │
│         ▼                                                 │
│  ESP32-CAM chụp ảnh rác trên khay                        │
│         │                                                 │
│         ▼                                                 │
│  ┌─────────────────────────┐                              │
│  │  Gửi ảnh → Server AI   │                              │
│  │  (hoặc On-device AI)   │                              │
│  └────────┬────────────────┘                              │
│           │                                               │
│  ┌────────▼────────────────┐                              │
│  │  Kết quả: Loại rác +   │                              │
│  │  Góc xoay (0°/120°/240°)│                             │
│  └────────┬────────────────┘                              │
│           │                                               │
│  ┌────────▼────────────────┐                              │
│  │  Stepper xoay khay      │ ← Xoay đến ô rác đúng      │
│  │  đến góc tương ứng      │                              │
│  └────────┬────────────────┘                              │
│           │                                               │
│  ┌────────▼────────────────┐                              │
│  │  Servo nghiêng khay 45° │ ← Rác trượt xuống ô         │
│  │  → Rác rơi vào ngăn    │                              │
│  └────────┬────────────────┘                              │
│           │                                               │
│  ┌────────▼────────────────┐                              │
│  │  Khay về ngang + xoay   │ ← Sẵn sàng nhận rác mới    │
│  │  về vị trí HOME         │                              │
│  └─────────────────────────┘                              │
│                                                           │
│  [LED RGB] Đổi màu │ [Web Dashboard] Cập nhật realtime   │
└──────────────────────────────────────────────────────────┘
```

### Hai phương án xử lý AI

| Phương án | Mô tả | Ưu điểm | Nhược điểm |
|-----------|--------|----------|-------------|
| **A: Server-based** | ESP32-CAM gửi ảnh qua WiFi đến server (PC/Raspberry Pi), server chạy mô hình AI và trả kết quả | Mô hình lớn, chính xác cao | Cần WiFi ổn định, có độ trễ |
| **B: Edge AI (TFLite Micro)** | Chạy mô hình AI nhỏ trực tiếp trên ESP32 | Không cần WiFi, phản hồi nhanh | Mô hình bị giới hạn kích thước, độ chính xác thấp hơn |

> [!IMPORTANT]
> **Đề xuất:** Bắt đầu với **Phương án A (Server-based)** để đạt độ chính xác cao, sau đó tối ưu sang Phương án B nếu cần.

---

## 3. Phần Cứng (V2 — Khay Xoay + 4 Ngăn + Cảm Biến Mức)

### Danh sách linh kiện

| # | Linh kiện | Số lượng | Vai trò | Ghi chú |
|---|-----------|----------|---------|---------|
| 1 | ESP32-CAM (AI-Thinker) | 1 | Chụp ảnh rác | Chỉ lo Camera + WiFi gửi ảnh |
| 2 | ESP32 (DevKit/NodeMCU) | 1 | Điều khiển chính | Đọc 5 cảm biến, điều khiển 2 motor, LED và gửi mức rác |
| 3 | Module FTDI / USB-TTL | 1 | Nạp code cho ESP32-CAM | Cáp Micro-USB/Type-C để nạp cho ESP32 thường |
| 4 | Stepper 28BYJ-48 + ULN2003 | 1 bộ | Xoay khay đến ô rác đúng | Xoay các góc 0°, 90°, 180°, 270° |
| 5 | Servo SG90 | 1 | Nghiêng khay đổ rác | Nghiêng góc 0° ↔ 45° |
| 6 | Cảm biến hồng ngoại vật cản (FC-51) | 1 | Phát hiện rác trên khay | Tín hiệu Digital, chỉ cần 1 GPIO |
| 7 | Cảm biến siêu âm HC-SR04 | 4 | Đo mức rác ở 4 ngăn | Dùng chung 1 chân Trigger để tiết kiệm GPIO |
| 8 | LED WS2812B (NeoPixel) | 1 dây | Chỉ thị màu và hiệu ứng | Chỉ cần 1 GPIO điều khiển cả dải LED |
| 9 | Nguồn 5V 2A - 3A | 1 | Cấp nguồn cho toàn hệ thống | Đảm bảo đủ dòng cho 2 board và 2 motor |

### Sơ đồ chân kết nối giữa ESP32-CAM và ESP32

Để truyền kết quả phân loại rác, ESP32-CAM và ESP32 giao tiếp với nhau qua UART (Serial):

```
ESP32-CAM Pin      ↔  ESP32 (Standard) Pin
──────────────────────────────────────────
GPIO 1 (TX)        →  GPIO 16 (RX2) (Ngắt khi nạp code ESP32-CAM)
GPIO 3 (RX)        ←  GPIO 17 (TX2) (Ngắt khi nạp code ESP32-CAM)
5V                 ↔  5V (Nguồn chung)
GND                ↔  GND (Mát chung)
```

### Sơ đồ chân kết nối trên ESP32 Thường (Controller)

```
ESP32 Pin   →  Thiết bị / Module
─────────────────────────────────────────────────────────────
GPIO 15     →  Servo 1 (Nắp khay - myServo1)
GPIO 13     →  Servo 2 (Đế khay - myServo2)
GPIO 23     →  Trig cảm biến siêu âm chính (Phát hiện rác)
GPIO 22     ←  Echo cảm biến siêu âm chính (Phát hiện rác)
GPIO 2      →  Trig cảm biến ngăn 1 (Giấy)
GPIO 4      ←  Echo cảm biến ngăn 1 (Giấy)
GPIO 27     →  Trig cảm biến ngăn 2 (Kim loại)
GPIO 35     ←  Echo cảm biến ngăn 2 (Kim loại - Chân chỉ INPUT)
GPIO 32     →  Trig cảm biến ngăn 3 (Nhựa)
GPIO 33     ←  Echo cảm biến ngăn 3 (Nhựa)
GPIO 5      →  Trig cảm biến ngăn 4 (Khác)
GPIO 18     ←  Echo cảm biến ngăn 4 (Khác)
GPIO 19     →  Đèn trợ sáng 1 (light1 - Báo đầy)
GPIO 26     →  Đèn trợ sáng 2 (light2 - Bình thường - Tránh chân 12 Strapping pin)
```

> [!TIP]
> Cảm biến hồng ngoại FC-51 trả về mức **LOW** (0V) khi phát hiện có vật cản gần (rác trên khay) và **HIGH** (3.3V) khi không có vật cản. Việc dùng chung chân **Trigger (GPIO 4)** cho 4 cảm biến siêu âm giúp tiết kiệm chân tối đa cho ESP32.

---

## 4. Phần Mềm

### Công nghệ sử dụng

| Thành phần | Công nghệ | Phiên bản |
|------------|-----------|-----------|
| **IDE** | Arduino IDE | 2.x |
| **Board** | ESP32 Arduino Core | 2.x+ |
| **AI Model** | TensorFlow / TFLite | Server hoặc Micro |
| **Server API** | Python + Flask/FastAPI | 3.10+ |
| **Dataset** | TrashNet / Custom | - |
| **Web Dashboard** | HTML/CSS/JS | - |
| **Giao thức** | HTTP REST / WebSocket | - |

### Thư viện Arduino cần cài đặt

```
- ESP32 Board Package (by Espressif)
- esp32cam (hoặc dùng thư viện camera tích hợp)
- ESP32Servo
- Wire (I2C - có sẵn)
- LiquidCrystal_I2C hoặc Adafruit_SSD1306 (OLED)
- WiFi (có sẵn trong ESP32)
- HTTPClient (có sẵn trong ESP32)
- ArduinoJson
```

---

## 5. Cấu Trúc Thư Mục

```
IOT trash_AI/
│
├── claude.md                      # 📄 File này — tài liệu dự án
│
├── esp32_firmware/                # 📟 Code Arduino cho hệ thống ESP32
│   ├── esp32_cam_firmware/        #    Thư mục code cho ESP32-CAM (lo camera)
│   │   ├── esp32_cam_firmware.ino #    File chính của camera
│   │   ├── camera_config.h        #    Cấu hình camera
│   │   └── wifi_config.h          #    Cấu hình WiFi
│   │
│   └── esp32_controller_firmware/ #    Thư mục code cho ESP32 thường (lo điều khiển)
│       ├── esp32_controller_firmware.ino # File chính của controller
│       └── wifi_config.h          #    Cấu hình WiFi cho controller
│
├── ai_server/                     # 🧠 Server AI (Python FastAPI)
│   ├── app.py                     #    API server chính và Web server
│   ├── model.py                   #    Xử lý inference ảnh bằng MobileNetV2
│   ├── model/                     #    Thư mục chứa mô hình
│   │   ├── trash_classifier.tflite #  Mô hình dạng nhẹ TFLite
│   │   ├── labels.txt             #    Nhãn phân loại (3 lớp)
│   │   ├── training_curves.png    #    Biểu đồ accuracy/loss qua các epoch
│   │   ├── confusion_matrix.png   #    Ma trận nhầm lẫn
│   │   └── classification_report.txt # Báo cáo precision/recall/f1
│   ├── train/                     #    Script huấn luyện mô hình
│   │   ├── train_model.py         #    Script huấn luyện (2-stage, augmentation mạnh, evaluation)
│   │   └── test_webcam.py         #    Test model trực tiếp trên webcam laptop
│   ├── requirements.txt           #    Dependencies Python
│   └── README.md                  #    Hướng dẫn chạy server
│
├── web_dashboard/                 # 🌐 Giao diện web giám sát (Dark glassmorphism)
│   ├── index.html                 #    Trang chính Dashboard
│   ├── style.css                  #    Tệp phong cách hiện đại
│   └── script.js                  #    Xử lý realtime & Charts
│
├── docs/                          # 📚 Tài liệu thiết kế bổ sung
│   └── 3d_design.md               #    Tài liệu thiết kế 3D khay xoay 4 ngăn
│
├── tests/                         # 🧪 Test scripts nhỏ lẻ
│   ├── test_camera.ino            #    Test riêng camera
│   ├── test_stepper_servo.ino     #    Test riêng động cơ
│   └── test_api.py                #    Test API server bằng Python
```

---

## 6. Tiến Độ Dự Án

### Phase 1: Nền tảng ⏳
- [ ] Thiết lập môi trường Arduino IDE + ESP32 board
- [ ] Test camera ESP32-CAM (chụp ảnh, stream)
- [x] Test servo motors (mở/đóng nắp) (Đã tích hợp chuyển động 2-servo)
- [ ] Test cảm biến khoảng cách HC-SR04
- [ ] Test hiển thị LCD/OLED

### Phase 2: AI Server 🧠
- [x] Chuẩn bị dataset (Tự sinh ảnh giả lập / Sẵn sàng cho ảnh thật)
- [x] Xây dựng & huấn luyện mô hình phân loại ảnh (MobileNetV2 -> TFLite)
- [x] Tạo API server nhận ảnh và trả kết quả (FastAPI + WebSocket)
- [x] Test API với ảnh mẫu (test_api.py thành công)


### Phase 3: Tích hợp 🔗
- [x] ESP32-CAM gửi ảnh đến server qua WiFi
- [x] Nhận kết quả phân loại từ server
- [x] Điều khiển servo theo kết quả
- [x] Kết nối không dây giữa ESP32 và ESP32-CAM qua HTTP
- [x] Tích hợp Cổng cấu hình Web (Captive Portal) lưu vào Preferences
- [ ] Hiển thị kết quả trên LCD/OLED + LED (nếu có)

### Phase 4: Web Dashboard 🌐
- [ ] Tạo giao diện giám sát realtime
- [ ] Hiển thị thống kê rác đã phân loại
- [ ] Xem ảnh và kết quả phân loại
- [ ] Lịch sử hoạt động

### Phase 5: Tối ưu & Hoàn thiện ✨
- [ ] Tối ưu tốc độ phản hồi
- [ ] Xử lý lỗi và edge cases
- [ ] Thiết kế vỏ thùng rác (3D print / thủ công)
- [ ] Viết tài liệu hoàn chỉnh
- [ ] (Tùy chọn) Chuyển sang Edge AI (TFLite Micro)

---

## 7. Hướng Dẫn Cài Đặt & Chạy

### 7.1 Cài đặt Arduino IDE

```bash
# 1. Tải Arduino IDE 2.x từ: https://www.arduino.cc/en/software
# 2. Thêm ESP32 Board Manager URL:
#    File → Preferences → Additional Board Manager URLs:
#    https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
# 3. Cài ESP32 board: Tools → Board → Board Manager → tìm "esp32"
# 4. Chọn board: AI Thinker ESP32-CAM
```

### 7.2 Nạp code cho ESP32-CAM

```bash
# Kết nối FTDI/USB-TTL:
# FTDI TX  → ESP32-CAM U0R (RX)
# FTDI RX  → ESP32-CAM U0T (TX)
# FTDI GND → ESP32-CAM GND
# FTDI 5V  → ESP32-CAM 5V
# GPIO 0   → GND (chế độ nạp code)

# Nhấn nút RST trên ESP32-CAM → Upload code → Ngắt GPIO 0 khỏi GND → Nhấn RST lại
```

### 7.3 Chạy AI Server

```bash
cd ai_server
pip install -r requirements.txt
python app.py
# Server chạy tại http://<IP_MÁY_TÍNH>:5000
```

### 7.4 Cấu hình WiFi trên ESP32

```cpp
// Sửa trong wifi_config.h
#define WIFI_SSID     "Tên_WiFi_Của_Bạn"
#define WIFI_PASSWORD  "Mật_Khẩu_WiFi"
#define SERVER_URL     "http://<IP_Server>:5000/predict"
```

---

## 8. API & Giao Thức

### API Endpoint: Phân loại rác

```
POST /predict
Content-Type: multipart/form-data

Body:
  - image: file (JPEG từ ESP32-CAM)

Response (200 OK):
{
  "success": true,
  "prediction": "recyclable",       // "recyclable" | "organic" | "non_recyclable"
  "confidence": 0.94,               // 0.0 - 1.0
  "label_vi": "Tái chế",           // Nhãn tiếng Việt
  "servo_id": 1,                    // Servo cần mở (1, 2, hoặc 3)
  "timestamp": "2026-06-03T10:00:00"
}

Response (Error):
{
  "success": false,
  "error": "Không nhận diện được rác",
  "confidence": 0.3
}
```

### WebSocket: Realtime Dashboard

```
WS /ws/dashboard

Message từ Server → Client:
{
  "type": "classification",
  "data": {
    "prediction": "organic",
    "confidence": 0.89,
    "image_url": "/images/latest.jpg",
    "total_count": { "recyclable": 45, "organic": 32, "non_recyclable": 18 }
  }
}
```

---

## 9. Mô Hình AI

### Dataset gợi ý

| Dataset | Số ảnh | Loại | Link |
|---------|--------|------|------|
| TrashNet (Gary Thung) | ~2,500 | 6 loại | [GitHub](https://github.com/garythung/trashnet) |
| Waste Classification (Kaggle) | ~25,000 | 2 loại | [Kaggle](https://www.kaggle.com/datasets/techsash/waste-classificaiton-data) |
| Custom Dataset | Tùy | 3 loại | Thu thập riêng |

### Kiến trúc mô hình đề xuất

```python
# Transfer Learning với MobileNetV2 (nhẹ, phù hợp IoT)
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')  # 3 loại rác
])
```

### Chỉ số mục tiêu

| Chỉ số | Mục tiêu | Ghi chú |
|--------|----------|---------|
| Accuracy | ≥ 85% | Trên tập test |
| Inference time | < 2s | Bao gồm gửi ảnh + nhận kết quả |
| Confidence threshold | ≥ 0.6 | Dưới ngưỡng → báo "không xác định" |

---

## 10. Quy Tắc Phát Triển

### Quy tắc cho AI Assistant (Claude/Gemini)

> [!CAUTION]
> **BẮT BUỘC TUÂN THỦ** khi thực hiện thay đổi code trong dự án này:

1. **Luôn cập nhật `claude.md`** khi thêm/sửa/xóa file hoặc thay đổi kiến trúc
2. **Cập nhật tiến độ** trong mục [Tiến Độ Dự Án](#6-tiến-độ-dự-án) khi hoàn thành task
3. **Ghi nhật ký** vào mục [Nhật Ký Thay Đổi](#12-nhật-ký-thay-đổi) cho mọi thay đổi
4. **Không thay đổi cấu trúc thư mục** mà không cập nhật mục [Cấu Trúc Thư Mục](#5-cấu-trúc-thư-mục)
5. **Test trước khi commit** — mọi code phải được test cơ bản
6. **Comment tiếng Việt** trong code để dễ hiểu
7. **Giữ backward compatibility** — không break code đang hoạt động
8. **Hỏi trước khi thay đổi lớn** — thay đổi kiến trúc, thêm dependency mới, đổi giao thức

### Coding Standards

```
- Ngôn ngữ Arduino: C/C++ theo style Arduino
- Ngôn ngữ Server: Python 3.10+, PEP 8
- Ngôn ngữ Web: HTML5 / CSS3 / ES6+
- Indent: 2 spaces (Arduino), 4 spaces (Python)
- Comment: Tiếng Việt cho logic chính, tiếng Anh cho tên biến/hàm
- Biến: camelCase (Arduino), snake_case (Python)
```

---

## 11. Rủi Ro & Giải Pháp

| # | Rủi ro | Mức độ | Giải pháp |
|---|--------|--------|-----------|
| 1 | ESP32-CAM thiếu GPIO | 🟠 Cao | Dùng I2C GPIO Expander (PCF8574) |
| 2 | Ảnh chất lượng thấp (ánh sáng kém) | 🟡 TB | Thêm đèn LED trắng chiếu sáng vùng chụp |
| 3 | WiFi không ổn định | 🟡 TB | Thêm cơ chế retry, hoặc chuyển sang Edge AI |
| 4 | Mô hình AI nhận sai | 🟠 Cao | Đặt confidence threshold, thêm training data |
| 5 | Servo không đủ lực mở nắp | 🟢 Thấp | Dùng MG996R thay SG90, hoặc thêm cơ cấu đòn bẩy |
| 6 | ESP32 reset liên tục | 🟡 TB | Kiểm tra nguồn cấp đủ 5V/2A, thêm tụ lọc |
| 7 | Quá nhiều request đến server | 🟢 Thấp | Debounce trên ESP32, chỉ gửi khi phát hiện vật mới |

---

## 12. Nhật Ký Thay Đổi

| Ngày | Thay đổi | Người thực hiện |
|------|----------|-----------------|
| 2026-06-04 | 🧠 **Tối ưu hóa phân giải IP ESP32-CAM** — Cập nhật API lấy cấu hình trên AI Server để tự động phân giải và trả về IP thực tế của ESP32-CAM (từ heartbeat) cho ESP32 Controller, phòng trường hợp mDNS (`esp32cam.local`) bị lỗi trên router. | AI Assistant |
| 2026-06-04 | 📶 **Kết nối không dây & Cổng cấu hình Web** — Chuyển từ giao tiếp Serial dây sang Wi-Fi (HTTP). Tích hợp Captive Portal (Preferences.h) cho cả hai mạch để cấu hình WiFi và IP động không cần nạp lại code. Thay thế cảm biến hồng ngoại bằng cảm biến siêu âm chính (GPIO 23/22) để nhận dạng rác. Cập nhật sơ đồ chân đấu nối mới (trig2 đổi sang GPIO 27). | AI Assistant |
| 2026-06-04 | 🔌 **Tích hợp thiết kế chuyển động 2-servo mới** — Thay thế bộ truyền động cơ bước bằng hai servo điều khiển ngăn (myServo1 pin 15, myServo2 pin 13) | AI Assistant |
| 2026-06-04 | 🐛 **Sửa lỗi biên dịch HTTPClient trên ESP32 core 3.x** — Chuyển đổi phương thức gửi request POST multipart thủ công bằng bộ đệm động tương thích với phiên bản mới của thư viện HTTPClient | AI Assistant |
| 2026-06-03 | 🎉 Khởi tạo dự án, tạo file `claude.md` | AI Assistant |
| 2026-06-03 | 🔧 Thiết kế V1: Đĩa xoay + Cửa sập | AI Assistant |
| 2026-06-03 | ✨ **Thiết kế V2: Khay xoay đơn giản** — giảm 60% chi phí, bỏ vòng bi/bánh răng/cửa sập | AI Assistant |
| 2026-06-03 | 🔌 **Cập nhật kiến trúc ESP32-CAM + ESP32** — Sử dụng ESP32 thường thay thế Arduino Nano để xử lý 5 cảm biến siêu âm và động cơ theo số linh kiện sẵn có của người dùng | AI Assistant |
| 2026-06-03 | 🧠 **Nâng cấp toàn diện Training Pipeline** — Augmentation mạnh (reflect, channel shift, brightness rộng), class weights tự động, classifier head nâng cấp (256→BN→DO→128→BN→DO), mixed precision GPU, evaluation chi tiết (confusion matrix, classification report), training curves | AI Assistant |
| 2026-06-03 | 📹 **Thêm test_webcam.py** — Test model trực tiếp trên camera laptop, hỗ trợ manual/auto mode, inference local TFLite hoặc qua API server | AI Assistant |

---

## 📌 Ghi Chú Nhanh

- **Thiết kế cơ khí:** ✅ Đã chốt V2 — Khay xoay đơn giản 4 ngăn (xem `docs/3d_design.md`)
- **Ưu tiên hiện tại:** Phase 2 — Train model AI + Test trên webcam laptop (đang train ~7800 ảnh)
- **Trạng thái linh kiện:** Người dùng đã xác nhận có 2 ESP32 và 1 ESP32-CAM (Đủ linh kiện điều khiển, không cần mua thêm Arduino Nano). Mạch chạy nguồn 3.3V đồng bộ.

---

> 📝 *File này được tự động cập nhật bởi AI Assistant. Mọi thay đổi trong dự án đều được ghi nhận tại đây.*
