# Smart Trash Detection 🗑️♻️

An IoT-based automated smart trash detection and sorting system. This project uses an **ESP32-CAM** to capture images of trash, sends them to a local **AI-powered server** for classification, and triggers an **ESP32 Controller** to actuate servos/steppers to sort the trash into the correct bin.

![Smart Trash Detection](https://img.shields.io/badge/IoT-ESP32-blue.svg)
![AI Classification](https://img.shields.io/badge/AI-Computer_Vision-orange.svg)

---

## 🌟 Features

- **AI Image Classification**: Uses a trained machine learning model (Python backend) to accurately classify types of trash.
- **ESP32-CAM Integration**: Automatically captures images when an object is detected.
- **Automated Mechanical Sorting**: A secondary ESP32 controller manages a mechanical sorting system using servo and stepper motors.
- **Web Dashboard**: A beautiful, real-time monitoring interface for viewing system status, detection history, and statistics.

---

## 📁 Project Structure

```text
📦 smart-trash-detection
 ┣ 📂 ai_server/             # Python backend handling image uploads and AI inference
 ┣ 📂 docs/                  # Project documentation, including 3D design files
 ┣ 📂 esp32_firmware/        # Arduino/C++ code for ESP32 microcontrollers
 ┃ ┣ 📂 esp32_cam_firmware/  # Captures images and posts to the AI server
 ┃ ┗ 📂 esp32_controller_firmware/ # Controls the sorting mechanism (motors)
 ┣ 📂 tests/                 # Scripts to test individual components (APIs, motors)
 ┗ 📂 web_dashboard/         # Frontend web application for monitoring (HTML/CSS/JS)
```

---

## 🛠️ Hardware Requirements

- **ESP32-CAM module** (for computer vision)
- **ESP32 Development Board** (for mechanism control)
- **Servo Motor(s)** & **Stepper Motor(s)** (for the sorting mechanism)
- Sensors (e.g., Ultrasonic or IR sensors to detect trash arrival)
- Power supply, jumper wires, and breadboard
- 3D Printed Trash Bin (see `docs/3d_design.md`)

---

## 🚀 Setup & Installation

### 1. AI Server Setup
1. Navigate to the `ai_server/` directory.
2. Set up a Python virtual environment and install the required dependencies:
   ```bash
   python -m venv .venv
   # On Windows: .venv\Scripts\activate
   # On Linux/Mac: source .venv/bin/activate
   
   pip install -r requirements.txt
   ```
3. Start the server:
   ```bash
   python app.py
   ```

### 2. ESP32 Firmware Setup
1. Open the firmware folders in the **Arduino IDE**.
2. Make sure you have the ESP32 board manager installed.
3. Update the `wifi_config.h` files with your local Wi-Fi `SSID` and `PASSWORD`, as well as the **IP address** of the machine running the AI Server.
4. Upload `esp32_cam_firmware.ino` to your ESP32-CAM.
5. Upload `esp32_controller_firmware.ino` to your main ESP32 controller.

### 3. Web Dashboard
Open [the local dashboard](http://localhost:5000) after starting the AI server. Drop a photo of one item into **Tải Ảnh Lên** to see its predicted class and confidence. The server serves the dashboard and model together. See the [Vietnamese setup and training guide](ai_server/README.md) for the seven labels, datasets and evaluation.

---

## 🤝 Contributing

Contributions are always welcome! 
1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.
