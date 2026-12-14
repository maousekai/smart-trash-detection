import os
import sys
import json
import time

# Reconfigure stdout/stderr to UTF-8 on Windows
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

from datetime import datetime
from typing import List
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
import io

if __package__:
    from .model import TrashClassifier
else:
    from model import TrashClassifier

# Khởi tạo thư mục chính
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(os.path.dirname(BASE_DIR), "web_dashboard")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# File lưu trữ dữ liệu bền vững
STATS_FILE = os.path.join(DATA_DIR, "stats.json")
HISTORY_FILE = os.path.join(DATA_DIR, "history.json")
LEVELS_FILE = os.path.join(DATA_DIR, "levels.json")
DEVICE_CONFIG_FILE = os.path.join(DATA_DIR, "device_config.json")

# Khởi tạo FastAPI app
app = FastAPI(title="IoT Trash AI Server")

# Cấu hình CORS cho phép mọi nguồn (giúp việc test dashboard dễ dàng)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load bộ phân loại AI
classifier = TrashClassifier()

# Quản lý WebSocket kết nối từ các Dashboard
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"[WebSocket] Connected: {websocket.client}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            print(f"[WebSocket] Disconnected")

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                # Đề phòng kết nối chết đột ngột
                pass

manager = ConnectionManager()

# --- ĐỌC & GHI FILE DỮ LIỆU ---
def load_json(filepath, default_data):
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default_data
    return default_data

def save_json(filepath, data):
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
    except Exception as e:
        print(f"[File IO] Loi khi ghi file: {str(e)}")

# Khởi tạo trạng thái ban đầu — 3 loại rác chính + ngăn "Khác"
stats = load_json(STATS_FILE, {"metal": 0, "paper": 0, "plastic": 0, "other": 0})
for label in classifier.labels:
    stats.setdefault(label, 0)
history = load_json(HISTORY_FILE, [])
bin_levels = load_json(LEVELS_FILE, {"metal": 0, "paper": 0, "plastic": 0, "other": 0})

# Cấu hình thiết bị — WiFi, IP Server, ESP32-CAM host
device_config = load_json(DEVICE_CONFIG_FILE, {
    "wifi_ssid": "",
    "wifi_password": "",
    "server_host": "",
    "cam_host": "esp32cam.local",
    "trash_threshold": 15,
    "devices": {
        "controller": {"status": "offline", "ip": "", "last_seen": ""},
        "camera": {"status": "offline", "ip": "", "last_seen": ""}
    }
})


# 1. API Chụp & Phân loại rác từ ESP32-CAM hoặc Webcam
@app.post("/predict")
async def predict_image(image: UploadFile = File(...)):
    global stats, history
    try:
        # Đọc dữ liệu ảnh gửi lên
        max_bytes = 12 * 1024 * 1024
        contents = await image.read(max_bytes + 1)
        if len(contents) > max_bytes:
            return JSONResponse(status_code=413, content={"error": "Ảnh vượt quá 12 MB"})
        try:
            with Image.open(io.BytesIO(contents)) as source:
                if source.width * source.height > 30_000_000:
                    return JSONResponse(status_code=413, content={"error": "Ảnh vượt quá 30 megapixel"})
                pil_img = ImageOps.exif_transpose(source).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            return JSONResponse(status_code=400, content={"error": "Không đọc được ảnh"})
        prediction, confidence, label_vi = classifier.predict(pil_img)
        
        # Lưu ảnh chụp mới nhất vào thư mục uploads
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"capture_{timestamp_str}.jpg"
        filepath = os.path.join(UPLOADS_DIR, filename)
        pil_img.save(filepath)
        
        # Lưu cả file ảnh "latest.jpg" để hiển thị trên web dashboard
        latest_path = os.path.join(UPLOADS_DIR, "latest.jpg")
        pil_img.save(latest_path)

        # Đảm bảo key tồn tại trong stats (phòng trường hợp data cũ)
        if prediction not in stats:
            stats[prediction] = 0

        # Cập nhật số liệu thống kê
        stats[prediction] += 1
        save_json(STATS_FILE, stats)

        # Cập nhật lịch sử (giữ tối đa 50 phần tử gần nhất)
        history_item = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "prediction": prediction,
            "confidence": round(confidence * 100, 2),
            "label_vi": label_vi,
            "image_url": f"/uploads/{filename}"
        }
        history.insert(0, history_item)
        history = history[:50]
        save_json(HISTORY_FILE, history)

        # Gửi sự kiện cập nhật realtime xuống toàn bộ client Dashboard đang kết nối
        ws_payload = {
            "type": "new_classification",
            "data": {
                "latest": history_item,
                "stats": stats,
                "bin_levels": bin_levels
            }
        }
        await manager.broadcast(ws_payload)

        # Trả phản hồi về cho ESP32-CAM
        # servo_id tương ứng: metal=1, paper=2, plastic=3, other=4
        servo_map = {"metal": 1, "paper": 2, "plastic": 3, "other": 4}
        
        return {
            "success": True,
            "prediction": prediction,
            "confidence": confidence,
            "label_vi": label_vi,
            "servo_id": servo_map.get(prediction, 4),
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        print(f"[predict] Loi xu ly anh: {str(e)}")
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})

# 2. API Cập nhật mức rác từ ESP32 thường
@app.post("/api/bin-levels")
async def update_bin_levels(payload: dict):
    global bin_levels
    try:
        bin_levels = {
            "metal": payload.get("metal", 0),
            "paper": payload.get("paper", 0),
            "plastic": payload.get("plastic", 0),
            "other": payload.get("other", 0)
        }
        save_json(LEVELS_FILE, bin_levels)

        # Gửi cập nhật realtime mức rác cho Dashboard
        ws_payload = {
            "type": "bin_levels_update",
            "data": bin_levels
        }
        await manager.broadcast(ws_payload)
        return {"success": True, "message": "Bin levels updated"}
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})

# 3. Các API lấy dữ liệu tĩnh cho Dashboard load lần đầu
@app.get("/api/stats")
def get_stats():
    return stats

@app.get("/api/bin-levels")
def get_bin_levels():
    return bin_levels

@app.get("/api/history")
def get_history():
    return history

# --- API CẤU HÌNH THIẾT BỊ (WiFi, IP, ESP32) ---

# Lấy cấu hình hiện tại — dùng cho Dashboard
@app.get("/api/device-config")
def get_device_config():
    # Trả về config nhưng ẩn mật khẩu WiFi (chỉ hiện dạng ***)
    safe_config = device_config.copy()
    if safe_config.get("wifi_password"):
        safe_config["wifi_password_masked"] = "*" * len(safe_config["wifi_password"])
    else:
        safe_config["wifi_password_masked"] = ""
    return safe_config

# Lưu cấu hình từ Dashboard
@app.post("/api/device-config")
async def update_device_config(payload: dict):
    global device_config
    try:
        # Cập nhật từng trường nếu có trong payload
        if "wifi_ssid" in payload:
            device_config["wifi_ssid"] = payload["wifi_ssid"]
        if "wifi_password" in payload and payload["wifi_password"]:
            # Chỉ cập nhật mật khẩu nếu người dùng nhập mới (không phải ***)
            if not payload["wifi_password"].startswith("*"):
                device_config["wifi_password"] = payload["wifi_password"]
        if "server_host" in payload:
            device_config["server_host"] = payload["server_host"]
        if "cam_host" in payload:
            device_config["cam_host"] = payload["cam_host"]
        if "trash_threshold" in payload:
            device_config["trash_threshold"] = int(payload["trash_threshold"])

        save_json(DEVICE_CONFIG_FILE, device_config)

        # Broadcast cấu hình mới đến tất cả Dashboard đang mở
        await manager.broadcast({
            "type": "config_updated",
            "data": device_config
        })

        return {"success": True, "message": "Cấu hình đã được lưu thành công"}
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})

# ESP32 gọi API này để lấy cấu hình WiFi/Server từ xa
@app.get("/api/device-config/{device_id}")
def get_device_config_for_esp(device_id: str):
    cam_host = device_config.get("cam_host", "esp32cam.local")
    # Nếu cam_host là "esp32cam.local" hoặc trống, và camera đã báo online (có IP từ heartbeat)
    # thì tự động lấy IP thực của camera để ESP32 Controller kết nối trực tiếp không qua mDNS
    camera_info = device_config.get("devices", {}).get("camera", {})
    if (cam_host == "esp32cam.local" or not cam_host) and camera_info.get("ip"):
        cam_host = camera_info["ip"]

    return {
        "wifi_ssid": device_config.get("wifi_ssid", ""),
        "wifi_password": device_config.get("wifi_password", ""),
        "server_host": device_config.get("server_host", ""),
        "cam_host": cam_host,
        "trash_threshold": device_config.get("trash_threshold", 15)
    }

# ESP32 gọi API này để báo trạng thái online
@app.post("/api/device-heartbeat")
async def device_heartbeat(payload: dict):
    global device_config
    device_id = payload.get("device_id", "unknown")
    device_ip = payload.get("ip", "")

    if "devices" not in device_config:
        device_config["devices"] = {}

    device_config["devices"][device_id] = {
        "status": "online",
        "ip": device_ip,
        "last_seen": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    save_json(DEVICE_CONFIG_FILE, device_config)

    # Thông báo dashboard về trạng thái thiết bị mới
    await manager.broadcast({
        "type": "device_status_update",
        "data": device_config["devices"]
    })

    return {"success": True}

# 4. Kênh WebSocket cho dashboard kết nối
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        # Gửi dữ liệu hiện tại ngay khi kết nối thành công để khởi tạo dashboard
        await websocket.send_json({
            "type": "init",
            "data": {
                "stats": stats,
                "bin_levels": bin_levels,
                "history": history,
                "device_config": device_config
            }
        })
        while True:
            # Giữ kết nối sống, thỉnh thoảng nhận ping từ client
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        print(f"[WebSocket] Loi: {str(e)}")
        manager.disconnect(websocket)

# 5. Phục vụ ảnh đã chụp trong uploads
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")

# 6. Phục vụ thư mục Web Dashboard (Index, CSS, JS)
if os.path.exists(STATIC_DIR):
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
else:
    @app.get("/")
    def read_root():
        return HTMLResponse("<h3>Server dang chay, nhung chua tim thay thu muc web_dashboard. Vui long tao dashboard.</h3>")

if __name__ == "__main__":
    import uvicorn
    # Chạy server tại port 5000, lắng nghe tất cả các IP trong mạng
    uvicorn.run(app, host="0.0.0.0", port=5000)

