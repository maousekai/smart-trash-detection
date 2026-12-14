"""
Test phân loại rác bằng Webcam laptop (thay thế ESP32-CAM).

Hướng dẫn sử dụng:
  1. Đảm bảo server AI đang chạy: python ai_server/app.py
  2. Chạy script: python tests/test_webcam.py
  3. Đưa vật (giấy, chai lọ, nhựa...) trước camera
  4. Nhấn SPACE để chụp và gửi ảnh lên server phân loại
  5. Nhấn Q để thoát

Yêu cầu:
  pip install opencv-python requests Pillow
"""

import cv2
import requests
import io
import sys
import time
from PIL import Image

# Reconfigure stdout to use UTF-8 on Windows
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

# ─────────────────────────────────────────────────────────────
# CẤU HÌNH
# ─────────────────────────────────────────────────────────────
SERVER_URL = "http://localhost:5000"
CAMERA_INDEX = 0  # 0 = webcam mặc định, 1 = camera ngoài nếu có

# Màu sắc hiển thị (BGR cho OpenCV)
COLORS = {
    "glass": (206, 175, 70), "battery": (40, 60, 255), "cardboard": (70, 150, 190),
    "metal":   (129, 185, 16),   # Xanh lá
    "paper":   (246, 130, 59),   # Xanh dương
    "plastic": (11, 158, 245),   # Vàng cam
    "other":   (68, 68, 239),    # Đỏ
    "error":   (128, 128, 128),  # Xám
}

LABELS_VI = {
    "glass": "Thuy tinh", "battery": "Pin", "cardboard": "Bia carton",
    "metal":   "Kim Loai 🥫",
    "paper":   "Giay 📄",
    "plastic": "Nhua ♻️",
    "other":   "Khac ❓",
}

# Trạng thái hiển thị
last_result = None
last_result_time = 0
RESULT_DISPLAY_DURATION = 5  # Hiển thị kết quả trong 5 giây


def send_image_to_server(frame):
    """Chuyển frame OpenCV thành JPEG và gửi lên server /predict"""
    try:
        # Chuyển BGR (OpenCV) sang RGB (PIL)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)
        
        # Encode thành JPEG bytes
        img_buffer = io.BytesIO()
        pil_img.save(img_buffer, format='JPEG', quality=90)
        img_buffer.seek(0)
        
        # Gửi lên server
        files = {
            'image': ('webcam_capture.jpg', img_buffer, 'image/jpeg')
        }
        
        print("[Webcam Test] Dang gui anh len server...")
        response = requests.post(f"{SERVER_URL}/predict", files=files, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if data.get("success"):
                print(f"[Webcam Test] Ket qua: {data['label_vi']} | Confidence: {data['confidence']:.2%} | {data['architecture']}")
                return data
            else:
                print(f"[Webcam Test] Server tra ve loi: {data}")
        else:
            print(f"[Webcam Test] HTTP Error: {response.status_code}")
            
    except requests.exceptions.ConnectionError:
        print("[Webcam Test] LOI: Khong ket noi duoc server. Dam bao server dang chay tai " + SERVER_URL)
    except Exception as e:
        print(f"[Webcam Test] LOI: {str(e)}")
    
    return None


def draw_overlay(frame, result, capturing=False):
    """Vẽ overlay thông tin lên frame camera"""
    h, w = frame.shape[:2]
    
    # Vẽ khung hướng dẫn ở giữa
    box_size = min(w, h) // 2
    x1 = (w - box_size) // 2
    y1 = (h - box_size) // 2
    x2 = x1 + box_size
    y2 = y1 + box_size
    
    # Vẽ 4 góc khung hướng dẫn
    corner_len = 30
    corner_color = (255, 255, 255) if not capturing else (0, 255, 255)
    thickness = 3
    
    # Góc trên trái
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), corner_color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), corner_color, thickness)
    # Góc trên phải
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), corner_color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), corner_color, thickness)
    # Góc dưới trái
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), corner_color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), corner_color, thickness)
    # Góc dưới phải
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), corner_color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), corner_color, thickness)
    
    # Header bar
    cv2.rectangle(frame, (0, 0), (w, 50), (20, 20, 20), -1)
    cv2.putText(frame, "IoT Trash AI - Webcam Test", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Instruction bar ở dưới
    cv2.rectangle(frame, (0, h - 40), (w, h), (20, 20, 20), -1)
    cv2.putText(frame, "[SPACE] Chup & Phan loai  |  [Q] Thoat", (15, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    
    # Hiển thị kết quả nếu có
    if result and (time.time() - last_result_time) < RESULT_DISPLAY_DURATION:
        pred = result.get("prediction", "error")
        label = result.get("label_vi", "???")
        confidence = result.get("confidence", 0)
        architecture = result.get("architecture", "?")
        
        color = COLORS.get(pred, (128, 128, 128))
        
        # Panel kết quả (góc phải trên)
        panel_w = 320
        panel_h = 140
        px = w - panel_w - 10
        py = 60
        
        # Nền bán trong suốt
        overlay = frame.copy()
        cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        # Viền màu
        cv2.rectangle(frame, (px, py), (px + panel_w, py + panel_h), color, 2)
        
        # Dòng 1: Loại rác
        cv2.putText(frame, f"Loai: {label}", (px + 10, py + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Dòng 2: Confidence
        conf_percent = confidence * 100 if confidence <= 1 else confidence
        cv2.putText(frame, f"Do tin cay: {conf_percent:.1f}%", (px + 10, py + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Thanh confidence
        bar_x = px + 10
        bar_y = py + 80
        bar_w = panel_w - 20
        bar_h = 12
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
        fill_w = int(bar_w * min(conf_percent / 100.0, 1.0))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)
        
        # Dòng 3: Servo ID
        cv2.putText(frame, f"Model: {architecture}", (px + 10, py + 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    
    # Hiệu ứng chụp (flash)
    if capturing:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (255, 255, 255), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
    
    return frame


def main():
    global last_result, last_result_time
    
    print("=" * 60)
    print("  IoT Trash AI — Test Webcam")
    print("=" * 60)
    print(f"  Server: {SERVER_URL}")
    print(f"  Camera: Index {CAMERA_INDEX}")
    print("  Phim tat:")
    print("    SPACE  = Chup anh va gui phan loai")
    print("    Q      = Thoat")
    print("=" * 60)
    
    # Mở camera
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print("[Webcam Test] LOI: Khong mo duoc camera! Kiem tra ket noi webcam.")
        return
    
    # Thiết lập độ phân giải
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("[Webcam Test] Camera da san sang. Nhan SPACE de chup & phan loai.\n")
    
    capturing = False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Webcam Test] LOI: Khong doc duoc frame tu camera.")
            break
        
        # Vẽ overlay
        display_frame = draw_overlay(frame.copy(), last_result, capturing)
        capturing = False  # Reset flash sau 1 frame
        
        # Hiển thị
        cv2.imshow("IoT Trash AI - Webcam Test", display_frame)
        
        # Xử lý phím bấm
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == ord('Q'):
            print("[Webcam Test] Thoat chuong trinh.")
            break
            
        elif key == ord(' '):  # SPACE
            print("\n[Webcam Test] === CHUP ANH ===")
            capturing = True
            
            # Gửi ảnh lên server
            result = send_image_to_server(frame)
            if result:
                last_result = result
                last_result_time = time.time()
            else:
                last_result = {
                    "prediction": "error",
                    "label_vi": "Loi ket noi server",
                    "confidence": 0,
                    "servo_id": "?"
                }
                last_result_time = time.time()
    
    # Dọn dẹp
    cap.release()
    cv2.destroyAllWindows()
    print("[Webcam Test] Da dong camera va cua so.")


if __name__ == "__main__":
    main()
