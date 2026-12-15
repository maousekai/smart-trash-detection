"""
Test Webcam — Nhận diện rác trực tiếp trên camera laptop (PyTorch)
====================================================================
Sử dụng model 7 lớp đã train để nhận diện rác qua webcam.

Phím điều khiển:
  SPACE  : Chụp 1 frame và phân loại
  C      : Bật/tắt chế độ auto (phân loại liên tục mỗi 2 giây)
  A      : Bật/tắt chế độ gửi qua API server (nếu server đang chạy)
  S      : Lưu ảnh hiện tại vào thư mục uploads
  R      : Reset thống kê
  Q/ESC  : Thoát
"""

import os
import sys
import cv2
import time
import numpy as np
import requests

if __package__:
    from ai_server.model import TrashClassifier
    from ai_server.taxonomy import LABELS
else:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model import TrashClassifier
    from taxonomy import LABELS

# Reconfigure stdout to use UTF-8 on Windows
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

# ────────────────────────────────────────
# CẤU HÌNH
# ────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
# Server API
API_URL = "http://localhost:5000/predict"

# Cấu hình webcam
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
AUTO_INTERVAL = 2.0

# Màu sắc (BGR)
COLORS = {
    "glass": (206, 175, 70), "battery": (40, 60, 255), "cardboard": (70, 150, 190),
    "metal":   (0, 165, 255),
    "paper":   (255, 200, 0),
    "plastic": (0, 255, 100),
    "other":   (128, 128, 128),
    "none":    (200, 200, 200)
}

LABEL_MAP_VI = {
    "glass": "Thuy tinh", "battery": "Pin", "cardboard": "Bia carton",
    "metal": "Kim Loai",
    "paper": "Giay",
    "plastic": "Nhua",
    "other": "Khac"
}

LABEL_EMOJI = {
    "metal": "🥫",
    "paper": "📄",
    "plastic": "♻️",
    "other": "❓"
}


def predict_local(classifier, frame):
    label, confidence, _ = classifier.predict(classifier.from_opencv_frame(frame))
    return label, confidence, {}


def predict_via_api(frame):
    """Gửi ảnh qua API server"""
    try:
        _, img_encoded = cv2.imencode('.jpg', frame)
        img_bytes = img_encoded.tobytes()
        files = {'image': ('webcam_capture.jpg', img_bytes, 'image/jpeg')}
        response = requests.post(API_URL, files=files, timeout=5)

        if response.status_code == 200:
            data = response.json()
            return data.get('prediction', 'error'), data.get('confidence', 0.0), data
        else:
            return 'error', 0.0, {}
    except requests.exceptions.ConnectionError:
        return 'api_offline', 0.0, {}
    except Exception as e:
        print(f"[Webcam] Lỗi API: {str(e)}")
        return 'error', 0.0, {}


def draw_ui(frame, prediction, confidence, probs, stats, mode_auto, mode_api, fps):
    """Vẽ giao diện overlay lên frame"""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Panel kết quả (góc trên trái)
    panel_h = 130
    panel_w = 320
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (30, 30, 30), -1)
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (100, 100, 100), 2)

    if prediction and prediction not in ("none", "error", "api_offline"):
        color = COLORS.get(prediction, COLORS["other"])
        label_vi = LABEL_MAP_VI.get(prediction, prediction)

        cv2.putText(overlay, f"Loai: {label_vi}", (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        conf_pct = confidence * 100
        conf_color = (0, 255, 0) if conf_pct >= 80 else (0, 200, 255) if conf_pct >= 60 else (0, 0, 255)
        cv2.putText(overlay, f"Do tin cay: {conf_pct:.1f}%", (25, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, conf_color, 2)

        bar_x, bar_y, bar_w, bar_h = 25, 90, 280, 15
        cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
        filled_w = int(bar_w * min(confidence, 1.0))
        cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + filled_w, bar_y + bar_h), conf_color, -1)

        if probs:
            y_offset = 115
            for cls_name, prob in sorted(probs.items(), key=lambda x: -x[1]):
                prob_text = f"  {cls_name}: {prob * 100:.1f}%"
                cls_color = COLORS.get(cls_name, (200, 200, 200))
                cv2.putText(overlay, prob_text, (25, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, cls_color, 1)
                y_offset += 16
    elif prediction == "api_offline":
        cv2.putText(overlay, "API Server offline!", (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    else:
        cv2.putText(overlay, "Nhan SPACE de phan loai", (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # Panel thống kê (góc trên phải)
    stat_w = 200
    stat_h = 170
    stat_x = w - stat_w - 10
    cv2.rectangle(overlay, (stat_x, 10), (w - 10, 10 + stat_h), (30, 30, 30), -1)
    cv2.rectangle(overlay, (stat_x, 10), (w - 10, 10 + stat_h), (100, 100, 100), 2)

    cv2.putText(overlay, "Thong ke:", (stat_x + 10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    y_stat = 55
    for cls in LABELS:
        count = stats.get(cls, 0)
        color = COLORS.get(cls, (200, 200, 200))
        label_vi = LABEL_MAP_VI.get(cls, cls)
        cv2.putText(overlay, f"{label_vi}: {count}", (stat_x + 15, y_stat),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        y_stat += 18

    # Panel mode + FPS (góc dưới trái)
    mode_y = h - 60
    cv2.rectangle(overlay, (10, mode_y), (350, h - 10), (30, 30, 30), -1)

    mode_text = "AUTO" if mode_auto else "MANUAL"
    mode_color = (0, 255, 0) if mode_auto else (200, 200, 200)
    cv2.putText(overlay, f"Mode: {mode_text}", (20, mode_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, mode_color, 1)

    api_text = "API" if mode_api else "LOCAL"
    api_color = (255, 200, 0) if mode_api else (200, 255, 200)
    cv2.putText(overlay, f"Inference: {api_text}", (160, mode_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, api_color, 1)

    cv2.putText(overlay, f"FPS: {fps:.0f}", (20, mode_y + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    total = sum(stats.values())
    cv2.putText(overlay, f"Tong: {total}", (160, mode_y + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Hướng dẫn phím (góc dưới phải)
    help_x = w - 280
    help_y = h - 100
    cv2.rectangle(overlay, (help_x, help_y), (w - 10, h - 10), (30, 30, 30), -1)
    help_lines = [
        "SPACE: Chup & phan loai",
        "C: Bat/tat Auto mode",
        "A: Bat/tat API mode",
        "S: Luu anh | R: Reset",
        "Q/ESC: Thoat"
    ]
    for i, line in enumerate(help_lines):
        cv2.putText(overlay, line, (help_x + 10, help_y + 18 + i * 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)

    alpha = 0.85
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame


def main():
    print("=" * 60)
    print("  WEBCAM TEST — Nhận diện rác bằng AI (PyTorch)")
    print("=" * 60)

    classifier = TrashClassifier()

    print(f"\n[Webcam] Đang mở camera (index={CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("[Webcam] LỖI: Không thể mở camera!")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[Webcam] Camera đã mở: {actual_w}x{actual_h}")

    prediction = None
    confidence = 0.0
    probs = {}
    stats = dict.fromkeys(LABELS, 0)
    mode_auto = False
    mode_api = False
    last_auto_time = 0
    fps = 0
    frame_count = 0
    fps_start_time = time.time()

    os.makedirs(UPLOADS_DIR, exist_ok=True)

    print("\n[Webcam] Sẵn sàng! Đưa rác trước camera và nhấn SPACE để phân loại.")
    print("[Webcam] Nhấn 'C' để bật auto mode, 'Q' để thoát.\n")

    window_name = "Trash AI - Webcam Test (PyTorch)"

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Webcam] Không đọc được frame!")
                break

            frame_count += 1
            elapsed = time.time() - fps_start_time
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_start_time = time.time()

            current_time = time.time()
            if mode_auto and (current_time - last_auto_time) >= AUTO_INTERVAL:
                if mode_api:
                    prediction, confidence, _ = predict_via_api(frame)
                else:
                    prediction, confidence, probs = predict_local(classifier, frame)

                if prediction not in ("none", "error", "api_offline"):
                    stats[prediction] = stats.get(prediction, 0) + 1
                    label_vi = LABEL_MAP_VI.get(prediction, prediction)
                    emoji = LABEL_EMOJI.get(prediction, "")
                    print(f"  [AUTO] {emoji} {label_vi} — {confidence * 100:.1f}%")

                last_auto_time = current_time

            display_frame = draw_ui(
                frame.copy(), prediction, confidence, probs,
                stats, mode_auto, mode_api, fps
            )

            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                print("\n[Webcam] Đang thoát...")
                break

            elif key == ord(' '):
                print("[Webcam] Đang phân loại...")
                if mode_api:
                    prediction, confidence, _ = predict_via_api(frame)
                else:
                    prediction, confidence, probs = predict_local(classifier, frame)

                if prediction not in ("none", "error", "api_offline"):
                    stats[prediction] = stats.get(prediction, 0) + 1
                    label_vi = LABEL_MAP_VI.get(prediction, prediction)
                    emoji = LABEL_EMOJI.get(prediction, "")
                    print(f"  📸 Kết quả: {emoji} {label_vi} — Confidence: {confidence * 100:.1f}%")
                    if probs:
                        for cls, p in sorted(probs.items(), key=lambda x: -x[1]):
                            print(f"     {cls}: {p * 100:.1f}%")
                elif prediction == "api_offline":
                    print("  ❌ API Server không phản hồi!")
                else:
                    print("  ⚠️ Không thể phân loại.")

            elif key == ord('c'):
                mode_auto = not mode_auto
                status = "BẬT" if mode_auto else "TẮT"
                print(f"[Webcam] Auto mode: {status}")
                last_auto_time = current_time

            elif key == ord('a'):
                mode_api = not mode_api
                status = "API Server" if mode_api else "Local PyTorch"
                print(f"[Webcam] Inference mode: {status}")

            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                save_path = os.path.join(UPLOADS_DIR, f"webcam_{timestamp}.jpg")
                cv2.imwrite(save_path, frame)
                print(f"[Webcam] 💾 Đã lưu: {save_path}")

            elif key == ord('r'):
                stats = dict.fromkeys(LABELS, 0)
                prediction = None
                confidence = 0.0
                probs = {}
                print("[Webcam] 🔄 Đã reset!")

    except KeyboardInterrupt:
        print("\n[Webcam] Ctrl+C, đang thoát...")

    finally:
        cap.release()
        cv2.destroyAllWindows()

        total = sum(stats.values())
        print("\n" + "=" * 40)
        print("  THỐNG KÊ PHIÊN TEST")
        print("=" * 40)
        if total > 0:
            for cls in LABELS:
                count = stats.get(cls, 0)
                pct = count / total * 100 if total > 0 else 0
                emoji = LABEL_EMOJI.get(cls, "")
                label_vi = LABEL_MAP_VI.get(cls, cls)
                print(f"  {emoji} {label_vi}: {count} ({pct:.1f}%)")
            print(f"  ──────────────────")
            print(f"  Tổng: {total} lần phân loại")
        else:
            print("  Chưa phân loại lần nào.")
        print("=" * 40)


if __name__ == "__main__":
    main()
