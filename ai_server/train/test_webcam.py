"""
Test Webcam — Nhận diện rác trực tiếp trên camera laptop (PyTorch)
====================================================================
Sử dụng model PyTorch EfficientNet-B0 đã train để nhận diện rác qua webcam.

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

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Reconfigure stdout to use UTF-8 on Windows
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

# ────────────────────────────────────────
# CẤU HÌNH
# ────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
MODEL_PATH = os.path.join(MODEL_DIR, "best_trash_classifier.pth")
FALLBACK_MODEL_PATH = os.path.join(MODEL_DIR, "trash_classifier.pth")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.txt")

# Server API
API_URL = "http://localhost:5000/predict"

# Ngưỡng confidence
CONFIDENCE_THRESHOLD = 0.6

# Cấu hình webcam
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
AUTO_INTERVAL = 2.0

# Màu sắc (BGR)
COLORS = {
    "metal":   (0, 165, 255),
    "paper":   (255, 200, 0),
    "plastic": (0, 255, 100),
    "other":   (128, 128, 128),
    "none":    (200, 200, 200)
}

LABEL_MAP_VI = {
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

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class PyTorchClassifier:
    """Bộ phân loại PyTorch cho test webcam"""

    def __init__(self):
        self.model = None
        self.labels = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.transform = None
        self.img_size = 224

        print(f"[Webcam] Device: {self.device}")
        if torch.cuda.is_available():
            print(f"[Webcam] GPU: {torch.cuda.get_device_name(0)}")

        # Load labels
        if os.path.exists(LABELS_PATH):
            with open(LABELS_PATH, "r") as f:
                self.labels = [line.strip() for line in f.readlines() if line.strip()]
            print(f"[Webcam] Đã load labels: {self.labels}")
        else:
            self.labels = ["metal", "paper", "plastic"]
            print(f"[Webcam] Dùng labels mặc định: {self.labels}")

        # Setup transform
        self.transform = transforms.Compose([
            transforms.Resize(int(self.img_size * 1.14)),
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        # Load model
        model_path = MODEL_PATH if os.path.exists(MODEL_PATH) else FALLBACK_MODEL_PATH

        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

                self.model = models.efficientnet_b0(weights=None)
                num_classes = len(self.labels)
                in_features = self.model.classifier[1].in_features
                self.model.classifier = nn.Sequential(
                    nn.Dropout(p=0.3, inplace=True),
                    nn.Linear(in_features, 256),
                    nn.ReLU(inplace=True),
                    nn.BatchNorm1d(256),
                    nn.Dropout(p=0.2),
                    nn.Linear(256, num_classes)
                )

                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model = self.model.to(self.device)
                self.model.eval()

                # Load normalization from checkpoint
                if 'mean' in checkpoint and 'std' in checkpoint:
                    self.transform = transforms.Compose([
                        transforms.Resize(int(self.img_size * 1.14)),
                        transforms.CenterCrop(self.img_size),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=checkpoint['mean'], std=checkpoint['std']),
                    ])

                acc = checkpoint.get('accuracy', 'N/A')
                print(f"[Webcam] ✅ Model loaded! Accuracy: {acc}")
            except Exception as e:
                print(f"[Webcam] ❌ Error loading model: {str(e)}")
        else:
            print(f"[Webcam] ⚠️ Model not found at {model_path}")
            print(f"[Webcam] Run: python ai_server/train/train_model.py")

    def predict(self, frame):
        """Phân loại ảnh từ frame OpenCV (BGR)"""
        if self.model is None:
            return "none", 0.0, {}

        try:
            # BGR → RGB → PIL
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)

            # Transform
            img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

            # Inference
            with torch.no_grad():
                outputs = self.model(img_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]

            # Get results
            confidence, best_idx = torch.max(probabilities, dim=0)
            prediction = self.labels[best_idx.item()]
            confidence = confidence.item()

            # All class probabilities
            probs = {self.labels[i]: float(probabilities[i]) for i in range(len(self.labels))}

            # Threshold check
            if confidence < CONFIDENCE_THRESHOLD:
                prediction = "other"

            return prediction, confidence, probs

        except Exception as e:
            print(f"[Webcam] Lỗi inference: {str(e)}")
            return "none", 0.0, {}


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
    stat_h = 100
    stat_x = w - stat_w - 10
    cv2.rectangle(overlay, (stat_x, 10), (w - 10, 10 + stat_h), (30, 30, 30), -1)
    cv2.rectangle(overlay, (stat_x, 10), (w - 10, 10 + stat_h), (100, 100, 100), 2)

    cv2.putText(overlay, "Thong ke:", (stat_x + 10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    y_stat = 55
    for cls in ["metal", "paper", "plastic", "other"]:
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
    print("  WEBCAM TEST — Nhận diện rác bằng AI (PyTorch GPU)")
    print("=" * 60)

    classifier = PyTorchClassifier()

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
    stats = {"metal": 0, "paper": 0, "plastic": 0, "other": 0}
    mode_auto = False
    mode_api = False
    last_auto_time = 0
    fps = 0
    frame_count = 0
    fps_start_time = time.time()

    os.makedirs(UPLOADS_DIR, exist_ok=True)

    print("\n[Webcam] Sẵn sàng! Đưa rác trước camera và nhấn SPACE để phân loại.")
    print("[Webcam] Nhấn 'C' để bật auto mode, 'Q' để thoát.\n")

    window_name = "Trash AI - Webcam Test (PyTorch GPU)"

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
                    prediction, confidence, probs = classifier.predict(frame)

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
                    prediction, confidence, probs = classifier.predict(frame)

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
                stats = {"metal": 0, "paper": 0, "plastic": 0, "other": 0}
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
            for cls in ["metal", "paper", "plastic", "other"]:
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
