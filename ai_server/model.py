
import os
import sys

# Reconfigure stdout to use UTF-8 on Windows
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

# Lấy đường dẫn tuyệt đối
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "trash_classifier.pth")
BEST_MODEL_PATH = os.path.join(BASE_DIR, "model", "best_trash_classifier.pth")
LABELS_PATH = os.path.join(BASE_DIR, "model", "labels.txt")

# Ngưỡng confidence tối thiểu — dưới ngưỡng này sẽ phân vào ngăn "Khác"
CONFIDENCE_THRESHOLD = 0.6

# Từ điển nhãn tiếng Việt tương ứng
LABEL_MAP_VI = {
    "metal": "Kim Loại 🥫",
    "paper": "Giấy 📄",
    "plastic": "Nhựa ♻️",
    "other": "Khác ❓"
}

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class TrashClassifier:
    def __init__(self):
        self.model = None
        self.labels = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.transform = None
        self.img_size = 224

        # Load labels
        if os.path.exists(LABELS_PATH):
            with open(LABELS_PATH, "r") as f:
                self.labels = [line.strip() for line in f.readlines() if line.strip()]
        else:
            self.labels = ["metal", "paper", "plastic"]

        # Setup transform (inference only — no augmentation)
        self.transform = transforms.Compose([
            transforms.Resize(int(self.img_size * 1.14)),  # 256
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        # Load PyTorch model
        model_path = BEST_MODEL_PATH if os.path.exists(BEST_MODEL_PATH) else MODEL_PATH

        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

                # Rebuild model architecture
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

                # Load state dict
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model = self.model.to(self.device)
                self.model.eval()

                # Load normalization values from checkpoint if available
                if 'mean' in checkpoint and 'std' in checkpoint:
                    saved_mean = checkpoint['mean']
                    saved_std = checkpoint['std']
                    self.transform = transforms.Compose([
                        transforms.Resize(int(self.img_size * 1.14)),
                        transforms.CenterCrop(self.img_size),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=saved_mean, std=saved_std),
                    ])

                acc = checkpoint.get('accuracy', 'N/A')
                print(f"[AI Model] ✅ Loaded PyTorch model from: {model_path}")
                print(f"[AI Model] Device: {self.device}, Accuracy: {acc}")
                print(f"[AI Model] Classes: {self.labels}")

            except Exception as e:
                print(f"[AI Model] ❌ Error loading PyTorch model: {str(e)}")
                self.model = None
        else:
            print(f"[AI Model] ⚠️ Model not found at {model_path}")
            print(f"[AI Model] Please run: python ai_server/train/train_model.py")

    def _preprocess_image(self, pil_image):
        """
        Tiền xử lý ảnh NHẤT QUÁN với lúc training.
        Pipeline: RGB → Resize → CenterCrop → ToTensor → Normalize → Batch
        """
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')

        img_tensor = self.transform(pil_image)
        img_tensor = img_tensor.unsqueeze(0)  
        return img_tensor.to(self.device)

    @staticmethod
    def from_opencv_frame(frame):
        """Chuyển đổi frame OpenCV (BGR numpy) sang PIL Image (RGB)"""
        import cv2
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb_frame)

    def predict(self, pil_image):
        """Suy luận phân loại ảnh rác"""
        if self.model is None:
            import random
            pred = random.choice(self.labels + ["other"])
            return pred, 1.0, LABEL_MAP_VI.get(pred, pred)

        try:
            # 1. Tiền xử lý
            img_tensor = self._preprocess_image(pil_image)

            # 2. Inference (no gradient computation)
            with torch.no_grad():
                outputs = self.model(img_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]

            # 3. Get prediction
            confidence, best_idx = torch.max(probabilities, dim=0)
            prediction = self.labels[best_idx.item()]
            confidence = confidence.item()

            # 4. Kiểm tra ngưỡng confidence
            if confidence < CONFIDENCE_THRESHOLD:
                prediction = "other"
                label_vi = LABEL_MAP_VI["other"]
                print(f"[AI Model] Confidence ({confidence:.2f}) < nguong ({CONFIDENCE_THRESHOLD}). Phan loai: Khac")
            else:
                label_vi = LABEL_MAP_VI.get(prediction, prediction)

            return prediction, confidence, label_vi

        except Exception as e:
            print(f"[AI Model] Loi khi inference: {str(e)}")
            return "error", 0.0, "Lỗi phân tích"
