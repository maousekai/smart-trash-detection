"""
Train Model — PyTorch + GPU CUDA
=================================
Huấn luyện model phân loại rác (metal, paper, plastic) sử dụng:
- EfficientNet-B0 (pretrained ImageNet) via torchvision
- Mixed Precision (AMP) — tăng tốc 2-3x trên GPU NVIDIA
- CosineAnnealingWarmRestarts scheduler
- Label Smoothing CrossEntropyLoss
- Weighted sampling cho data mất cân bằng
- Data augmentation mạnh

Output: best_trash_classifier.pth, labels.txt, training_curves.png, confusion_matrix.png
"""

import os
import sys
import time
import copy
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast
from torchvision import datasets, transforms, models

from sklearn.metrics import classification_report, confusion_matrix

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Reconfigure stdout to use UTF-8 on Windows
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

# ────────────────────────────────────────
# GPU DETECTION
# ────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
    GPU_NAME = torch.cuda.get_device_name(0)
    VRAM = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[AI Train] 🚀 GPU detected: {GPU_NAME} ({VRAM:.1f} GB VRAM)")
    print(f"[AI Train] 🚀 CUDA version: {torch.version.cuda}")
    USE_AMP = True  # Mixed Precision
else:
    DEVICE = torch.device('cpu')
    print("[AI Train] ⚠️ No GPU found, training on CPU (slower)")
    USE_AMP = False

print(f"[AI Train] Device: {DEVICE}")

# ────────────────────────────────────────
# CONFIGURATION
# ────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "model")

CLASSES = ["metal", "paper", "plastic"]
IMG_SIZE = 224
BATCH_SIZE = 32  # RTX 3050 4GB can handle 32 with EfficientNet-B0

# Hyperparameters
STAGE1_EPOCHS = 10       # Stage 1: warm-up classifier head
STAGE2_EPOCHS = 20       # Stage 2: fine-tune top layers
STAGE1_LR = 1e-3
STAGE2_LR = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1

# Workers for DataLoader (Windows needs 0 or small number, 2 works best here)
NUM_WORKERS = 2 if sys.platform.startswith('win') else 4

# ImageNet normalization values
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.8, 1.2)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(30),
    transforms.ColorJitter(
        brightness=0.4,
        contrast=0.4,
        saturation=0.3,
        hue=0.1
    ),
    transforms.RandomGrayscale(p=0.05),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=10),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
])

val_transforms = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.14)),  # 256
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def check_dataset():
    """Check dataset existence and image counts"""
    print("=" * 60)
    print("[AI Train] Đang kiểm tra dữ liệu huấn luyện...")
    class_counts = {}

    for cls in CLASSES:
        cls_dir = os.path.join(DATASET_DIR, cls)
        if not os.path.exists(cls_dir):
            os.makedirs(cls_dir, exist_ok=True)
            class_counts[cls] = 0
        else:
            files = [f for f in os.listdir(cls_dir)
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
            class_counts[cls] = len(files)

    # Check minimum data
    for cls, count in class_counts.items():
        if count < 5:
            print(f"[AI Train] LỖI: {cls} chỉ có {count} ảnh (cần >= 5)!")
            sys.exit(1)

    total = sum(class_counts.values())
    print(f"\n{'Loại rác':<12} {'Số ảnh':>8} {'Tỷ lệ':>8}")
    print("-" * 30)
    for cls in CLASSES:
        pct = class_counts[cls] / total * 100
        print(f"  {cls:<10} {class_counts[cls]:>6}   {pct:>5.1f}%")
    print("-" * 30)
    print(f"  {'TỔNG':<10} {total:>6}")
    print("=" * 60)
    return class_counts


def create_data_loaders():
    """Create train/val data loaders with weighted sampling"""
    print("\n[AI Train] Tạo DataLoader với augmentation mạnh...")

    # Full dataset for splitting
    full_dataset = datasets.ImageFolder(DATASET_DIR)

    # Split indices 80/20
    total_size = len(full_dataset)
    indices = list(range(total_size))
    np.random.seed(42)
    np.random.shuffle(indices)
    split = int(0.8 * total_size)
    train_indices = indices[:split]
    val_indices = indices[split:]

    # Create subset datasets with different transforms
    train_dataset = DatasetSubset(full_dataset, train_indices, train_transforms)
    val_dataset = DatasetSubset(full_dataset, val_indices, val_transforms)

    # Weighted sampler for class imbalance
    train_labels = [full_dataset.targets[i] for i in train_indices]
    class_counts = np.bincount(train_labels)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[label] for label in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    # Print class mapping
    class_to_idx = full_dataset.class_to_idx
    print(f"[AI Train] Class mapping: {class_to_idx}")
    print(f"[AI Train] Training samples: {len(train_dataset)}")
    print(f"[AI Train] Validation samples: {len(val_dataset)}")
    print(f"[AI Train] Class distribution (train): {dict(zip(full_dataset.classes, class_counts))}")

    return train_loader, val_loader, class_to_idx


class DatasetSubset(torch.utils.data.Dataset):
    """Custom subset with specific transforms"""
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.dataset[self.indices[idx]]
        if self.transform:
            img = self.transform(img)
        return img, label


def build_model(num_classes=3):
    """Build EfficientNet-B0 with custom classifier head"""
    print("[AI Train] Khởi tạo EfficientNet-B0 (Transfer Learning)...")

    # Load pretrained EfficientNet-B0
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Get the number of input features for the classifier
    in_features = model.classifier[1].in_features

    # Replace classifier with custom head
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(256),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes)
    )

    model = model.to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[AI Train] Total params: {total_params:,}")
    print(f"[AI Train] Trainable params: {trainable_params:,}")

    return model


def freeze_backbone(model):
    """Freeze all backbone layers, only train classifier"""
    for name, param in model.named_parameters():
        if 'classifier' not in name:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[AI Train] Backbone frozen. Trainable params: {trainable:,}")


def unfreeze_top_layers(model, unfreeze_from=5):
    """Unfreeze top N feature blocks for fine-tuning"""
    # EfficientNet-B0 has features[0..8]
    # Unfreeze from block 'unfreeze_from' onwards
    for name, param in model.named_parameters():
        param.requires_grad = False  # Freeze all first

    # Unfreeze classifier
    for param in model.classifier.parameters():
        param.requires_grad = True

    # Unfreeze top feature blocks
    for i in range(unfreeze_from, 9):
        for param in model.features[i].parameters():
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[AI Train] Unfreeze features[{unfreeze_from}:] + classifier. Trainable params: {trainable:,}")


def train_one_epoch(model, loader, criterion, optimizer, scaler, epoch, total_epochs, stage_name):
    """Train for one epoch with AMP"""
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    start_time = time.time()

    for batch_idx, (inputs, labels) in enumerate(loader):
        inputs = inputs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Mixed precision forward pass
        if USE_AMP:
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total_samples += inputs.size(0)

        # Progress bar
        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(loader):
            elapsed = time.time() - start_time
            avg_loss = running_loss / total_samples
            avg_acc = running_corrects / total_samples
            speed = total_samples / elapsed
            print(f"\r  [{stage_name}] Epoch {epoch}/{total_epochs} "
                  f"[{batch_idx+1}/{len(loader)}] "
                  f"loss: {avg_loss:.4f} acc: {avg_acc:.4f} "
                  f"({speed:.0f} img/s)", end="", flush=True)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects / total_samples
    elapsed = time.time() - start_time
    print(f"\r  [{stage_name}] Epoch {epoch}/{total_epochs} — "
          f"Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.4f} "
          f"({elapsed:.1f}s)")

    return epoch_loss, epoch_acc


def validate(model, loader, criterion):
    """Validate model"""
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if USE_AMP:
                with autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels).item()
            total_samples += inputs.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects / total_samples
    return epoch_loss, epoch_acc


def evaluate_model(model, val_loader, class_names, save_dir):
    """Detailed evaluation with confusion matrix and classification report"""
    print("\n" + "=" * 60)
    print("[AI Train] ĐÁNH GIÁ MÔ HÌNH CHI TIẾT")
    print("=" * 60)

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(DEVICE, non_blocking=True)

            if USE_AMP:
                with autocast():
                    outputs = model(inputs)
            else:
                outputs = model(inputs)

            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    y_pred = np.array(all_preds)
    y_true = np.array(all_labels)

    # Classification Report
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\n📊 Classification Report:")
    print(report)

    report_path = os.path.join(save_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("CLASSIFICATION REPORT — Trash Classifier (PyTorch GPU)\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
    print(f"[AI Train] Đã lưu classification report: {report_path}")

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\n📊 Confusion Matrix:")
    print(cm)
    plot_confusion_matrix(cm, class_names, save_dir)

    # Overall accuracy
    accuracy = np.sum(y_pred == y_true) / len(y_true)
    print(f"\n🎯 Validation Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    # Per-class accuracy
    print("\n📈 Accuracy từng loại rác:")
    for i, name in enumerate(class_names):
        mask = y_true == i
        cls_acc = np.sum(y_pred[mask] == i) / np.sum(mask) if np.sum(mask) > 0 else 0
        status = "✅" if cls_acc >= 0.85 else "⚠️"
        print(f"  {status} {name}: {cls_acc:.4f} ({cls_acc * 100:.2f}%)")

    print("=" * 60)
    return accuracy


def plot_training_history(history, save_dir):
    """Plot training curves for both stages"""
    print("[AI Train] Đang tạo biểu đồ training curves...")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_acc']) + 1)
    stage1_end = history.get('stage1_end', 0)

    # Accuracy
    ax1.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
    ax1.plot(epochs, history['val_acc'], 'r-', label='Val Accuracy', linewidth=2)
    if stage1_end > 0:
        ax1.axvline(x=stage1_end, color='gray', linestyle='--', label='Fine-tune Start')
    ax1.set_title('Accuracy qua các Epoch', fontsize=14)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax2.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    if stage1_end > 0:
        ax2.axvline(x=stage1_end, color='gray', linestyle='--', label='Fine-tune Start')
    ax2.set_title('Loss qua các Epoch', fontsize=14)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[AI Train] Đã lưu biểu đồ: {plot_path}")


def plot_confusion_matrix(cm, class_names, save_dir):
    """Plot confusion matrix"""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           title='Confusion Matrix — Ma trận nhầm lẫn',
           ylabel='Nhãn thực tế',
           xlabel='Nhãn dự đoán')

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14)

    plt.tight_layout()
    cm_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[AI Train] Đã lưu confusion matrix: {cm_path}")


def train():
    total_start = time.time()

    # Step 1: Check dataset
    check_dataset()

    # Step 2: Create data loaders
    train_loader, val_loader, class_to_idx = create_data_loaders()

    # Step 3: Build model
    model = build_model(num_classes=len(CLASSES))

    # Step 4: Loss function with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'stage1_end': 0
    }

    best_val_acc = 0.0
    best_model_wts = None
    best_model_path = os.path.join(MODEL_DIR, "best_trash_classifier.pth")

    # AMP scaler
    scaler = GradScaler(enabled=USE_AMP)

    # STAGE 1: Warm-up classifier head
    print(f"\n{'=' * 60}")
    print(f"[AI Train] GIAI ĐOẠN 1: Đóng băng backbone, train classifier head")
    print(f"  - Learning rate: {STAGE1_LR}")
    print(f"  - Epochs: {STAGE1_EPOCHS}")
    print(f"  - Label Smoothing: {LABEL_SMOOTHING}")
    print(f"{'=' * 60}")

    freeze_backbone(model)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=STAGE1_LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=1, eta_min=1e-6
    )

    patience_counter = 0
    patience_limit = 5

    for epoch in range(1, STAGE1_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler,
            epoch, STAGE1_EPOCHS, "Stage1"
        )
        val_loss, val_acc = validate(model, val_loader, criterion)
        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        print(f"           Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} "
              f"(lr={current_lr:.2e})")

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                print(f"[AI Train] Early stopping Stage 1 at epoch {epoch}")
                break

    history['stage1_end'] = len(history['train_acc'])

    # Restore best weights before fine-tuning
    if best_model_wts is not None:
        model.load_state_dict(best_model_wts)
        print(f"[AI Train] Restored best Stage 1 weights (val_acc={best_val_acc:.4f})")
    # STAGE 2: Fine-tune top layers
    print(f"\n{'=' * 60}")
    print(f"[AI Train] GIAI ĐOẠN 2: Fine-tune backbone top layers")
    print(f"  - Unfreeze features[5:]")
    print(f"  - Learning rate: {STAGE2_LR}")
    print(f"  - Epochs: {STAGE2_EPOCHS}")
    print(f"{'=' * 60}")

    unfreeze_top_layers(model, unfreeze_from=5)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=STAGE2_LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=1, eta_min=1e-7
    )

    patience_counter = 0
    patience_limit = 8

    for epoch in range(1, STAGE2_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler,
            epoch, STAGE2_EPOCHS, "Stage2"
        )
        val_loss, val_acc = validate(model, val_loader, criterion)
        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        print(f"           Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} "
              f"(lr={current_lr:.2e})")

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_to_idx': class_to_idx,
                'classes': CLASSES,
                'accuracy': val_acc,
                'img_size': IMG_SIZE,
                'mean': IMAGENET_MEAN,
                'std': IMAGENET_STD,
            }, best_model_path)
            print(f"  💾 Saved best model (val_acc={val_acc:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                print(f"[AI Train] Early stopping Stage 2 at epoch {epoch}")
                break

    # ══════════════════════════════════════════
    # FINAL: Load best weights & evaluate
    # ══════════════════════════════════════════

    # Restore best model
    if best_model_wts is not None:
        model.load_state_dict(best_model_wts)

    # Save final model
    final_model_path = os.path.join(MODEL_DIR, "trash_classifier.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_to_idx': class_to_idx,
        'classes': CLASSES,
        'accuracy': best_val_acc,
        'img_size': IMG_SIZE,
        'mean': IMAGENET_MEAN,
        'std': IMAGENET_STD,
    }, final_model_path)

    # Evaluate
    class_names = list(class_to_idx.keys())
    accuracy = evaluate_model(model, val_loader, class_names, MODEL_DIR)

    # Plot training curves
    plot_training_history(history, MODEL_DIR)

    # Save labels
    labels_path = os.path.join(MODEL_DIR, "labels.txt")
    with open(labels_path, "w") as f:
        for cls in class_names:
            f.write(cls + "\n")
    print(f"[AI Train] Đã tạo labels.txt: {labels_path}")

    # Summary
    total_time = time.time() - total_start
    print("\n" + "=" * 60)
    print("🎉 HUẤN LUYỆN HOÀN THÀNH THÀNH CÔNG!")
    print(f"   ⏱️  Tổng thời gian: {total_time:.1f}s ({total_time/60:.1f} phút)")
    print(f"   🖥️  Device: {DEVICE} ({GPU_NAME if torch.cuda.is_available() else 'CPU'})")
    print(f"   📊 Best Validation Accuracy: {best_val_acc * 100:.2f}%")
    print(f"   📦 Model: {final_model_path}")
    print(f"   📈 Training curves: {os.path.join(MODEL_DIR, 'training_curves.png')}")
    print(f"   📊 Confusion matrix: {os.path.join(MODEL_DIR, 'confusion_matrix.png')}")
    print(f"   📋 Report: {os.path.join(MODEL_DIR, 'classification_report.txt')}")
    print("=" * 60)
    print("\n💡 Bước tiếp theo: Chạy server và test trên web dashboard")
    print("   python ai_server/app.py")


if __name__ == "__main__":
    train()
