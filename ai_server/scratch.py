"""Seven-class networks. Both constructors initialize every layer from scratch."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import shufflenet_v2_x0_5

if __package__:
    from .taxonomy import LABELS
else:
    from taxonomy import LABELS

NAMES = ("shufflenet_v2_x0_5", "mini_vgg")
OUT = Path(__file__).resolve().parent / "model" / "scratch"
SIZE = 64


def build(name):
    if name == NAMES[0]:
        return shufflenet_v2_x0_5(weights=None, num_classes=len(LABELS))
    if name != "mini_vgg":
        raise ValueError(f"Unknown network: {name}")
    # Two small convolutions per stage; global pooling replaces VGG's dense stack.
    layers = []
    channels = 3
    for width in (16, 32, 64, 96):
        for _ in range(2):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(inplace=True)])
            channels = width
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(.25), nn.Linear(channels, len(LABELS)))


def resize(rgb):
    return np.array(rgb.resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def normalize(batch):
    return batch.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)


def image_batch(image):
    # Match prepare.py's cached RGB image before the network-specific resize.
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    cached = rgb.resize((224, 224), Image.Resampling.BILINEAR)
    return normalize(torch.from_numpy(resize(cached))[None])
