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


def view_logits(net, x, views):
    """Return [views, batch, classes] in the same order for validation and web."""
    if views not in (1, 2, 6):
        raise ValueError("Expected 1, 2 or 6 inference views")
    images = [x]
    if views >= 2:
        images.append(x.flip(-1))
    if views == 6:
        # Small rotations with a slight zoom match the training augmentations.
        for angle in (-8, 8):
            c = np.cos(np.deg2rad(angle)) * .94
            s = np.sin(np.deg2rad(angle)) * .94
            theta = x.new_tensor([[c, -s, 0], [s, c, 0]]).expand(len(x), -1, -1)
            grid = nn.functional.affine_grid(theta, x.shape, align_corners=False)
            rotated = nn.functional.grid_sample(x, grid, padding_mode="reflection",
                                                align_corners=False)
            images.extend((rotated, rotated.flip(-1)))
    batch = torch.cat(images).contiguous(memory_format=torch.channels_last)
    return net(batch).view(views, len(x), len(LABELS))


def combine_views(logits, policy):
    """Undo part of the balanced sampler's prior shift, as chosen on validation."""
    mean = logits[:policy["views"]].mean(dim=0)
    bias = mean.new_tensor(policy["bias"])
    return (mean + bias).softmax(dim=1)
