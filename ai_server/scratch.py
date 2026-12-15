"""Seven-class networks. Both constructors initialize every layer from scratch."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

if __package__:
    from .taxonomy import LABELS
else:
    from taxonomy import LABELS

NAMES = ("resnet18", "mobilenet_v3_small")
OUT = Path(__file__).resolve().parent / "model" / "colab"
SIZE = 64


class BasicBlock(nn.Module):
    """ResNet basic block with a projection when the shape changes."""
    def __init__(self, source, width, stride=1):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(source, width, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width))
        self.skip = nn.Identity() if stride == 1 and source == width else nn.Sequential(
            nn.Conv2d(source, width, 1, stride=stride, bias=False), nn.BatchNorm2d(width))

    def forward(self, x):
        return torch.relu(self.branch(x) + self.skip(x))


class SqueezeExcitation(nn.Module):
    def __init__(self, width):
        super().__init__()
        reduced = max(8, (width // 4 + 4) // 8 * 8)
        if reduced < .9 * (width // 4):
            reduced += 8
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, reduced, 1),
            nn.ReLU(inplace=True), nn.Conv2d(reduced, width, 1), nn.Hardsigmoid())

    def forward(self, x):
        return x * self.gate(x)


class InvertedResidual(nn.Module):
    """Expand, depthwise filter, optionally recalibrate channels, then project."""
    def __init__(self, source, kernel, hidden, width, use_se, use_hs, stride):
        super().__init__()
        self.shortcut = stride == 1 and source == width
        act = nn.Hardswish if use_hs else nn.ReLU
        layers = []
        if hidden != source:
            layers.extend([nn.Conv2d(source, hidden, 1, bias=False),
                           nn.BatchNorm2d(hidden), act(inplace=True)])
        layers.extend([nn.Conv2d(hidden, hidden, kernel, stride, kernel // 2,
                                 groups=hidden, bias=False),
                       nn.BatchNorm2d(hidden), act(inplace=True)])
        if use_se:
            layers.append(SqueezeExcitation(hidden))
        layers.extend([nn.Conv2d(hidden, width, 1, bias=False), nn.BatchNorm2d(width)])
        self.branch = nn.Sequential(*layers)

    def forward(self, x):
        y = self.branch(x)
        return x + y if self.shortcut else y


def mobilenet_v3_small():
    # kernel, expansion, output, squeeze-excitation, hard-swish, stride
    specs = [
        (3, 16, 16, True, False, 2),
        (3, 72, 24, False, False, 2),
        (3, 88, 24, False, False, 1),
        (5, 96, 40, True, True, 2),
        (5, 240, 40, True, True, 1),
        (5, 240, 40, True, True, 1),
        (5, 120, 48, True, True, 1),
        (5, 144, 48, True, True, 1),
        (5, 288, 96, True, True, 2),
        (5, 576, 96, True, True, 1),
        (5, 576, 96, True, True, 1),
    ]
    layers = [nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16),
              nn.Hardswish(inplace=True)]
    channels = 16
    for spec in specs:
        layers.append(InvertedResidual(channels, *spec))
        channels = spec[2]
    return nn.Sequential(*layers, nn.Conv2d(channels, 576, 1, bias=False),
                         nn.BatchNorm2d(576), nn.Hardswish(inplace=True),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(576, 1024),
                         nn.Hardswish(inplace=True), nn.Dropout(.2), nn.Linear(1024, len(LABELS)))


def build(name):
    if name == "mobilenet_v3_small":
        return mobilenet_v3_small()
    if name != "resnet18":
        raise ValueError(f"Unknown network: {name}")
    # ResNet-18 (2, 2, 2, 2), quarter-width, small-image stem without max pooling.
    layers = [nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
              nn.BatchNorm2d(16), nn.ReLU(inplace=True)]
    channels = 16
    for i, width in enumerate((16, 32, 64, 128)):
        layers.extend([BasicBlock(channels, width, 1 if i == 0 else 2),
                       BasicBlock(width, width)])
        channels = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(.2), nn.Linear(channels, len(LABELS)))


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
