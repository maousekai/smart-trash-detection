"""Shared architecture and preprocessing for training and deployment."""
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models

ARCHITECTURES = ("resnet18", "mobilenet_v3_small", "alexnet")
IMAGE_SIZE = 224


def backbone(name, pretrained):
    weights = "IMAGENET1K_V1" if pretrained else None
    model = models.get_model(name, weights=weights)
    if name == "resnet18":
        width = model.fc.in_features
        model.fc = nn.Identity()
    else:
        width = model.classifier[-1].in_features
        model.classifier[-1] = nn.Identity()
    return model.eval(), width


def classification_head(width, classes):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256),
                         nn.GELU(), nn.Dropout(.25), nn.Linear(256, classes))


def normalize(batch):
    x = batch.permute(0, 3, 1, 2).float().div_(255)
    mean = x.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = x.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return x.sub_(mean).div_(std)


def image_batch(image):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resized = rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return normalize(torch.from_numpy(np.array(resized)).unsqueeze(0))
