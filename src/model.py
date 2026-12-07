"""Model builder and checkpoint utilities for vidhai (MobileNetV3-Large)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMG_SIZE = 224


def build_mobilenet_v3(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Create a MobileNetV3-Large model adapted to PlantVillage classes."""
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.mobilenet_v3_large(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def get_train_transform(img_size: int = DEFAULT_IMG_SIZE) -> transforms.Compose:
    """Return data augmentation pipeline for leaf training images."""
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.25),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transform(img_size: int = DEFAULT_IMG_SIZE) -> transforms.Compose:
    """Return deterministic preprocessing pipeline for validation and inference."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_target_conv_layer(model: nn.Module) -> nn.Module:
    """Return the final convolutional block of MobileNetV3-Large for Grad-CAM."""
    return model.features[-1]


def load_checkpoint(
    checkpoint_path: Path, device: str = "cpu"
) -> Tuple[nn.Module, list[str], int]:
    """Load trained MobileNetV3-Large checkpoint and class labels."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names: list[str] = ckpt["class_names"]
    img_size: int = int(ckpt.get("img_size", DEFAULT_IMG_SIZE))

    model = build_mobilenet_v3(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names, img_size
