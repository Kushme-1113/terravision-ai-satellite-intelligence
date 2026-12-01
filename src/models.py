"""CNN architectures for TerraVision AI: Custom CNN, ResNet-18, and EfficientNet-B0."""

import torch
import torch.nn as nn
from torchvision import models


class EuroSATNet(nn.Module):
    """Custom 3-block CNN built from scratch for Sentinel-2 RGB land-cover classification."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: (B, 3, H, W) -> (B, 32, H/2, W/2)
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: -> (B, 64, H/4, W/4)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: -> (B, 128, H/8, W/8)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def build_model(arch: str, num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    """Instantiate Custom CNN, ResNet-18, or EfficientNet-B0."""
    if arch == "custom_cnn":
        return EuroSATNet(num_classes=num_classes)
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=weights)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
        return m
    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=weights)
        in_f = m.classifier[1].in_features
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, num_classes))
        return m
    raise ValueError(f"Unsupported architecture: {arch}")


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the final spatial convolutional layer for Grad-CAM."""
    if arch == "custom_cnn":
        return model.features[8]  # final Conv2d(64, 128)
    if arch == "resnet18":
        return model.layer4[-1]
    if arch == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unsupported architecture for Grad-CAM: {arch}")
