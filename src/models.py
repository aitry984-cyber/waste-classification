"""Model definitions.

* ``BaselineCNN``  - a small 4-block CNN trained from scratch (baseline).
* ``build_resnet18`` - torchvision ResNet-18 with a new 6-way head; optionally
  ImageNet-pretrained and optionally with a frozen backbone (improved model).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """Two 3x3 conv-BN-ReLU layers followed by 2x2 max-pooling."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class BaselineCNN(nn.Module):
    """4 conv blocks (32-64-128-256 channels) -> global average pool -> dropout -> FC.

    Input 3x224x224 -> 256x14x14 feature map -> 256-d vector -> num_classes logits.
    """

    def __init__(self, num_classes: int = 6, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3, 32), _conv_block(32, 64),
            _conv_block(64, 128), _conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(256, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_resnet18(num_classes: int = 6, pretrained: bool = True,
                   freeze_backbone: bool = False, dropout: float = 0.2) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    if freeze_backbone:
        for p in net.parameters():
            p.requires_grad = False
    net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(net.fc.in_features, num_classes))
    return net


def build_model(name: str, num_classes: int = 6, pretrained: bool = True,
                freeze_backbone: bool = False) -> nn.Module:
    if name == "baseline_cnn":
        return BaselineCNN(num_classes)
    if name == "resnet18":
        return build_resnet18(num_classes, pretrained, freeze_backbone)
    raise ValueError(f"Unknown model '{name}'. Choose 'baseline_cnn' or 'resnet18'.")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
