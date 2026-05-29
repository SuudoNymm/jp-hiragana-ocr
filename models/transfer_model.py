"""Transfer-learning model wrapper for EfficientNet-B0 and ResNet-18 backbones."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights, efficientnet_b0, resnet18


class TransferModel(nn.Module):
    """Fine-tunable classifier built on a pretrained torchvision backbone."""

    VALID_BACKBONES = ("efficientnet_b0", "resnet18")

    def __init__(self, num_classes: int, config: dict) -> None:
        """Build the transfer model with a configurable backbone and classifier head.
        """
        super().__init__()
        self.num_classes = num_classes
        self.backbone_name = config["model"]["backbone"]
        self.dropout = config["model"]["dropout"]
        self.pretrained = config["model"]["pretrained"]

        if self.backbone_name == "efficientnet_b0":
            weights = EfficientNet_B0_Weights.DEFAULT if self.pretrained else None
            self.base = efficientnet_b0(weights=weights)
            self.base.classifier = nn.Sequential(
                nn.Dropout(p=self.dropout),
                nn.Linear(1280, num_classes),
            )
            self._head_module = self.base.classifier
        elif self.backbone_name == "resnet18":
            weights = ResNet18_Weights.DEFAULT if self.pretrained else None
            self.base = resnet18(weights=weights)
            self.base.fc = nn.Sequential(
                nn.Dropout(p=self.dropout),
                nn.Linear(512, num_classes),
            )
            self._head_module = self.base.fc
        else:
            raise ValueError(
                f"Unknown backbone '{self.backbone_name}'. "
                f"Valid options: {', '.join(self.VALID_BACKBONES)}"
            )

    def freeze_backbone(self) -> None:
        """Freeze all parameters except the final classifier head."""
        for param in self.base.parameters():
            param.requires_grad = False
        for param in self._head_module.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all model parameters for full fine-tuning."""
        for param in self.base.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits for the input batch.
        """
        return self.base(x)
