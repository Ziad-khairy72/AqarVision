"""ResNet backbone with two classification heads (room type + style)."""
import torch
import torch.nn as nn
from torchvision import models


class RoomStyleNet(nn.Module):
    def __init__(self, n_rooms: int, n_styles: int, arch: str = "resnet50",
                 pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        if arch == "resnet18":
            w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.resnet18(weights=w)
        elif arch == "resnet50":
            w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            self.backbone = models.resnet50(weights=w)
        else:
            raise ValueError("arch must be 'resnet18' or 'resnet50'")
        feat = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.room_head = nn.Linear(feat, n_rooms)
        self.style_head = nn.Linear(feat, n_styles)

    def forward(self, x):
        f = self.drop(self.backbone(x))
        return self.room_head(f), self.style_head(f)

    def freeze_backbone(self, freeze: bool = True):
        for p in self.backbone.parameters():
            p.requires_grad = not freeze