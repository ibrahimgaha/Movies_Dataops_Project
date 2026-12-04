"""Encodeur image : CNN preentraine suivi d'une projection."""
from __future__ import annotations

from torch import nn


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EMBEDDING_DIMS = {"resnet18": 512, "resnet50": 2048}


class ResNetImageEncoder(nn.Module):
    def __init__(self, name="resnet18", out_dim=256, dropout=0.0, pretrained=True):
        super().__init__()
        from torchvision import models

        builder = getattr(models, name)
        weights = "DEFAULT" if pretrained else None
        try:
            backbone = builder(weights=weights)
        except Exception:
            # Sans acces au depot de poids, l'encodeur reste utilisable et non preentraine.
            backbone = builder(weights=None)
            self.pretrained = False
        else:
            self.pretrained = bool(pretrained)
        self.in_dim = EMBEDDING_DIMS[name]
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Linear(self.in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )

    def forward(self, images):
        mean = images.new_tensor(MEAN).view(1, 3, 1, 1)
        std = images.new_tensor(STD).view(1, 3, 1, 1)
        return self.projection(self.backbone((images - mean) / std))
