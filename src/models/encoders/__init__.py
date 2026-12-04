"""Encodeurs : une representation de dimension d par modalite (partie C.1)."""
from __future__ import annotations

import torch
from torch import nn


class PrecomputedEncoder(nn.Module):
    """Encodeur fige deja execute par l'etape features, relu depuis le cache."""

    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.projection = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.out_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )

    def forward(self, tensor):
        if not torch.is_tensor(tensor):
            raise TypeError("Un encodeur precalcule attend un tenseur d'embeddings.")
        if tensor.shape[-1] != self.in_dim:
            raise ValueError(f"Dimension de cache inattendue : {tuple(tensor.shape)}")
        return self.projection(tensor.float())


def build_encoder(spec, modality, out_dim, raw_dims=None, dropout=0.0, pretrained=True):
    """Instancie l'encodeur nomme par configs/model.yaml."""
    if spec in {"precomputed", "cached"}:
        if not raw_dims or modality not in raw_dims:
            raise ValueError(f"Dimension de cache manquante pour {modality}")
        return PrecomputedEncoder(raw_dims[modality], out_dim, dropout)
    if modality == "image" and spec in {"resnet18", "resnet50"}:
        from src.models.encoders.resnet import ResNetImageEncoder

        return ResNetImageEncoder(spec, out_dim, dropout, pretrained)
    if modality == "text" and spec in {"distilbert", "bert", "minilm"}:
        from src.models.encoders.distilbert import TransformerTextEncoder

        return TransformerTextEncoder(spec, out_dim, dropout, pretrained)
    raise ValueError(f"Encodeur inconnu pour {modality} : {spec!r}")
