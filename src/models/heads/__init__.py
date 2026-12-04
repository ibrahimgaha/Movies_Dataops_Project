"""Tete de classification multi-etiquettes adaptee aux genres multiples."""
from __future__ import annotations

from torch import nn


class MultiLabelHead(nn.Module):
    """Sortie logits, entrainee par BCE ponderee si les classes sont desequilibrees."""

    kind = "multilabel"

    def __init__(self, in_dim, num_classes, dropout=0.1):
        super().__init__()
        self.num_classes = int(num_classes)
        self.layers = nn.Sequential(
            nn.LayerNorm(int(in_dim)),
            nn.Linear(int(in_dim), int(in_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(in_dim), self.num_classes),
        )

    def forward(self, representation):
        return self.layers(representation)

    def loss(self, logits, targets, positive_weight=None):
        return nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=positive_weight)


def build_head(kind, in_dim, num_classes, dropout=0.1):
    if kind != "multilabel":
        raise ValueError(f"Tete inconnue : {kind!r}")
    return MultiLabelHead(in_dim, num_classes, dropout)
