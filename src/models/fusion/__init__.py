"""Fusions interchangeables : concatenation (retenue) et tardive (simple)."""
from __future__ import annotations

import torch
from torch import nn


class ConcatFusion(nn.Module):
    """Concatene les representations, remplace une modalite absente puis projette.

    z = f( [x_image ; x_texte] ) ou x_m = h_m si present, sinon t_m (jeton appris).
    La porte g = sigmoid(Wg z_in) module la contribution des modalites.
    """

    name = "concat"

    def __init__(self, modalities, dim, dropout=0.1):
        super().__init__()
        self.modalities = list(modalities)
        self.dim = int(dim)
        self.missing_tokens = nn.Parameter(torch.zeros(len(self.modalities), self.dim))
        width = self.dim * len(self.modalities)
        self.projection = nn.Sequential(
            nn.Linear(width, self.dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.gate = nn.Sequential(nn.Linear(width, self.dim), nn.Sigmoid())
        nn.init.normal_(self.missing_tokens, std=0.02)

    def forward(self, representations, masks):
        joined = []
        for index, modality in enumerate(self.modalities):
            tensor = representations[modality]
            token = self.missing_tokens[index].to(tensor.dtype).expand_as(tensor)
            present = masks[modality].unsqueeze(-1)
            joined.append(torch.where(present, tensor, token))
        concatenated = torch.cat(joined, dim=-1)
        return self.projection(concatenated) * self.gate(concatenated)


class LateFusion(nn.Module):
    """Fusion tardive : une prediction par modalite, moyennee par le masque."""

    name = "late"

    def __init__(self, modalities, dim, num_classes, dropout=0.1):
        super().__init__()
        self.modalities = list(modalities)
        self.dim = int(dim)
        self.num_classes = int(num_classes)
        self.predictions = nn.ModuleDict({
            modality: nn.Sequential(
                nn.Linear(self.dim, self.dim),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(self.dim, self.num_classes),
            )
            for modality in self.modalities
        })
        self.missing_tokens = nn.Parameter(torch.zeros(len(self.modalities), self.dim))

    def forward(self, representations, masks):
        logits, weights = [], []
        for index, modality in enumerate(self.modalities):
            tensor = representations[modality]
            token = self.missing_tokens[index].to(tensor.dtype).expand_as(tensor)
            present = masks[modality]
            logits.append(self.predictions[modality](torch.where(present.unsqueeze(-1), tensor, token)))
            weights.append(present)
        stacked = torch.stack(logits, dim=1)
        weight = torch.stack(weights, dim=1).to(stacked.dtype).unsqueeze(-1)
        total = weight.sum(dim=1)
        mean = (stacked * weight).sum(dim=1) / total.clamp(min=1.0)
        # Sans aucune modalite, la sortie nulle represente une prediction neutre.
        return torch.where(total > 0, mean, torch.zeros_like(mean))


def build_fusion(spec, modalities, num_classes, dropout=0.1):
    name = spec.get("name")
    dim = int(spec.get("dim", 256))
    if name == "concat":
        return ConcatFusion(modalities, dim, dropout)
    if name == "late":
        return LateFusion(modalities, dim, num_classes, dropout)
    raise ValueError(f"Fusion inconnue : {name!r}")
