"""Assemblage encodeurs + fusion + tete pilote par la configuration (partie C)."""
from __future__ import annotations

import copy

import torch
from torch import nn

from src.models.encoders import build_encoder
from src.models.fusion import build_fusion
from src.models.heads import build_head


class MultimodalModel(nn.Module):
    """Modele sans branche specifique : plusieurs variantes partagent ce code."""

    def __init__(self, cfg, num_classes, raw_dims=None, modalities=None, fusion_name=None,
                 pretrained=True):
        super().__init__()
        model = cfg["model"] if "model" in cfg else cfg
        self.modalities = list(modalities or model["modalities"])
        self.num_classes = int(num_classes)
        fusion = model.get("fusion", {})
        dim = int(fusion.get("dim", 256))
        dropout = float(fusion.get("dropout", 0.1))
        self.modality_dropout = float(model.get("modality_dropout", 0.0))
        self.encoders = nn.ModuleDict({
            modality: build_encoder(model["encoders"][modality], modality, dim, raw_dims, dropout, pretrained)
            for modality in self.modalities
        })
        spec = copy.deepcopy(fusion)
        if fusion_name:
            spec["name"] = fusion_name
        self.fusion = build_fusion(spec, self.modalities, self.num_classes, dropout)
        self.head = build_head(model.get("head", "multilabel"), dim, self.num_classes, dropout)
        self.frozen = bool(model.get("freeze_encoders", False))
        if self.frozen:
            self.freeze_encoders(pretrained)

    def freeze_encoders(self, frozen=True):
        for encoder in self.encoders.values():
            for parameter in encoder.parameters():
                parameter.requires_grad = not frozen
        self.frozen = bool(frozen)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            # Un encodeur fige garde BatchNorm en inference.
            for encoder in self.encoders.values():
                encoder.eval()
        return self

    def encode(self, inputs, mask=None):
        """Encode chaque modalite ; une modalite entierement absente devient un zero."""
        representations = {}
        for modality in self.modalities:
            value = inputs[modality]
            if value is None:
                representations[modality] = self._zero_representation(
                    inputs, mask, modality)
            elif isinstance(value, dict):
                representations[modality] = self.encoders[modality](**value)
            else:
                representations[modality] = self.encoders[modality](value)
        return representations

    def _zero_representation(self, inputs, mask, modality):
        """Reutilise la forme produite par un autre encodeur pour un lot entier absent."""
        for other in self.modalities:
            if other != modality and inputs[other] is not None:
                value = inputs[other]
                with torch.no_grad():
                    shape = (self.encoders[other](**value) if isinstance(value, dict)
                             else self.encoders[other](value)).shape
                return torch.zeros(shape)
        raise ValueError(f"Aucune representation disponible pour le lot ({modality} absent).")

    def forward(self, inputs, mask, generator=None, drop_modalities=True):
        masks = {modality: mask[modality].bool() for modality in self.modalities}
        if self.training and drop_modalities and self.modality_dropout > 0:
            for modality in self.modalities:
                roll = torch.rand(masks[modality].shape, generator=generator)
                masks[modality] = masks[modality] & roll.ge(self.modality_dropout)
        representations = self.encode(inputs, masks)
        fused = self.fusion(representations, masks)
        logits = fused if getattr(self.fusion, "name", "") == "late" else self.head(fused)
        return {"logits": logits, "representations": representations, "masks": masks}

    def loss(self, outputs, targets, positive_weight=None):
        return self.head.loss(outputs["logits"], targets, positive_weight)

    def parameter_groups(self, encoder_lr, fusion_lr):
        """Taux differencies entre encodeurs eventuellement figes et modules appris."""
        encoders = [p for p in self.encoders.parameters() if p.requires_grad]
        heads = [p for p in list(self.fusion.parameters()) + list(self.head.parameters()) if p.requires_grad]
        groups = [{"params": heads, "lr": fusion_lr, "name": "fusion"}]
        if encoders:
            groups.insert(0, {"params": encoders, "lr": encoder_lr, "name": "encoders"})
        return groups

    def count_parameters(self, trainable_only=False):
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only))
