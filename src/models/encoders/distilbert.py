"""Encodeur texte : Transformer preentraine, moyenne ponderee par le masque."""
from __future__ import annotations

from torch import nn


MODEL_NAMES = {
    "distilbert": "distilbert-base-uncased",
    "bert": "bert-base-uncased",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
}
EMBEDDING_DIMS = {"distilbert": 768, "bert": 768, "minilm": 384}


def load_local_or_remote(loader, name, pretrained=True):
    """Privilegie le cache local, puis echoue clairement sans reseau."""
    if not pretrained:
        from transformers import AutoConfig

        return loader(AutoConfig.from_pretrained(name))
    try:
        return loader(name, local_files_only=True)
    except Exception:
        return loader(name)


class TransformerTextEncoder(nn.Module):
    def __init__(self, name="distilbert", out_dim=256, dropout=0.0, pretrained=True):
        super().__init__()
        from transformers import AutoModel

        self.model_name = MODEL_NAMES[name]
        self.in_dim = EMBEDDING_DIMS[name]
        self.backbone = load_local_or_remote(AutoModel.from_pretrained, self.model_name, pretrained)
        self.pretrained = bool(pretrained)
        self.projection = nn.Sequential(
            nn.Linear(self.in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        weights = attention_mask.float().unsqueeze(-1)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self.projection(pooled)
