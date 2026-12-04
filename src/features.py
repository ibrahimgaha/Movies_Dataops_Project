"""Etape features : encodeurs figes executes une fois, embeddings versionnes par DVC."""
from __future__ import annotations

import time

import numpy as np
import torch

from src.ml_config import load_model_config, set_seed, write_json
from src.ml_data import SPLITS, MultimodalDataset, load_index, stack_modality
from src.models.encoders.distilbert import MODEL_NAMES, load_local_or_remote


def tokenizer_for(encoder_name):
    from transformers import AutoTokenizer

    return load_local_or_remote(AutoTokenizer.from_pretrained, MODEL_NAMES[encoder_name])


def encode_split(model, dataset, batch_size):
    chunks = {modality: [] for modality in model.modalities}
    ids = []
    start = time.perf_counter()
    for offset in range(0, len(dataset), batch_size):
        batch = [dataset[position] for position in range(offset, min(offset + batch_size, len(dataset)))]
        with torch.no_grad():
            for modality in model.modalities:
                values = [sample["inputs"].get(modality) for sample in batch]
                tensor = stack_modality(modality, values)
                if tensor is None:
                    continue
                present = torch.tensor([value is not None for value in values], dtype=torch.bool)
                encoded = encode_modality(model, modality, tensor)
                encoded = torch.where(present.unsqueeze(-1), encoded, torch.zeros_like(encoded))
                chunks[modality].append(encoded.half())
        ids.extend(sample["movie_id"] for sample in batch)
    arrays = {modality: torch.cat(values).numpy() for modality, values in chunks.items() if values}
    return arrays, ids, time.perf_counter() - start

@torch.no_grad()
def encode_modality(model, modality, tensor):
    """Appelle un encodeur texte avec ses mots-clés, les autres avec le tenseur seul."""
    encoder = model.encoders[modality]
    if isinstance(tensor, dict):
        return encoder(**tensor)
    return encoder(tensor)

def main():
    # Cette etape produit le cache : elle charge toujours les vrais encodeurs.
    config = load_config_without_cache()
    set_seed(config["dataset"]["seed"], deterministic=False, threads=config["train"]["num_threads"])
    from src.models.multimodal import MultimodalModel

    folder = config["paths"]["learning"]
    _, labels = load_index(folder, "train")
    cfg = {**config["model"], "dataset": config["dataset"]}
    model = MultimodalModel(cfg, len(labels), modalities=["image", "text"], fusion_name="concat")
    model.eval()
    output = config["paths"]["features"]
    output.mkdir(parents=True, exist_ok=True)
    summary = {"modalities": list(model.modalities), "dim": int(cfg["fusion"]["dim"]),
               "encoders": dict(cfg["encoders"]), "splits": {}}
    for split in SPLITS:
        dataset = MultimodalDataset(
            folder / "index.csv", cfg, split,
            tokenizer=tokenizer_for(cfg["encoders"]["text"]), root=config["paths"]["root"],
        )
        arrays, ids, elapsed = encode_split(model, dataset, int(config["train"]["batch_size"]))
        np.savez_compressed(output / f"{split}.npz", ids=np.asarray(ids, dtype=object), **{
            f"{modality}_embeddings": values for modality, values in arrays.items()
        })
        summary["splits"][split] = {
            "rows": len(ids), "seconds": round(elapsed, 2),
            "shapes": {modality: list(values.shape) for modality, values in arrays.items()},
        }
    write_json(summary, output / "features_summary.json")
    print(f"features : {summary['splits']}")


def load_config_without_cache():
    """Charge la configuration brute puis force les vrais encodeurs."""
    from src.ml_config import PARAMS, project_paths, validate

    import copy

    config = {name: copy.deepcopy(PARAMS[name]) for name in ("dataset", "features", "train", "evaluate")}
    config["model"] = load_model_config()
    config["paths"] = project_paths()
    validate(config)
    return config

if __name__ == "__main__":
    main()
