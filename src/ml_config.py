"""Configuration de la Tâche 4 : validation, variantes, graines et traçabilité."""
from __future__ import annotations

import copy
import hashlib
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

from src.settings import PARAMS, ROOT


MODEL_FILE = ROOT / "configs" / "model.yaml"
VARIANTS = ("image", "text", "concat", "late")
SPLITS = ("train", "validation", "test")
VARIANT_MODALITIES = {
    "image": ["image"],
    "text": ["text"],
    "concat": ["image", "text"],
    "late": ["image", "text"],
}
VARIANT_TAGS = {
    "image": "unimodal-image",
    "text": "unimodal-texte",
    "concat": "fusion-retenue",
    "late": "fusion-simple",
}
VARIANT_LABELS = {
    "image": "Unimodal affiche",
    "text": "Unimodal resume",
    "concat": "Fusion concatenation (retenue)",
    "late": "Fusion tardive (simple)",
}
REQUIRED_SECTIONS = ("dataset", "features", "train", "evaluate")


def project_paths(root=None):
    """Résout les chemins de la Tâche 4 depuis la racine du dépôt."""
    root = Path(root or ROOT)
    processed = root / PARAMS["paths"]["processed"]
    return {
        "root": root,
        "processed": processed,
        "learning": processed / PARAMS["dataset"]["index_subdir"],
        "features": root / PARAMS["features"]["dir"],
        "models": root / PARAMS["train"]["checkpoint_dir"],
        "plots": root / PARAMS["evaluate"]["plots_dir"],
        "reports": root / PARAMS["evaluate"]["report_dir"],
        "tracking": root / PARAMS["train"]["mlflow"]["tracking_dir"],
    }


def load_model_config(path=None):
    with Path(path or MODEL_FILE).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(model_path=None, root=None):
    missing = [name for name in REQUIRED_SECTIONS if name not in PARAMS]
    if missing:
        raise ValueError(f"configs/params.yaml : sections manquantes {missing}")
    config = {name: copy.deepcopy(PARAMS[name]) for name in REQUIRED_SECTIONS}
    config["model"] = load_model_config(model_path)
    config["paths"] = project_paths(root)
    validate(config)
    config["model"] = resolve_encoder_mode(config)
    return config


def cached_dimensions(features_dir):
    """Lit les dimensions réelles du cache d'embeddings, s'il existe."""
    summary = Path(features_dir) / "features_summary.json"
    if not summary.is_file():
        return None
    shapes = next(iter(read_json(summary).get("splits", {}).values()), {}).get("shapes", {})
    return {modality: int(values[-1]) for modality, values in shapes.items()}


def resolve_encoder_mode(config):
    """Encodeurs figés : l'entraînement consomme le cache produit par l'étape features."""
    model = copy.deepcopy(config["model"])
    if not config["features"]["use_cache"]:
        return model
    dimensions = cached_dimensions(config["paths"]["features"])
    if not dimensions:
        raise SystemExit(
            "features.use_cache est actif mais data/features est vide. Exécuter l'étape features."
        )
    for modality in model["modalities"]:
        if modality not in dimensions:
            raise SystemExit(f"Cache d'embeddings incomplet pour la modalité {modality}.")
        model["encoders"][modality] = "precomputed"
    return model


def validate(config):
    model, dataset, train = config["model"], config["dataset"], config["train"]
    modalities = model.get("modalities") or []
    if not modalities:
        raise ValueError("configs/model.yaml : aucune modalité déclarée")
    unknown = set(modalities) - {"image", "text"}
    if unknown:
        raise ValueError(f"configs/model.yaml : modalités inconnues {sorted(unknown)}")
    for modality in modalities:
        if modality not in model.get("encoders", {}):
            raise ValueError(f"configs/model.yaml : encodeur absent pour {modality}")
    if model.get("fusion", {}).get("name") not in {"concat", "late"}:
        raise ValueError("configs/model.yaml : fusion inconnue, attendu concat ou late")
    fractions = float(dataset["val_fraction"]) + float(dataset["test_fraction"])
    if not 0 < fractions < 1:
        raise ValueError("configs/params.yaml : fractions de validation et de test invalides")
    if int(train["epochs"]) < 1 or int(train["batch_size"]) < 1:
        raise ValueError("configs/params.yaml : epochs et batch_size doivent être positifs")
    if int(dataset["max_labels"]) < 1:
        raise ValueError("configs/params.yaml : max_labels doit être positif")


def variant_model_config(model, variant):
    """Surcharge la configuration figée par la variante comparée (parties B et C)."""
    if variant not in VARIANTS:
        raise ValueError(f"variante inconnue {variant!r}, attendu {VARIANTS}")
    merged = copy.deepcopy(model)
    merged["modalities"] = list(VARIANT_MODALITIES[variant])
    merged["fusion"]["name"] = "late" if variant == "late" else "concat"
    return merged


def set_seed(seed, deterministic=True, threads=None):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if threads:
        torch.set_num_threads(int(threads))
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def flatten(config, prefix=""):
    """Aplatit une configuration imbriquée pour le suivi MLflow."""
    flat = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        elif isinstance(value, (list, tuple)):
            flat[name] = json.dumps(list(value))
        else:
            flat[name] = value if isinstance(value, (int, float, str, bool)) else str(value)
    return flat


def file_digest(path):
    digest = hashlib.sha256()
    path = Path(path)
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision(root=None):
    """Retourne le commit Git courant, vide hors dépôt Git."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(root or ROOT),
            capture_output=True, text=True, check=False, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
