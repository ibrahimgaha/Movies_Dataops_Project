"""Entrainement de fumee CPU : donnees synthetiques, embeddings aleatoires, une epoque."""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image


LABELS = ["Drama", "Comedy", "Action", "Horror"]
MOVIES = 18


def build_fixture(root):
    """Ecrit un index, un cache d'embeddings et des affiches minimales."""
    learning = root / "data/processed/ml"
    features = root / "data/features"
    posters = root / "data/raw/posters"
    for folder in (learning, features, posters):
        folder.mkdir(parents=True, exist_ok=True)
    records = []
    generator = np.random.default_rng(42)
    for split in ("train", "validation", "test"):
        ids = [f"{split}{index}" for index in range(MOVIES)]
        for position, movie_id in enumerate(ids):
            name = f"{position}.png"
            Image.new("RGB", (16, 20), (40 + position, 90, 150)).save(posters / name)
            chosen = [LABELS[position % len(LABELS)]]
            if position % 3 == 0:
                chosen.append(LABELS[(position + 1) % len(LABELS)])
            records.append({
                "movie_id": movie_id, "imdb_id": f"tt{movie_id:0>7}", "title": movie_id,
                "overview": "film sombre avec espoir", "image_relpath": f"data/raw/posters/{name}",
                "year": "2000", "vote_bucket": "4",
                "genres": json.dumps([{"name": label} for label in chosen]),
                "split": split,
                "labels": json.dumps([1.0 if label in chosen else 0.0 for label in LABELS]),
            })
        np.savez_compressed(
            features / f"{split}.npz", ids=np.asarray(ids, dtype=object),
            image_embeddings=generator.normal(size=(MOVIES, 16)).astype(np.float32),
            text_embeddings=generator.normal(size=(MOVIES, 16)).astype(np.float32),
        )
    pd.DataFrame(records).to_csv(learning / "index.csv", index=False, encoding="utf-8")
    (learning / "splits.json").write_text(
        json.dumps({"labels": LABELS, "movies_per_split": {"train": MOVIES,
                                                           "validation": MOVIES, "test": MOVIES}}),
        encoding="utf-8")
    summary = {"splits": {"train": {"shapes": {"image": [MOVIES, 16], "text": [MOVIES, 16]}}}}
    (features / "features_summary.json").write_text(json.dumps(summary), encoding="utf-8")


MINIMAL_PARAMS = {
    "paths": {"movies": "data/raw/movies_metadata.csv", "ratings": "data/raw/ratings_small.csv",
              "posters": "data/raw/posters", "interim": "data/interim",
              "processed": "data/processed", "reports": "reports"},
    "images": {"width": 224, "height": 224, "seed": 42, "sample_size": 0},
    "quality": {},
    "dataset": {"index_subdir": "ml", "max_labels": 4, "text_length": 8, "image_size": 224,
                "test_fraction": 0.3, "val_fraction": 0.3, "seed": 42, "horizontal_flip": True,
                "flip_probability": 0.5, "num_workers": 0},
    "features": {"use_cache": True, "dir": "data/features"},
    "train": {"epochs": 1, "seeds": [1], "checkpoint_dir": "models", "mlflow": {"enabled": False}},
    "evaluate": {"report_dir": "reports", "plots_dir": "reports/plots"},
}


def ensure_params(root):
    """Ecrit une configuration minimale si le depot n'en fournit pas."""
    config = root / "configs/params.yaml"
    if config.is_file():
        return
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(MINIMAL_PARAMS), encoding="utf-8")


def main():
    # Par defaut, tout est ecrit dans un dossier temporaire : le depot reste intact.
    if len(sys.argv) > 1:
        root = Path(sys.argv[1])
    else:
        root = Path(tempfile.mkdtemp(prefix="smoke-task4-"))
    os.environ.setdefault("MLFLOW_TRACKING_URI", (root / "mlruns").as_uri())
    build_fixture(root)
    sys.path.insert(0, str(root))
    ensure_params(root)
    from src.train import train_variant

    model = {
        "modalities": ["image", "text"],
        "encoders": {"image": "precomputed", "text": "precomputed"},
        "fusion": {"name": "concat", "dim": 16, "dropout": 0.0},
        "modality_dropout": 0.1, "head": "multilabel",
    }
    config = {
        "model": model,
        "dataset": {"text_length": 8, "image_size": 224, "num_workers": 0},
        "features": {"use_cache": True},
        "train": {
            "epochs": 1, "batch_size": 6, "encoder_lr": 1e-4, "fusion_lr": 1e-3, "weight_decay": 0.0,
            "gradient_clip": 1.0, "scheduler_patience": 1, "early_stopping_patience": 2,
            "class_weighting": True, "num_threads": 2, "device": "cpu", "limit_batches": 2,
            "seeds": [1], "mlflow": {"enabled": False, "experiment": "smoke", "tracking_dir": "mlruns"},
        },
        "paths": {
            "root": root, "learning": root / "data/processed/ml", "features": root / "data/features",
            "models": root / "models", "reports": root / "reports", "tracking": root / "mlruns",
        },
    }
    result = train_variant(config, "concat", seed=1, epochs=1)
    assert (root / "models" / "concat_seed1.pt").is_file()
    assert result["history"], "aucune epoque executee"
    assert "f1_macro" in result["test"]
    print(f"Fumee reussie dans {root} : F1 macro = {result['test']['f1_macro']}")


if __name__ == "__main__":
    main()
