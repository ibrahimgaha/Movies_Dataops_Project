"""Tests de la Tâche 4 : dimensions, modalité absente, apprentissage et reproductibilité."""
import json

import numpy as np
import pandas as pd
from PIL import Image
import pytest

# La Tache 4 exige PyTorch et torchvision : la suite reste ignorable sans ces paquets.
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.ml_config import load_model_config, variant_model_config, write_json
from src.ml_data import MultimodalDataset, collate, label_matrix, load_index, training_transforms
from src.ml_metrics import average_precision_score, best_threshold, multilabel_metrics
from src.models.multimodal import MultimodalModel


LABELS = ["Drama", "Comedy", "Action"]
DIM = 16


def write_cache(folder, dataset_folder, dim=DIM):
    """Ecrit un cache d'embeddings synthetique pour tester le mode precomputed."""
    folder.mkdir(parents=True, exist_ok=True)
    write_json({"splits": {"train": {"shapes": {"image": [12, dim], "text": [12, dim]}}}},
               folder / "features_summary.json")
    index = pd.read_csv(dataset_folder / "index.csv", dtype=str, keep_default_na=False)
    for split in ("train", "validation", "test"):
        ids = index.loc[index["split"].eq(split), "movie_id"].tolist()
        generator = np.random.default_rng(len(ids))
        np.savez_compressed(
            folder / f"{split}.npz",
            ids=np.asarray(ids, dtype=object),
            image_embeddings=generator.normal(size=(len(ids), dim)).astype(np.float32),
            text_embeddings=generator.normal(size=(len(ids), dim)).astype(np.float32),
        )
    return folder


def make_index(folder):
    """Petit index synthetique au format exact produit par src.dataset."""
    folder.mkdir(parents=True, exist_ok=True)
    posters = folder / "posters"
    posters.mkdir(exist_ok=True)
    records = []
    for index in range(12):
        image = posters / f"{index}.png"
        Image.new("RGB", (18, 26), (40 + index * 8, 90, 160)).save(image)
        relpath = image.relative_to(folder).as_posix()
        for span, split in enumerate(("train", "validation", "test")):
            movie_id = f"{index + 1000 * span}"
            records.append({
                "movie_id": movie_id,
                "imdb_id": f"tt{movie_id.zfill(7)}",
                "title": f"Film {movie_id}",
                "overview": " ".join(["dark", "night", "city", "love", "war", "hope"][: 3 + index % 4]),
                "image_relpath": relpath,
                "year": str(1980 + index),
                "vote_bucket": str(index % 5),
                "genres": json.dumps([{"name": LABELS[index % 3]}]),
                "split": split,
                "labels": json.dumps([1.0 if position == index % 3 else 0.0 for position in range(3)]),
            })
    pd.DataFrame(records).to_csv(folder / "index.csv", index=False, encoding="utf-8")
    write_json({"labels": LABELS, "movies_per_split": {"train": 12, "validation": 12, "test": 12}},
               folder / "splits.json")
    return folder


@pytest.fixture()
def dataset_folder(tmp_path):
    return make_index(tmp_path / "ml")


@pytest.fixture()
def config(dataset_folder):
    model = {
        "modalities": ["image", "text"],
        "encoders": {"image": "precomputed", "text": "precomputed"},
        "fusion": {"name": "concat", "dim": DIM, "dropout": 0.0},
        "modality_dropout": 0.1,
        "head": "multilabel",
    }
    return {
        "model": model,
        "dataset": {"text_length": 6, "image_size": 224},
        "training_folder": dataset_folder,
        "features_folder": write_cache(dataset_folder.parent / "features", dataset_folder),
    }


def small_dataset(config, split="train"):
    return MultimodalDataset(
        config["training_folder"] / "index.csv",
        {**config["model"], "dataset": config["dataset"]}, split, root=config["training_folder"],
    )


def cached_dataset(config, split="train"):
    return MultimodalDataset(
        config["training_folder"] / "index.csv",
        {**config["model"], "dataset": config["dataset"]}, split, root=config["training_folder"],
        features_dir=config["features_folder"],
    )


def synthetic_batch(config, size=4, drop_text=False):
    dataset = cached_dataset(config)
    samples = [dataset[index] for index in range(size)]
    if drop_text:
        for sample in samples:
            sample["inputs"]["text"] = None
            sample["mask"]["text"] = False
    return collate(samples)


def build_model(config, num_classes=3, variant="concat"):
    model = variant_model_config(config["model"], variant)
    return MultimodalModel({**model, "dataset": config["dataset"]}, num_classes,
                           raw_dims={"image": DIM, "text": DIM})


def test_dataset_returns_modalities_mask_and_target(config):
    sample = small_dataset(config)[0]
    assert set(sample) == {"inputs", "mask", "y", "movie_id"}
    assert set(sample["inputs"]) == {"image", "text"}
    assert sample["mask"] == {"image": True, "text": True}
    assert sample["y"].shape == (3,)


def test_collate_handles_missing_text_and_image(config):
    dataset = small_dataset(config)
    samples = [dataset[index] for index in range(3)]
    samples[1]["inputs"]["text"] = None
    samples[1]["mask"]["text"] = False
    batch = collate(samples)
    assert batch["inputs"]["image"].shape == (3, 3, 224, 224)
    assert batch["mask"]["text"].tolist() == [True, False, True]
    assert batch["y"].shape == (3, 3)
    missing = [dataset[index] for index in range(2)]
    missing[0]["image_relpath"] = "absent.png"
    missing[0]["inputs"]["image"] = None
    missing[0]["mask"]["image"] = False
    batch = collate(missing)
    assert batch["mask"]["image"].tolist() == [False, True]


def test_forward_dimensions_and_missing_modality(config):
    model = build_model(config)
    batch = synthetic_batch(config)
    outputs = model(batch["inputs"], batch["mask"], drop_modalities=False)
    assert outputs["logits"].shape == (4, 3)
    assert outputs["representations"]["image"].shape == (4, DIM)
    dropped = synthetic_batch(config, drop_text=True)
    masked = dict(dropped["mask"], text=torch.zeros(4, dtype=torch.bool))
    outputs = model(dropped["inputs"], masked, drop_modalities=False)
    assert outputs["logits"].shape == (4, 3)
    assert torch.isfinite(outputs["logits"]).all()


def test_both_modalities_absent_is_finite(config):
    model = build_model(config)
    model.eval()
    batch = synthetic_batch(config)
    masks = {key: torch.zeros(4, dtype=torch.bool) for key in batch["mask"]}
    outputs = model(batch["inputs"], masks, drop_modalities=False)
    assert outputs["logits"].shape == (4, 3)
    assert torch.isfinite(outputs["logits"]).all()


def test_overfit_single_batch(config):
    torch.manual_seed(0)
    model = build_model(config)
    model.train()
    batch = synthetic_batch(config, size=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    first = None
    for _ in range(40):
        optimizer.zero_grad()
        loss = model.loss(model(batch["inputs"], batch["mask"], drop_modalities=False), batch["y"])
        loss.backward()
        optimizer.step()
        if first is None:
            first = float(loss.detach())
    assert float(loss.detach()) < first * 0.5


def test_same_seed_gives_same_initial_logits(config):
    batch = synthetic_batch(config, drop_text=True)
    masked = dict(batch["mask"], text=torch.zeros(4, dtype=torch.bool))
    values = []
    for _ in range(2):
        torch.manual_seed(123)
        model = build_model(config)
        model.eval()
        with torch.no_grad():
            values.append(model(batch["inputs"], masked, drop_modalities=False)["logits"])
    assert torch.allclose(values[0], values[1])


def test_late_fusion_averages_available_predictions(config):
    model = build_model(config, variant="late")
    model.eval()
    batch = synthetic_batch(config, drop_text=True)
    masked = dict(batch["mask"], text=torch.zeros(4, dtype=torch.bool))
    full = synthetic_batch(config)
    with torch.no_grad():
        only_image = model(batch["inputs"], masked, drop_modalities=False)["logits"]
        both = model(full["inputs"], full["mask"], drop_modalities=False)["logits"]
    assert only_image.shape == both.shape == (4, 3)
    assert not torch.allclose(only_image, both)


def test_modality_dropout_never_drops_validation_masks(config):
    model = build_model(config)
    batch = synthetic_batch(config)
    model.train()
    outputs = model(batch["inputs"], batch["mask"])
    assert set(outputs["masks"]) == {"image", "text"}
    model.eval()
    outputs = model(batch["inputs"], batch["mask"])
    assert outputs["masks"]["image"].all()


def test_label_matrix_keeps_most_frequent_labels():
    labels, matrix, frequency = label_matrix([["Drama", "Comedy"], ["Drama"], ["Action"]], 2)
    assert labels == ["Drama", "Action"]
    assert matrix.shape == (3, 2)
    assert frequency == {"Drama": 2, "Action": 1}


def test_augmentation_can_be_disabled():
    assert training_transforms({"horizontal_flip": False}) == {}
    transform = training_transforms({"horizontal_flip": True, "flip_probability": 1.0}, seed=1)
    image = Image.new("RGB", (4, 4), (10, 20, 30))
    mirrored = transform["image"](image)
    assert mirrored.size == image.size


def test_metrics_on_perfect_predictions():
    targets = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
    metrics = multilabel_metrics(targets, targets.copy(), ["a", "b"], 0.5)
    assert metrics["f1_macro"] == pytest.approx(1.0)
    assert metrics["average_precision_macro"] == pytest.approx(1.0)
    threshold, score = best_threshold(targets, targets.copy())
    assert score == pytest.approx(1.0)
    assert 0.1 <= threshold <= 0.9


def test_average_precision_matches_known_values():
    targets = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
    scores = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.6, 0.4]], dtype=float)
    assert average_precision_score(targets, scores) == pytest.approx(1.0)
    mixed = np.array([[0.4, 0.1], [0.3, 0.9], [0.2, 0.8], [0.9, 0.7]])
    assert average_precision_score(targets, mixed) == pytest.approx(2 / 3)


def test_index_splits_are_disjoint(dataset_folder):
    index = pd.read_csv(dataset_folder / "index.csv", dtype=str)
    groups = {split: set(index.loc[index["split"].eq(split), "movie_id"])
              for split in ("train", "validation", "test")}
    assert not groups["train"] & groups["test"]
    assert not groups["train"] & groups["validation"]
    assert not groups["validation"] & groups["test"]


def test_load_index_reads_frozen_split(dataset_folder):
    items, labels = load_index(dataset_folder, "test")
    assert len(items) == 12
    assert labels == LABELS


def test_variant_configuration_overrides_without_mutation():
    model = load_model_config()
    before = json.dumps(model["modalities"])
    variant_model_config(model, "image")
    assert json.dumps(model["modalities"]) == before

def training_config(config, tmp_path):
    """Configuration minimale d'un entrainement de fumee sur CPU."""
    return {
        "model": config["model"],
        "dataset": {**config["dataset"], "num_workers": 0},
        "features": {"use_cache": True},
        "train": {
            "epochs": 1, "batch_size": 3, "encoder_lr": 1e-4, "fusion_lr": 1e-3,
            "weight_decay": 0.0, "gradient_clip": 1.0, "scheduler_patience": 1,
            "early_stopping_patience": 2, "class_weighting": True, "num_threads": 1,
            "device": "cpu", "limit_batches": 1, "seeds": [1],
            "mlflow": {"enabled": False},
        },
        "paths": {
            "root": config["training_folder"],
            "learning": config["training_folder"],
            "features": config["features_folder"],
            "models": tmp_path / "models",
            "reports": tmp_path / "reports",
            "tracking": tmp_path / "mlruns",
        },
    }


def test_smoke_training_runs_one_epoch_and_writes_checkpoint(config, tmp_path):
    from src.train import train_variant

    trainer = training_config(config, tmp_path)
    result = train_variant(trainer, "concat", seed=1, epochs=1)
    checkpoint = tmp_path / "models" / "concat_seed1.pt"
    assert checkpoint.is_file()
    assert len(result["history"]) == 1
    assert result["test"]["f1_macro"] >= 0.0
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["labels"] == LABELS
    assert saved["threshold"] == result["threshold"]

def test_forward_shape_on_real_dataloader_batch(config):
    """Test de dimensions sur un lot reellement produit par le DataLoader."""
    from torch.utils.data import DataLoader

    dataset = cached_dataset(config)
    loader = DataLoader(dataset, batch_size=3, shuffle=False, collate_fn=collate)
    batch = next(iter(loader))
    model = build_model(config)
    model.eval()
    with torch.no_grad():
        outputs = model(batch["inputs"], batch["mask"], drop_modalities=False)
    assert outputs["logits"].shape == (3, 3)
    assert batch["inputs"]["image"].shape == (3, DIM)
    assert batch["inputs"]["text"].shape == (3, DIM)
    assert batch["y"].shape == (3, 3)


def test_two_training_runs_same_seed_give_same_test_metrics(config, tmp_path):
    """Test de reproductibilite : deux executions identiques donnent les memes chiffres."""
    from src.train import train_variant

    trainer = training_config(config, tmp_path)
    first = train_variant(trainer, "concat", seed=7, epochs=1)
    second = train_variant(trainer, "concat", seed=7, epochs=1)
    assert first["test"]["f1_macro"] == second["test"]["f1_macro"]
    assert first["test"]["average_precision_macro"] == second["test"]["average_precision_macro"]
    assert first["threshold"] == second["threshold"]


def test_different_seed_changes_initialisation(config):
    batch = synthetic_batch(config, drop_text=True)
    masked = dict(batch["mask"], text=torch.zeros(4, dtype=torch.bool))
    outputs = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        model = build_model(config)
        model.eval()
        with torch.no_grad():
            outputs.append(model(batch["inputs"], masked, drop_modalities=False)["logits"])
    assert not torch.allclose(outputs[0], outputs[1])
