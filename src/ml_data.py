"""Partie A : index, Dataset multimodal, collate, augmentations et alignement."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.ml_config import ROOT, SPLITS, read_json, write_json


def _text(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def parse_genres(value):
    """Lit la liste de genres déjà nettoyée et exportée par la Tâche 1."""
    text = _text(value)
    if not text or text == "[]":
        return []
    try:
        parsed = json.loads(text.replace("'", '"'))
    except json.JSONDecodeError:
        return [part.strip().strip("'\"") for part in text.strip("[]").split(",") if part.strip()]
    return [str(item["name"]).strip() for item in parsed if isinstance(item, dict) and item.get("name")]


def release_year(value):
    match = re.match(r"([0-9]{4})", _text(value))
    return int(match.group(1)) if match else -1


def vote_bucket(value):
    try:
        return int(min(max(float(value), 0.0), 10.0) // 2)
    except (TypeError, ValueError):
        return -1


def poster_relpath(row, root):
    """Reprend le chemin d'affiche rattaché par la Tâche 3, sans recalcul d'appariement."""
    candidate = _text(row.get("poster_image_path"))
    if candidate and (root / candidate).is_file():
        return candidate
    return None


def label_matrix(genres, max_labels):
    """Matrice multi-étiquettes des genres les plus fréquents, dans un ordre stable."""
    counts = {}
    for names in genres:
        for name in set(names):
            counts[name] = counts.get(name, 0) + 1
    labels = [name for name, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:max_labels]]
    position = {name: index for index, name in enumerate(labels)}
    matrix = np.zeros((len(genres), len(labels)), dtype=np.float32)
    for row, names in enumerate(genres):
        for name in set(names):
            if name in position:
                matrix[row, position[name]] = 1.0
    return labels, matrix, {name: counts[name] for name in labels}


def assign_splits(movie_ids, config):
    """Tirage reproductible par film, exécuté une seule fois puis figé dans index.csv."""
    dataset = config["dataset"]
    test_fraction = float(dataset["test_fraction"])
    val_fraction = float(dataset["val_fraction"])
    unique = sorted({str(value) for value in movie_ids})
    random.Random(int(dataset["seed"])).shuffle(unique)
    n_test = int(round(len(unique) * test_fraction))
    n_val = int(round((len(unique) - n_test) * val_fraction / (1.0 - test_fraction)))
    assignment = {}
    for index, movie_id in enumerate(unique):
        if index < n_test:
            assignment[movie_id] = "test"
        elif index < n_test + n_val:
            assignment[movie_id] = "validation"
        else:
            assignment[movie_id] = "train"
    return [assignment[str(value)] for value in movie_ids]


def build_index(config, sample_size=None):
    """Construit data/processed/ml/index.csv à partir de movies_multimodal.csv."""
    paths = config["paths"]
    source = paths["processed"] / "movies_multimodal.csv"
    if not source.exists():
        raise SystemExit(f"Sortie de la Tâche 3 absente : {source}. Exécuter dvc repro.")
    movies = pd.read_csv(source, dtype=str, keep_default_na=False)
    usable = movies["has_poster"].str.lower().isin({"true", "1"})
    rows = []
    for record in movies.loc[usable].to_dict("records"):
        image = poster_relpath(record, paths["root"])
        if image is None:
            continue
        rows.append({
            "movie_id": _text(record.get("id")),
            "imdb_id": _text(record.get("imdb_id")).lower(),
            "title": _text(record.get("title")),
            "overview": _text(record.get("overview")),
            "image_relpath": image,
            "year": release_year(record.get("release_date")),
            "vote_bucket": vote_bucket(record.get("vote_average")),
            "genres": parse_genres(record.get("genres")),
        })
    columns = ["movie_id", "imdb_id", "title", "overview", "image_relpath", "year", "vote_bucket", "genres"]
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        raise SystemExit("Aucun film avec affiche exploitable dans data/processed.")
    labels, matrix, frequency = label_matrix(frame["genres"].tolist(), int(config["dataset"]["max_labels"]))
    keep = matrix.sum(axis=1) > 0
    frame, matrix = frame.loc[keep].reset_index(drop=True), matrix[keep]
    if sample_size and int(sample_size) < len(frame):
        chosen = sorted(random.Random(int(config["dataset"]["seed"])).sample(range(len(frame)), int(sample_size)))
        frame, matrix = frame.iloc[chosen].reset_index(drop=True), matrix[chosen]
    frame["split"] = assign_splits(frame["movie_id"].tolist(), config)
    frame["labels"] = [row.tolist() for row in matrix]
    folder = paths["learning"]
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / "index.csv", index=False, encoding="utf-8", lineterminator="\n")
    write_json({
        "seed": int(config["dataset"]["seed"]),
        "val_fraction": float(config["dataset"]["val_fraction"]),
        "test_fraction": float(config["dataset"]["test_fraction"]),
        "movies_per_split": {name: int(frame["split"].eq(name).sum()) for name in SPLITS},
        "labels": labels,
    }, folder / "splits.json")
    summary = {
        "movies": len(frame),
        "with_overview": int(frame["overview"].ne("").sum()),
        "labels": labels,
        "label_frequency": frequency,
        "split_counts": {name: int(count) for name, count in frame["split"].value_counts().items()},
        "positive_labels": int(matrix.sum()),
    }
    write_json(summary, folder / "index_summary.json")
    print(f"index : {json.dumps(summary['split_counts'], sort_keys=True)}")
    return summary


def load_index(folder, split):
    """Charge un découpage existant : aucun découpage n'est refait à l'entraînement."""
    folder = Path(folder)
    index_file = folder / "index.csv"
    if not index_file.is_file():
        raise FileNotFoundError(f"Index absent : {index_file}")
    index = pd.read_csv(index_file, dtype=str, keep_default_na=False)
    selected = index.loc[index["split"].eq(split)].reset_index(drop=True)
    if selected.empty:
        raise ValueError(f"Découpage vide : {split}")
    labels = read_json(folder / "splits.json")["labels"]
    items = [
        {
            "movie_id": record["movie_id"],
            "overview": record["overview"],
            "image_relpath": record["image_relpath"],
            "labels": [int(value) for value in json.loads(record["labels"])],
        }
        for record in selected.to_dict("records")
    ]
    return items, labels


def load_cached_features(folder, split):
    """Charge les embeddings versionnés par l'étape features, s'ils existent."""
    path = Path(folder) / f"{split}.npz"
    if not path.is_file():
        return None
    archive = np.load(path, allow_pickle=True)
    ids = [str(value) for value in archive["ids"]]
    features = {}
    for modality in ("image", "text"):
        key = f"{modality}_embeddings"
        if key in archive:
            features[modality] = {
                movie_id: torch.from_numpy(archive[key][index].astype(np.float32))
                for index, movie_id in enumerate(ids)
            }
    return features


class MultimodalDataset(Dataset):
    """Renvoie pour chaque film les modalités demandées, leur masque et la cible."""

    def __init__(self, index_file, cfg, split, transforms=None, tokenizer=None, root=None,
                 features_dir=None):
        folder = Path(index_file).parent
        self.items, self.labels = load_index(folder, split)
        self.modalities = list(cfg.get("modalities") or ["image", "text"])
        self.transforms = transforms or {}
        self.tokenizer = tokenizer
        self.root = Path(root or ROOT)
        self.cached = load_cached_features(features_dir, split) if features_dir else None
        self.text_length = int(cfg["dataset"]["text_length"])
        self.image_size = int(cfg["dataset"]["image_size"])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, position):
        item = self.items[position]
        inputs, mask = {}, {}
        for modality in self.modalities:
            value = self.load_modality(item, modality)
            # Les representions deja calculees ne recoivent pas d'augmentation pixel.
            if value is not None and modality in self.transforms and not self._is_cached(modality, value):
                value = self.transforms[modality](value)
            mask[modality] = value is not None
            inputs[modality] = value
        return {
            "inputs": inputs,
            "mask": mask,
            "y": torch.tensor(item["labels"], dtype=torch.float32),
            "movie_id": item["movie_id"],
        }

    def _is_cached(self, modality, value):
        return self.cached is not None and self.cached.get(modality) is not None and isinstance(
            value, torch.Tensor)

    def load_modality(self, item, modality):
        cached = self.cached.get(modality) if self.cached else None
        if cached is not None:
            return cached.get(item["movie_id"])
        if modality == "image":
            return self.load_image(item["image_relpath"])
        if modality == "text":
            return self.load_text(item["overview"])
        raise ValueError(f"Modalité non prise en charge : {modality}")

    def load_image(self, relpath):
        from PIL import Image

        path = self.root / relpath
        if not path.is_file():
            return None
        with Image.open(path) as image:
            return image.convert("RGB").copy()

    def load_text(self, overview):
        """Renvoie les jetons du tokenizer fourni, sinon les mots du résumé."""
        if not overview:
            return None
        if self.tokenizer is not None:
            encoded = self.tokenizer(overview, truncation=True, max_length=self.text_length)
            mask = encoded.get("attention_mask", [1] * len(encoded["input_ids"]))
            return {
                "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        words = re.findall(r"[a-z0-9]+", overview.lower())[: self.text_length]
        return words or None


def collate(samples, image_size=224):
    """Empile chaque modalité, complète les séquences et signale les modalités absentes."""
    inputs, masks = {}, {}
    for modality in sorted({key for sample in samples for key in sample["inputs"]}):
        values = [sample["inputs"].get(modality) for sample in samples]
        masks[modality] = torch.tensor([value is not None for value in values], dtype=torch.bool)
        inputs[modality] = stack_modality(modality, values, image_size)
    return {
        "inputs": inputs,
        "mask": masks,
        "y": torch.stack([sample["y"] for sample in samples]),
        "movie_id": [sample["movie_id"] for sample in samples],
    }


def stack_modality(modality, values, image_size=224):
    """Assemble une modalité en gérant les longueurs variables et les absences."""
    present = [value for value in values if value is not None]
    if not present:
        return None
    first = present[0]
    if modality == "text" and isinstance(first, dict):
        width = max(value["input_ids"].numel() for value in present)
        input_ids = torch.zeros((len(values), width), dtype=torch.long)
        attention = torch.zeros((len(values), width), dtype=torch.long)
        for row, value in enumerate(values):
            if value is not None:
                length = value["input_ids"].numel()
                input_ids[row, :length] = value["input_ids"]
                attention[row, :length] = value["attention_mask"]
        return {"input_ids": input_ids, "attention_mask": attention}
    if modality == "text" and isinstance(first, list):
        vocabulary = sorted({word for tokens in present for word in tokens})
        position = {word: index + 1 for index, word in enumerate(vocabulary)}
        width = max(len(tokens) for tokens in present)
        input_ids = torch.zeros((len(values), width), dtype=torch.long)
        attention = torch.zeros((len(values), width), dtype=torch.long)
        for row, tokens in enumerate(values):
            if tokens:
                input_ids[row, :len(tokens)] = torch.tensor([position[word] for word in tokens])
                attention[row, :len(tokens)] = 1
        return {"input_ids": input_ids, "attention_mask": attention, "vocabulary": vocabulary}
    if isinstance(first, torch.Tensor):
        return torch.stack([value if value is not None else torch.zeros_like(first) for value in values])
    size = int(image_size)
    stacked = torch.zeros((len(values), 3, size, size), dtype=torch.float32)
    for row, value in enumerate(values):
        if value is not None:
            array = np.asarray(value.resize((size, size), resample=1), dtype=np.float32) / 255.0
            stacked[row] = torch.from_numpy(array).permute(2, 0, 1)
    return stacked


def training_transforms(dataset_cfg, seed=0):
    """Augmentations réservées à l'entraînement : miroir horizontal des affiches."""
    from PIL import Image

    generator = random.Random(int(seed))
    probability = float(dataset_cfg.get("flip_probability", 0.5))
    if not bool(dataset_cfg.get("horizontal_flip", True)):
        return {}

    def mirror(image):
        # Le miroir conserve toute l'affiche, donc le résumé et les genres restent valides.
        if generator.random() < probability:
            return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return image

    return {"image": mirror}
