"""Entrainement reproductible, selection sur validation et suivi MLflow (partie D)."""
from __future__ import annotations

import json
import time
import tracemalloc

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.ml_config import load_config, set_seed, variant_model_config, write_json
from src.ml_data import MultimodalDataset, collate, load_index, training_transforms
from src.ml_metrics import best_threshold, multilabel_metrics
from src.models.multimodal import MultimodalModel


def positive_weight(index_folder):
    """Poids BCE par etiquette pour limiter le desequilibre des genres."""
    items, _ = load_index(index_folder, "train")
    targets = np.asarray([item["labels"] for item in items], dtype=np.float32)
    positives = targets.sum(axis=0)
    negatives = len(targets) - positives
    return torch.tensor(np.where(positives > 0, negatives / np.maximum(positives, 1.0), 1.0),
                        dtype=torch.float32)


def cache_dimensions(config):
    """Dimensions reelles des embeddings figes, ou None hors mode cache."""
    from src.ml_config import cached_dimensions

    if not config["features"]["use_cache"]:
        return None
    return cached_dimensions(config["paths"]["features"])


def make_dataset(config, model_config, split, augment, seed_value=0):
    return MultimodalDataset(
        config["paths"]["learning"] / "index.csv",
        {**model_config, "dataset": config["dataset"]},
        split,
        transforms=training_transforms(config["dataset"], seed_value) if augment else {},
        root=config["paths"]["root"],
        features_dir=config["paths"]["features"] if config["features"]["use_cache"] else None,
    )


def make_loader(config, model_config, split, batch_size, shuffle, seed_value=0):
    dataset = make_dataset(config, model_config, split, shuffle, seed_value)
    generator = torch.Generator()
    generator.manual_seed(int(seed_value))
    size = int(config["dataset"]["image_size"])
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
        collate_fn=lambda samples: collate(samples, size),
        num_workers=int(config["dataset"].get("num_workers", 0)),
    )
    return _take(loader, config["train"].get("limit_batches")) , dataset.labels


def _take(loader, limit):
    """Limite le nombre de lots, utilise uniquement pour l'entrainement de fumee."""
    if not limit:
        return loader
    return _LimitedLoader(loader, int(limit))


class _LimitedLoader:
    def __init__(self, loader, limit):
        self.loader, self.limit = loader, limit

    def __iter__(self):
        for position, batch in enumerate(self.loader):
            if position >= self.limit:
                return
            yield batch

    def __len__(self):
        return min(len(self.loader), self.limit)


def move(batch, device):
    inputs = {key: value.to(device) if torch.is_tensor(value)
              else {inner: part.to(device) for inner, part in value.items()}
              for key, value in batch["inputs"].items()}
    masks = {key: value.to(device) for key, value in batch["mask"].items()}
    return inputs, masks, batch["y"].to(device)


def run_epoch(model, loader, optimizer, loss_weight, device, scaler=None, clip=None):
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        inputs, masks, targets = move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = model.loss(model(inputs, masks), targets, loss_weight)
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss = model.loss(model(inputs, masks), targets, loss_weight)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
        total += float(loss.detach()) * len(targets)
        count += len(targets)
    return total / max(count, 1)


@torch.no_grad()
def predict(model, loader, device, drop=()):
    model.eval()
    scores, targets = [], []
    for batch in loader:
        inputs, masks, labels = move(batch, device)
        for modality in drop:
            if modality in masks:
                masks[modality] = torch.zeros_like(masks[modality])
        outputs = model(inputs, masks, drop_modalities=False)
        scores.append(torch.sigmoid(outputs["logits"]).float().cpu())
        targets.append(labels.cpu())
    return torch.cat(scores).numpy(), torch.cat(targets).numpy()


def evaluate_split(model, loader, labels, threshold, device, drop=()):
    scores, targets = predict(model, loader, device, drop)
    return multilabel_metrics(targets, scores, labels, threshold), targets, scores


def device_for(config):
    requested = config["train"]["device"]
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def train_variant(config, variant, seed, epochs=None, tracker=None):
    """Entraine une variante, selectionne sur validation, evalue le test une seule fois."""
    train_cfg = config["train"]
    device = device_for(config)
    model_config = variant_model_config(config["model"], variant)
    config_seed = int(seed)
    set_seed(config_seed, deterministic=True, threads=train_cfg["num_threads"])
    batch_size = int(train_cfg["batch_size"])
    train_loader, labels = make_loader(config, model_config, "train", batch_size, True, config_seed)
    val_loader, _ = make_loader(config, model_config, "validation", batch_size, False, config_seed)
    test_loader, _ = make_loader(config, model_config, "test", batch_size, False, config_seed)
    loss_weight = positive_weight(config["paths"]["learning"]) if train_cfg["class_weighting"] else None
    loss_weight = loss_weight.to(device) if loss_weight is not None else None
    model = MultimodalModel({**model_config, "dataset": config["dataset"]}, len(labels),
                            raw_dims=cache_dimensions(config)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameter_groups(float(train_cfg["encoder_lr"]), float(train_cfg["fusion_lr"])),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=int(train_cfg["scheduler_patience"]))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    epochs = int(epochs or train_cfg["epochs"])
    checkpoint = config["paths"]["models"] / f"{variant}_seed{config_seed}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = {"f1_macro": -1.0, "epoch": 0, "threshold": 0.5}
    history, stale = [], 0
    tracemalloc.start()
    tracker = tracker if tracker is not None else new_tracker(config)
    tracker.start_run(config, variant, config_seed, model_config, epochs)
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_loss = run_epoch(model, train_loader, optimizer, loss_weight, device, scaler,
                               train_cfg["gradient_clip"])
        val_metrics, val_targets, val_scores = evaluate_split(model, val_loader, labels, 0.5, device)
        threshold, _ = best_threshold(val_targets, val_scores)
        tuned = evaluate_split(model, val_loader, labels, threshold, device)[0]
        elapsed = time.perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1] / (1024 ** 2)
        history.append({
            "epoch": epoch, "train_loss": round(train_loss, 5),
            "val_f1_macro": tuned["f1_macro"], "val_ap_macro": tuned["average_precision_macro"],
            "val_f1_at_half": val_metrics["f1_macro"], "val_threshold": threshold,
            "seconds": round(elapsed, 2), "peak_memory_mb": round(peak, 2),
            "lr": optimizer.param_groups[-1]["lr"],
        })
        print(json.dumps(history[-1], sort_keys=True))
        scheduler.step(tuned["f1_macro"])
        tracker.log_metrics({"train_loss": train_loss, "val_f1_macro": tuned["f1_macro"],
                             "val_ap_macro": tuned["average_precision_macro"]}, step=epoch)
        if tuned["f1_macro"] > best["f1_macro"]:
            best = {"f1_macro": tuned["f1_macro"], "epoch": epoch, "threshold": threshold}
            torch.save({
                "state_dict": model.state_dict(), "variant": variant, "modalities": model.modalities,
                "labels": labels, "threshold": threshold, "epoch": epoch, "seed": config_seed,
                "config": model_config, "history": history,
            }, checkpoint)
            stale = 0
        else:
            stale += 1
        if stale >= int(train_cfg["early_stopping_patience"]):
            print(f"arret anticipe a l'epoque {epoch}")
            break
    tracemalloc.stop()
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved["state_dict"])
    test_metrics = evaluate_split(model, test_loader, labels, best["threshold"], device)[0]
    test_metrics["f1_macro_at_half"] = evaluate_split(model, test_loader, labels, 0.5, device)[0]["f1_macro"]
    test_metrics["parameters"] = model.count_parameters()
    test_metrics["trainable_parameters"] = model.count_parameters(trainable_only=True)
    test_metrics["epoch_seconds"] = round(float(np.mean([row["seconds"] for row in history])), 2)
    test_metrics["best_epoch"] = best["epoch"]
    tracker.log_metrics({f"test_{key}": float(value) for key, value in test_metrics.items()
                         if isinstance(value, (int, float))})
    tracker.log_artifact(checkpoint)
    tracker.log_dict({"history": history, "test": test_metrics}, "run_summary.json")
    tracker.end_run()
    return {
        "variant": variant, "seed": config_seed, "history": history, "test": test_metrics,
        "checkpoint": str(checkpoint), "threshold": best["threshold"], "labels": labels,
        "modalities": model.modalities,
    }


def new_tracker(config):
    from src.ml_tracking import DisabledTracker, MlflowTracker

    return MlflowTracker(config) if config["train"]["mlflow"]["enabled"] else DisabledTracker()


@torch.no_grad()
def evaluate_checkpoint(config, checkpoint, split="test", drop=()):
    """Recharge un point de controle et applique un masque de modalites au test."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_config = saved["config"]
    model = MultimodalModel({**model_config, "dataset": config["dataset"]}, len(saved["labels"]),
                            raw_dims=cache_dimensions(config))
    model.load_state_dict(saved["state_dict"])
    model.eval()
    loader, _ = make_loader(config, model_config, split, int(config["train"]["batch_size"]), False)
    scores, targets = predict(model, loader, torch.device("cpu"), drop)
    return multilabel_metrics(targets, scores, saved["labels"], saved["threshold"])


def main():
    """Entraine une variante, une graine ou toutes les combinaisons demandees."""
    import argparse

    parser = argparse.ArgumentParser(description="Entrainement multimodal de la Tache 4")
    parser.add_argument("--variant", default=None, choices=("image", "text", "concat", "late"))
    parser.add_argument("--all", action="store_true", help="toutes les variantes")
    parser.add_argument("--seeds", default=None, help="graines separees par des virgules")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--limit-batches", type=int, default=None, help="entrainement de fumee")
    parser.add_argument("--no-mlflow", action="store_true")
    arguments = parser.parse_args()

    config = load_config()
    if arguments.limit_batches:
        config["train"]["limit_batches"] = arguments.limit_batches
    if arguments.no_mlflow:
        config["train"]["mlflow"]["enabled"] = False
    seeds = [int(value) for value in arguments.seeds.split(",")] if arguments.seeds else [
        int(value) for value in config["train"]["seeds"]]
    variants = list(config["train"]["variants"]) if arguments.all else [arguments.variant or "concat"]
    folder = config["paths"]["reports"] / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        for seed in seeds:
            result = train_variant(config, variant, seed, epochs=arguments.epochs)
            write_json(result, folder / f"{variant}_seed{seed}.json")


if __name__ == "__main__":
    main()
