"""Evaluation : tableau comparatif, ablations de modalite, courbes et matrices."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.ml_config import VARIANT_LABELS, VARIANT_MODALITIES, read_json, write_json
from src.ml_metrics import confusion_matrices
from src.train import cache_dimensions, evaluate_checkpoint, make_loader, predict
from src.models.multimodal import MultimodalModel


def load_results(config):
    """Recharge les resumes d'execution ecrits par src.train."""
    folder = config["paths"]["reports"] / "runs"
    results = []
    for path in sorted(folder.glob("*_seed*.json")):
        if path.name.endswith("_config.json"):
            continue
        result = read_json(path)
        checkpoint = config["paths"]["models"] / f"{result['variant']}_seed{result['seed']}.pt"
        if not checkpoint.is_file():
            continue
        result["checkpoint"] = str(checkpoint)
        results.append(result)
    return results


def summarize(values):
    arrays = np.asarray(values, dtype=float)
    return round(float(arrays.mean()), 4), round(float(arrays.std(ddof=0)), 4)


def comparison_table(results):
    """Unimodal vs fusion simple vs fusion retenue, memes films de test."""
    rows = []
    for variant, label in VARIANT_LABELS.items():
        selected = [result for result in results if result["variant"] == variant]
        if not selected:
            continue
        main = summarize([result["test"]["f1_macro"] for result in selected])
        secondary = summarize([result["test"]["average_precision_macro"] for result in selected])
        rows.append({
            "model": label, "variant": variant,
            "modalities": "+".join(VARIANT_MODALITIES[variant]),
            "metric_main": "f1_macro", "metric_main_mean": main[0], "metric_main_std": main[1],
            "metric_secondary": "average_precision_macro",
            "metric_secondary_mean": secondary[0], "metric_secondary_std": secondary[1],
            "roc_auc_macro": summarize([result["test"]["roc_auc_macro"] for result in selected])[0],
            "f1_micro": summarize([result["test"]["f1_micro"] for result in selected])[0],
            "parameters": int(selected[0]["test"].get("parameters", 0)),
            "epoch_seconds": summarize([result["test"].get("epoch_seconds", 0) for result in selected])[0],
            "seeds": [result["seed"] for result in selected],
            "best_epoch": [result["test"].get("best_epoch") for result in selected],
        })
    unimodal = [row["metric_main_mean"] for row in rows if "+" not in row["modalities"]]
    best_unimodal = max(unimodal) if unimodal else 0.0
    gains = {row["variant"]: round(row["metric_main_mean"] - best_unimodal, 4) for row in rows}
    best = max(rows, key=lambda row: row["metric_main_mean"]) if rows else {}
    return {
        "metric_main": "f1_macro",
        "metric_rationale": "Genres multiples et desequilibres entre etiquettes : le F1 macro "
                            "traite chaque genre a egalite, sans masquer une classe rare.",
        "seeds": sorted({seed for row in rows for seed in row["seeds"]}),
        "rows": rows,
        "summary": {
            "best_unimodal_f1_macro": round(best_unimodal, 4),
            "best_model": best.get("variant"),
            "best_f1_macro": best.get("metric_main_mean"),
            "gain_vs_best_unimodal": gains,
            "fusion_beats_unimodal": bool(gains.get("concat", 0) > 0),
            "concat_vs_late": round(gains.get("concat", 0) - gains.get("late", 0), 4),
        },
    }


def write_csv(table, path):
    header = ["model", "variant", "modalities", "metric_main", "metric_main_mean", "metric_main_std",
              "metric_secondary", "metric_secondary_mean", "metric_secondary_std", "parameters",
              "epoch_seconds"]
    lines = [",".join(header)]
    for row in table["rows"]:
        lines.append(",".join(_csv(row[key]) for key in header))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _csv(value):
    text = str(value)
    return f'"{text}"' if "," in text else text


def modality_ablation(config, results):
    """Masque une modalite au test pour mesurer la dependance de la fusion."""
    output = {}
    for result in results:
        if len(VARIANT_MODALITIES[result["variant"]]) < 2:
            continue
        entries = {"both": result["test"]["f1_macro"]}
        for modality in ("image", "text"):
            metrics = evaluate_checkpoint(config, result["checkpoint"], "test", drop=(modality,))
            entries[f"without_{modality}"] = metrics["f1_macro"]
        output[f"{result['variant']}_seed{result['seed']}"] = entries
    return output


def learning_curves(results, folder):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for variant, label in VARIANT_LABELS.items():
        selected = [result for result in results if result["variant"] == variant and result["history"]]
        if not selected:
            continue
        length = min(len(result["history"]) for result in selected)
        for axis, key in zip(axes, ("train_loss", "val_f1_macro")):
            matrix = np.asarray([[row[key] for row in result["history"][:length]] for result in selected])
            axis.plot(range(1, length + 1), matrix.mean(axis=0), label=f"{label} ({len(selected)} graines)")
    axes[0].set_title("Perte d'entrainement")
    axes[1].set_title("F1 macro validation")
    for axis in axes:
        axis.set_xlabel("Epoque")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7)
    figure.tight_layout()
    path = folder / "learning_curves.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return str(path)


def model_comparison(table, folder):
    rows = table["rows"]
    figure, axis = plt.subplots(figsize=(7.5, 4))
    axis.bar([row["variant"] for row in rows], [row["metric_main_mean"] for row in rows],
             yerr=[row["metric_main_std"] for row in rows], capsize=4, color="#3b6ea5")
    axis.set_ylabel("F1 macro (test)")
    axis.set_title("Unimodal vs fusion")
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    path = folder / "model_comparison.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return str(path)


def confusion_plot(config, result, folder):
    payload = torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
    model = MultimodalModel({**payload["config"], "dataset": config["dataset"]}, len(payload["labels"]),
                            raw_dims=cache_dimensions(config))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    loader, _ = make_loader(config, payload["config"], "test", int(config["train"]["batch_size"]), False)
    scores, targets = predict(model, loader, torch.device("cpu"))
    matrices = confusion_matrices(targets, scores, payload["threshold"], payload["labels"])
    write_json({"checkpoint": result["checkpoint"], "threshold": payload["threshold"],
                "matrices": matrices}, folder / "confusion.json")
    figure, axes = plt.subplots(1, len(matrices), figsize=(3.4 * len(matrices), 3.3))
    for axis, item in zip(np.atleast_1d(axes), matrices):
        matrix = np.asarray(item["matrix"])
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(item["label"])
        for row in range(2):
            for column in range(2):
                axis.text(column, row, matrix[row, column], ha="center", va="center")
        axis.set_xticks([0, 1], ["neg", "pos"])
        axis.set_yticks([0, 1], ["neg", "pos"])
    figure.tight_layout()
    path = folder / "confusion_matrices.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return str(path)


def log_evaluation(config, table, plots):
    """Enregistre la comparaison et les figures dans une execution MLflow dediee."""
    from src.ml_tracking import MlflowTracker, provenance

    if not config["train"]["mlflow"]["enabled"]:
        return
    tracker = MlflowTracker(config)
    tracker.start_run(config, "evaluate", config["dataset"]["seed"], config["model"], 0)
    tracker.log_metrics({f"{row['variant']}_f1_macro": row["metric_main_mean"]
                         for row in table["rows"]})
    tracker.log_metrics({f"{row['variant']}_ap_macro": row["metric_secondary_mean"]
                         for row in table["rows"]})
    tracker.log_dict(table, "comparison.json")
    tracker.log_dict(provenance(), "provenance.json")
    for name, path in plots.items():
        tracker.log_artifact(path)
    tracker.end_run()


def evaluate_models(config):
    results = load_results(config)
    if not results:
        raise SystemExit("Aucun point de controle : lancer python -m src.train --all.")
    folder = config["paths"]["reports"]
    plots = folder / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    table = comparison_table(results)
    write_json(table, folder / "metrics.json")
    write_csv(table, folder / "metrics.csv")
    write_json(modality_ablation(config, results), folder / "modality_ablation.json")
    best = next((result for result in results if result["variant"] == "concat"), results[0])
    figures = {"learning_curves": learning_curves(results, plots),
               "model_comparison": model_comparison(table, plots),
               "confusion_matrices": confusion_plot(config, best, plots)}
    write_json(figures, folder / "plots.json")
    log_evaluation(config, table, figures)
    print(json.dumps(table["summary"], indent=2, sort_keys=True))
    return table


def main():
    from src.ml_config import load_config

    evaluate_models(load_config())


if __name__ == "__main__":
    main()
