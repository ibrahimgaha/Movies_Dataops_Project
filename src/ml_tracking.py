"""Suivi d'experiences MLflow : parametres, metriques, artefacts et tracabilite."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from src.ml_config import ROOT, VARIANT_TAGS, file_digest, flatten, git_revision


class DisabledTracker:
    """Suivi desactive : le meme code d'entrainement reste executable hors ligne."""

    def start_run(self, config, variant, seed, model_config, epochs):
        return

    def log_params(self, params):
        return

    def log_metrics(self, metrics, step=None):
        return

    def log_artifact(self, path):
        return

    def log_dict(self, data, name):
        return

    def log_figure(self, figure, name):
        return

    def log_tags(self, tags):
        return

    def end_run(self):
        return


class MlflowTracker:
    """Enregistre configuration, provenance, courbes et point de controle par execution."""

    def __init__(self, config):
        self.tracking = Path(config["paths"]["tracking"])
        self.experiment = config["train"]["mlflow"]["experiment"]
        self.config = config
        self.active = False

    def start_run(self, config, variant, seed, model_config, epochs):
        from src.ml_config import write_json

        folder = self.tracking.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MLFLOW_TRACKING_URI", folder.as_uri())
        import mlflow

        self.mlflow = mlflow
        mlflow.set_tracking_uri(folder.as_uri())
        mlflow.set_experiment(self.experiment)
        mlflow.start_run(run_name=f"{variant}-seed{seed}")
        self.active = True
        write_json({"variant": variant, "seed": seed, "model": model_config,
                    "train": config["train"], "dataset": config["dataset"]},
                   config["paths"]["reports"] / "runs" / f"{variant}_seed{seed}_config.json")
        self.log_params({**flatten({"model": model_config, "train": config["train"],
                                    "dataset": config["dataset"]}), "seed": seed, "epochs": epochs})
        self.log_tags({
            "model_type": VARIANT_TAGS.get(variant, "evaluation"),
            "auteur": "binome SESAME", "task": "task4",
            **provenance(),
        })

    def log_params(self, params):
        if not self.active:
            return
        clean = {}
        for key, value in params.items():
            text = str(value)
            clean[key[:250]] = text if len(text) <= 500 else text[:497] + "..."
        self.mlflow.log_params(clean)

    def log_metrics(self, metrics, step=None):
        if not self.active:
            return
        numeric = {key: float(value) for key, value in metrics.items()
                   if isinstance(value, (int, float)) and value == value}
        self.mlflow.log_metrics(numeric, step=step)

    def log_artifact(self, path):
        if self.active:
            self.mlflow.log_artifact(str(path))

    def log_dict(self, data, name):
        if self.active:
            self.mlflow.log_dict(data, name)

    def log_figure(self, figure, name):
        if self.active:
            self.mlflow.log_figure(figure, name)

    def log_tags(self, tags):
        if self.active:
            self.mlflow.set_tags({key: str(value)[:500] for key, value in tags.items()})

    def end_run(self):
        if self.active:
            self.mlflow.end_run()
        self.active = False


def provenance():
    """Commit Git et empreinte de dvc.lock : version du code et des donnees."""
    lock = ROOT / "dvc.lock"
    lock_digest = file_digest(lock)[:16] if lock.exists() else ""
    return {
        "git_commit": (git_revision() or "untracked"),
        "dvc_lock_digest": lock_digest,
        "python_version": sys.version.split()[0],
    }
