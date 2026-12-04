"""Etape index : ecrit l'index et le decoupage figé d'apprentissage (partie A)."""
from __future__ import annotations

import argparse
import copy

from src.ml_config import load_model_config, project_paths, validate
from src.ml_data import build_index
from src.settings import PARAMS


def main():
    parser = argparse.ArgumentParser(description="Index et decoupage d'apprentissage")
    parser.add_argument("--sample-size", type=int, default=None)
    arguments = parser.parse_args()
    # Cette etape precede le cache : la configuration brute suffit.
    config = {name: copy.deepcopy(PARAMS[name])
              for name in ("dataset", "features", "train", "evaluate")}
    config["model"] = load_model_config()
    config["paths"] = project_paths()
    validate(config)
    build_index(config, arguments.sample_size)


if __name__ == "__main__":
    main()
