"""Command-line entry point."""

from __future__ import annotations

import argparse
import json

from .config import load_config
from .runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an Optuna self-training experiment.")
    parser.add_argument("config", help="Path to an experiment YAML file.")
    args = parser.parse_args()

    config = load_config(args.config)
    study = run_experiment(config)
    print(
        json.dumps(
            {
                "study_name": study.study_name,
                "n_trials": len(study.trials),
                "directions": [direction.name.lower() for direction in study.directions],
                "best_trials": [trial.number for trial in study.best_trials],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
