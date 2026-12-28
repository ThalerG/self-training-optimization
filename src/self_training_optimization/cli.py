"""Command-line entry point."""

from __future__ import annotations

import argparse
import json

from .config import load_config
from .runner import run_experiment, tee_output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an Optuna self-training experiment.")
    parser.add_argument("config", help="Path to an experiment YAML file.")
    args = parser.parse_args()

    config = load_config(args.config)
    studies = run_experiment(config)
    with tee_output(config.log_file):
        print(
            json.dumps(
                {
                    "repetitions": [
                        {
                            "seed": study.user_attrs["repetition_seed"],
                            "study_name": study.study_name,
                            "trial_records": len(study.trials),
                            "completed_trials": sum(
                                trial.state.name == "COMPLETE" for trial in study.trials
                            ),
                            "target_completed_trials": config.optimizer.params.get(
                                "n_trials", 20
                            ),
                            "directions": [
                                direction.name.lower() for direction in study.directions
                            ],
                            "best_trials": [trial.number for trial in study.best_trials],
                        }
                        for study in studies
                    ],
                    "total_trials": sum(len(study.trials) for study in studies),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
