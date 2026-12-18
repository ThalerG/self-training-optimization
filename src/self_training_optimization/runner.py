"""Composition root for configurable dataset, model, self-training, and optimizer components."""

from __future__ import annotations

import csv
import importlib
import json
import statistics
from typing import Any

import optuna

from .config import ComponentConfig, ExperimentConfig
from .data import DATASETS
from .models import SUPERVISED_MODELS
from .optimization import OPTIMIZERS
from .registry import create
from .self_training import SELF_TRAINING_ALGORITHMS


def _suggest_parameters(
    trial: optuna.Trial,
    component: ComponentConfig,
) -> dict[str, Any]:
    parameters = dict(component.params)
    for name, specification in component.search_space.items():
        kind = specification["type"]
        if kind == "int":
            parameters[name] = trial.suggest_int(
                name,
                specification["low"],
                specification["high"],
                step=specification.get("step", 1),
                log=specification.get("log", False),
            )
        elif kind == "float":
            parameters[name] = trial.suggest_float(
                name,
                specification["low"],
                specification["high"],
                step=specification.get("step"),
                log=specification.get("log", False),
            )
        else:
            choices = specification.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"Categorical search parameter '{name}' needs non-empty choices.")
            parameters[name] = trial.suggest_categorical(name, choices)
    return parameters


def run_experiment(config: ExperimentConfig):
    """Load data once, then optimize validation metrics for the configured trial budget."""
    for module_path in config.plugins:
        importlib.import_module(module_path)

    dataset = create(DATASETS, config.data.name, config.data.params)
    repetition_splits = [(seed, dataset.load(seed).split) for seed in config.repetition_seeds]

    def objective(trial: optuna.Trial):
        model_params = _suggest_parameters(trial, config.supervised_model)
        training_params = _suggest_parameters(trial, config.self_training)
        repetition_metrics = []
        for seed, split in repetition_splits:
            model = create(SUPERVISED_MODELS, config.supervised_model.name, model_params)
            algorithm = create(
                SELF_TRAINING_ALGORITHMS,
                config.self_training.name,
                training_params,
            )
            result = algorithm.fit(model, split, seed)
            repetition_metrics.append({"seed": seed, **result.metrics})

        metric_names = set(repetition_metrics[0]) - {"seed"}
        if any(set(result) - {"seed"} != metric_names for result in repetition_metrics[1:]):
            raise ValueError("Self-training components returned different metrics across seeds.")
        aggregated_metrics = {}
        for metric in metric_names:
            values_for_metric = [result[metric] for result in repetition_metrics]
            mean = statistics.fmean(values_for_metric)
            std = statistics.stdev(values_for_metric) if len(values_for_metric) > 1 else 0.0
            aggregated_metrics[metric] = mean
            aggregated_metrics[f"{metric}_mean"] = mean
            aggregated_metrics[f"{metric}_std"] = std

        trial.set_user_attr("repetition_seeds", list(config.repetition_seeds))
        trial.set_user_attr("repetition_metrics", repetition_metrics)
        trial.set_user_attr("aggregated_metrics", aggregated_metrics)
        values = [aggregated_metrics[item.metric] for item in config.objectives]
        return values[0] if len(values) == 1 else tuple(values)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    optimizer_params = dict(config.optimizer.params)
    optimizer = create(OPTIMIZERS, config.optimizer.name, optimizer_params)
    study = optimizer.optimize(objective, config)
    with (config.output_dir / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("number", "state", "values", "params", "metrics"),
        )
        writer.writeheader()
        for trial in study.trials:
            writer.writerow(
                {
                    "number": trial.number,
                    "state": trial.state.name,
                    "values": json.dumps(trial.values),
                    "params": json.dumps(trial.params, sort_keys=True),
                    "metrics": json.dumps(trial.user_attrs, sort_keys=True),
                }
            )
    return study
