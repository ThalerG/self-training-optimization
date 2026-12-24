"""Composition root for configurable dataset, model, self-training, and optimizer components."""

from __future__ import annotations

import csv
import importlib
import json
from typing import Any

import optuna

from .components import DatasetSplit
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


def _build_objective(config: ExperimentConfig, seed: int, split: DatasetSplit):
    def objective(trial: optuna.Trial):
        model_params = _suggest_parameters(trial, config.supervised_model)
        training_params = _suggest_parameters(trial, config.self_training)
        print(
            f"[optuna] trial={trial.number} repetition_seed={seed} "
            f"model_params={model_params} self_training_params={training_params}",
            flush=True,
        )
        model = create(SUPERVISED_MODELS, config.supervised_model.name, model_params)
        algorithm = create(
            SELF_TRAINING_ALGORITHMS,
            config.self_training.name,
            training_params,
        )
        result = algorithm.fit(model, split, seed, trial_number=trial.number)
        trial.set_user_attr("repetition_seed", seed)
        for metric, value in result.metrics.items():
            trial.set_user_attr(metric, value)
        values = [result.metrics[item.metric] for item in config.objectives]
        print(
            f"[optuna] trial={trial.number} repetition_seed={seed} "
            f"completed metrics={result.metrics}",
            flush=True,
        )
        return values[0] if len(values) == 1 else tuple(values)

    return objective


def run_experiment(config: ExperimentConfig):
    """Run an independent Optuna study for every configured repetition seed."""
    for module_path in config.plugins:
        importlib.import_module(module_path)

    dataset = create(DATASETS, config.data.name, config.data.params)
    studies = []
    for seed in config.repetition_seeds:
        split = dataset.load(seed).split
        objective = _build_objective(config, seed, split)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        optimizer_params = dict(config.optimizer.params)
        base_study_name = optimizer_params.get("study_name") or config.name
        optimizer_params["study_name"] = f"{base_study_name}-seed-{seed}"
        optimizer = create(OPTIMIZERS, config.optimizer.name, optimizer_params)
        study = optimizer.optimize(objective, config, seed)
        study.set_user_attr("repetition_seed", seed)
        with (config.output_dir / f"trials_seed_{seed}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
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
        studies.append(study)
        del objective, split
    return studies
