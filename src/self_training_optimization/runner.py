"""Composition root for configurable dataset, model, self-training, and optimizer components."""

from __future__ import annotations

import csv
import importlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, TextIO

import optuna
from sklearn.metrics import accuracy_score

from .components import DatasetBundle
from .config import ComponentConfig, ExperimentConfig
from .data import DATASETS
from .models import SUPERVISED_MODELS
from .optimization import OPTIMIZERS
from .registry import create
from .self_training import SELF_TRAINING_ALGORITHMS


class _Tee:
    def __init__(self, *streams: TextIO):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


@contextmanager
def tee_output(log_file: Path | None) -> Iterator[None]:
    if log_file is None:
        yield
        return

    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as file:
        stdout = _Tee(sys.stdout, file)
        stderr = _Tee(sys.stderr, file)
        with redirect_stdout(stdout), redirect_stderr(stderr):
            yield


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


def _build_objective(config: ExperimentConfig, seed: int, bundle: DatasetBundle):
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
        result = algorithm.fit(model, bundle.split, seed, trial_number=trial.number)
        trial.set_user_attr("repetition_seed", seed)
        for metric, value in result.metrics.items():
            trial.set_user_attr(metric, value)
        test_accuracy = float(
            accuracy_score(
                bundle.y_test,
                result.model.predict_proba(bundle.X_test).argmax(axis=1),
            )
        )
        trial.set_user_attr("test_accuracy", test_accuracy)
        values = [result.metrics[item.metric] for item in config.objectives]
        print(
            f"[optuna] trial={trial.number} repetition_seed={seed} "
            f"completed metrics={result.metrics}",
            flush=True,
        )
        return values[0] if len(values) == 1 else tuple(values)

    return objective


def _run_experiment(config: ExperimentConfig):
    """Run an independent Optuna study for every configured repetition seed."""
    for module_path in config.plugins:
        importlib.import_module(module_path)

    dataset = create(DATASETS, config.data.name, config.data.params)
    studies = []
    for seed in config.repetition_seeds:
        bundle: DatasetBundle = dataset.load(seed)
        objective = _build_objective(config, seed, bundle)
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
        del objective, bundle
    return studies


def run_experiment(config: ExperimentConfig):
    """Run configured studies, optionally teeing their output to a log file."""
    with tee_output(config.log_file):
        return _run_experiment(config)
