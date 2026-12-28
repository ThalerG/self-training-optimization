"""YAML experiment configuration parsing and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ComponentConfig:
    name: str
    params: dict[str, Any]
    search_space: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class ObjectiveConfig:
    metric: str
    direction: str


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    repetition_seeds: tuple[int, ...]
    data: ComponentConfig
    supervised_model: ComponentConfig
    self_training: ComponentConfig
    optimizer: ComponentConfig
    objectives: tuple[ObjectiveConfig, ...]
    output_dir: Path
    plugins: tuple[str, ...] = ()
    log_file: Path | None = None


def _component(value: Any, section: str) -> ComponentConfig:
    if not isinstance(value, dict):
        raise TypeError(f"'{section}' must be a mapping.")
    name = value.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"'{section}.name' must be a non-empty string.")
    params = value.get("params", {})
    search_space = value.get("search_space", {})
    if not isinstance(params, dict):
        raise TypeError(f"'{section}.params' must be a mapping.")
    if not isinstance(search_space, dict):
        raise TypeError(f"'{section}.search_space' must be a mapping.")
    for parameter, specification in search_space.items():
        if not isinstance(specification, dict) or specification.get("type") not in {
            "int",
            "float",
            "categorical",
        }:
            raise ValueError(
                f"'{section}.search_space.{parameter}' needs type int, float, or categorical."
            )
        kind = specification["type"]
        if kind == "categorical":
            if not isinstance(specification.get("choices"), list) or not specification["choices"]:
                raise ValueError(
                    f"'{section}.search_space.{parameter}.choices' must be a non-empty list."
                )
        else:
            low, high = specification.get("low"), specification.get("high")
            if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
                raise ValueError(
                    f"'{section}.search_space.{parameter}' needs numeric low and high values."
                )
            if low >= high:
                raise ValueError(
                    f"'{section}.search_space.{parameter}.low' must be less than high."
                )
            if specification.get("log", False) and low <= 0:
                raise ValueError(
                    f"'{section}.search_space.{parameter}' needs a positive low value for log."
                )
    return ComponentConfig(name, params, search_space)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a YAML file and validate the experiment's required sections."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    if not isinstance(raw, dict):
        raise TypeError("The experiment configuration must contain a YAML mapping.")

    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("'name' must be a non-empty string.")
    repetitions = raw.get("repetitions", {})
    if not isinstance(repetitions, dict):
        raise TypeError("'repetitions' must be a mapping.")
    if set(repetitions) - {"seeds"}:
        raise ValueError("'repetitions' only supports the 'seeds' option.")
    repetition_seeds = repetitions.get("seeds", [42])
    if not isinstance(repetition_seeds, list) or not repetition_seeds:
        raise ValueError("'repetitions.seeds' must be a non-empty list of integers.")
    if any(not isinstance(item, int) or isinstance(item, bool) for item in repetition_seeds):
        raise TypeError("'repetitions.seeds' must contain only integers.")
    if any(not 0 <= item <= 2**32 - 1 for item in repetition_seeds):
        raise ValueError("Repetition seeds must be between 0 and 4294967295.")
    if len(set(repetition_seeds)) != len(repetition_seeds):
        raise ValueError("'repetitions.seeds' must contain unique seeds.")

    objectives_raw = raw.get("objectives")
    if not isinstance(objectives_raw, list) or not objectives_raw:
        raise ValueError("'objectives' must be a non-empty list.")
    objectives: list[ObjectiveConfig] = []
    seen_metrics: set[str] = set()
    for objective in objectives_raw:
        if not isinstance(objective, dict):
            raise TypeError("Each objective must be a mapping.")
        metric, direction = objective.get("metric"), objective.get("direction")
        if not isinstance(metric, str) or not metric.strip():
            raise ValueError("Each objective needs a non-empty 'metric'.")
        if direction not in {"maximize", "minimize"}:
            raise ValueError(f"Objective '{metric}' direction must be maximize or minimize.")
        if metric in seen_metrics:
            raise ValueError(f"Objective metric '{metric}' is declared more than once.")
        seen_metrics.add(metric)
        objectives.append(ObjectiveConfig(metric, direction))

    plugins = raw.get("plugins", [])
    if not isinstance(plugins, list) or not all(isinstance(item, str) for item in plugins):
        raise ValueError("'plugins' must be a list of Python module paths.")

    log_file_raw = raw.get("log_file")
    if log_file_raw is not None:
        if not isinstance(log_file_raw, str) or not log_file_raw.strip():
            raise ValueError("'log_file' must be a non-empty path string.")
        log_file = Path(log_file_raw)
        if not log_file.is_absolute():
            log_file = (config_path.resolve().parent / log_file).resolve()
    else:
        log_file = None

    output_dir = Path(raw.get("output_dir", "outputs"))
    if not output_dir.is_absolute():
        output_dir = (config_path.resolve().parent / output_dir).resolve()

    return ExperimentConfig(
        name=name,
        repetition_seeds=tuple(repetition_seeds),
        data=_component(raw.get("data"), "data"),
        supervised_model=_component(raw.get("supervised_model"), "supervised_model"),
        self_training=_component(raw.get("self_training"), "self_training"),
        optimizer=_component(raw.get("optimizer"), "optimizer"),
        objectives=tuple(objectives),
        output_dir=output_dir,
        plugins=tuple(plugins),
        log_file=log_file,
    )
