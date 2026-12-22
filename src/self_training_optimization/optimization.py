"""Optuna samplers and study execution."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import optuna

from .config import ExperimentConfig
from .registry import OPTIMIZERS, register


def build_storage_url(
    database: Mapping[str, Any] | None,
    output_dir: Path,
) -> str:
    """Resolve the configured SQLite or PostgreSQL Optuna storage URL."""
    if database is None:
        database = {"type": "sqlite", "path": "studies.sqlite3"}
    if not isinstance(database, Mapping):
        raise TypeError("optimizer.params.database must be a mapping.")

    backend = database.get("type")
    if backend == "sqlite":
        unknown = set(database) - {"type", "path"}
        if unknown:
            raise ValueError(f"Unsupported SQLite database options: {', '.join(sorted(unknown))}.")
        path = database.get("path", "studies.sqlite3")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("SQLite database 'path' must be a non-empty string.")
        database_path = Path(path)
        if not database_path.is_absolute():
            database_path = output_dir / database_path
        database_path = database_path.resolve()
        database_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{quote(database_path.as_posix(), safe='/')}"

    if backend == "postgresql":
        unknown = set(database) - {"type", "url", "url_env"}
        if unknown:
            raise ValueError(
                f"Unsupported PostgreSQL database options: {', '.join(sorted(unknown))}."
            )
        url = database.get("url")
        url_env = database.get("url_env")
        if bool(url) == bool(url_env):
            raise ValueError("PostgreSQL database needs exactly one of 'url' or 'url_env'.")
        if url_env:
            if not isinstance(url_env, str) or not url_env.strip():
                raise ValueError("PostgreSQL 'url_env' must name an environment variable.")
            url = os.environ.get(url_env)
            if not url:
                raise ValueError(f"PostgreSQL URL environment variable '{url_env}' is not set.")
        if not isinstance(url, str) or urlsplit(url).scheme != "postgresql+psycopg":
            raise ValueError(
                "PostgreSQL URL must use the 'postgresql+psycopg://' scheme. "
                "Install the driver with 'uv sync --extra postgres'."
            )
        return url

    raise ValueError("optimizer.params.database.type must be 'sqlite' or 'postgresql'.")


@register(OPTIMIZERS, "optuna")
class OptunaOptimizer:
    def __init__(
        self,
        n_trials: int = 20,
        sampler: str = "tpe",
        sampler_params: Mapping[str, Any] | None = None,
        study_name: str | None = None,
        load_if_exists: bool = True,
        database: Mapping[str, Any] | None = None,
    ) -> None:
        if n_trials < 1:
            raise ValueError("n_trials must be positive.")
        if sampler not in {"tpe", "nsga2"}:
            raise ValueError("sampler must be 'tpe' or 'nsga2'.")
        if sampler_params is not None and not isinstance(sampler_params, Mapping):
            raise TypeError("sampler_params must be a mapping.")
        sampler_params = dict(sampler_params or {})
        if "seed" in sampler_params:
            raise ValueError(
                "Do not set sampler_params.seed; the repetition seed is applied automatically."
            )
        self.n_trials = n_trials
        self.sampler = sampler
        self.sampler_params = sampler_params
        self.study_name = study_name
        self.load_if_exists = load_if_exists
        self.database = database

    def optimize(self, objective, config: ExperimentConfig, seed: int):
        sampler = (
            optuna.samplers.TPESampler(seed=seed, **self.sampler_params)
            if self.sampler == "tpe"
            else optuna.samplers.NSGAIISampler(seed=seed, **self.sampler_params)
        )
        directions = [objective_config.direction for objective_config in config.objectives]
        create_kwargs = {
            "study_name": self.study_name or config.name,
            "sampler": sampler,
            "load_if_exists": self.load_if_exists,
            "storage": build_storage_url(self.database, config.output_dir),
        }
        study = optuna.create_study(directions=directions, **create_kwargs)
        completed_trials = sum(
            trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
        )
        remaining_trials = max(0, self.n_trials - completed_trials)
        if remaining_trials:
            study.optimize(objective, n_trials=remaining_trials)
        return study
