"""Small explicit registries for user-extensible experiment components."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")
Registry = dict[str, type[Any]]

DATASETS: Registry = {}
SUPERVISED_MODELS: Registry = {}
SELF_TRAINING_ALGORITHMS: Registry = {}
OPTIMIZERS: Registry = {}


def register(registry: Registry, name: str) -> Callable[[type[T]], type[T]]:
    def decorator(component: type[T]) -> type[T]:
        if name in registry:
            raise ValueError(f"Component '{name}' is already registered.")
        registry[name] = component
        return component

    return decorator


def create(registry: Registry, name: str, params: dict[str, Any]) -> Any:
    try:
        component = registry[name]
    except KeyError as error:
        available = ", ".join(sorted(registry)) or "(none)"
        raise ValueError(f"Unknown component '{name}'. Available: {available}.") from error
    return component(**params)
