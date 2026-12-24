"""Interfaces shared by datasets, supervised estimators, and self-training algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from numpy.typing import NDArray

Array = NDArray[Any]


@dataclass(frozen=True)
class DatasetSplit:
    X_labeled: Array
    y_labeled: Array
    X_unlabeled: Array
    X_validation: Array
    y_validation: Array


@dataclass(frozen=True)
class DatasetBundle:
    split: DatasetSplit
    X_test: Array
    y_test: Array


@dataclass(frozen=True)
class IterationMetrics:
    iteration: int
    validation_accuracy: float
    accepted_samples: int
    remaining_pool: int
    pool_coverage: float


@dataclass(frozen=True)
class SelfTrainingResult:
    metrics: dict[str, float]
    history: tuple[IterationMetrics, ...]
    model: SupervisedModel


class DatasetLoader(ABC):
    @abstractmethod
    def load(self, seed: int) -> DatasetBundle:
        """Return a training split and keep the held-out test partition separate."""


class SupervisedModel(ABC):
    @abstractmethod
    def fit(self, X: Array, y: Array, seed: int | None = None) -> SupervisedModel:
        """Fit this classifier and return itself."""

    def fit_with_validation(
        self,
        X: Array,
        y: Array,
        X_validation: Array,
        y_validation: Array,
        seed: int | None = None,
    ) -> SupervisedModel:
        """Fit with optional validation-aware behavior when supported by the model."""
        return self.fit(X, y, seed=seed)

    @abstractmethod
    def predict_proba(self, X: Array) -> Array:
        """Return class probabilities for each input row."""


class SelfTrainingAlgorithm(ABC):
    @abstractmethod
    def fit(
        self,
        model: SupervisedModel,
        split: DatasetSplit,
        seed: int,
        trial_number: int | None = None,
    ) -> SelfTrainingResult:
        """Train with pseudo-labels and report validation-only objective metrics."""
