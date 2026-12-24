"""Iterative pseudo-labeling algorithms and their measurable outputs."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score

from .components import (
    DatasetSplit,
    IterationMetrics,
    SelfTrainingAlgorithm,
    SelfTrainingResult,
    SupervisedModel,
)
from .registry import SELF_TRAINING_ALGORITHMS, register


@register(SELF_TRAINING_ALGORITHMS, "threshold")
class ThresholdSelfTraining(SelfTrainingAlgorithm):
    """Add high-confidence pseudo-labels in rounds until no new labels are selected."""

    def __init__(self, threshold: float = 0.8, max_iter: int = 10) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1].")
        if max_iter < 1:
            raise ValueError("max_iter must be positive.")
        self.threshold = threshold
        self.max_iter = max_iter

    def fit(
        self,
        model: SupervisedModel,
        split: DatasetSplit,
        seed: int,
        trial_number: int | None = None,
    ) -> SelfTrainingResult:
        X_labeled = split.X_labeled.copy()
        y_labeled = split.y_labeled.copy()
        X_pool = split.X_unlabeled.copy()
        initial_pool_size = len(X_pool)
        history: list[IterationMetrics] = []

        for iteration in range(1, self.max_iter + 1):
            trial_label = f"trial={trial_number} " if trial_number is not None else ""
            print(
                f"[self-training] {trial_label}repetition_seed={seed} "
                f"iteration={iteration}/{self.max_iter} fit_seed={seed} "
                f"labeled_samples={len(X_labeled)} pool_samples={len(X_pool)}",
                flush=True,
            )
            model.fit_with_validation(
                X_labeled,
                y_labeled,
                split.X_validation,
                split.y_validation,
                seed=seed,
            )
            accepted = 0
            if len(X_pool):
                probabilities = model.predict_proba(X_pool)
                confidence = probabilities.max(axis=1)
                pseudo_labels = probabilities.argmax(axis=1)
                selected = confidence >= self.threshold
                accepted = int(selected.sum())
                X_labeled = np.concatenate((X_labeled, X_pool[selected]), axis=0)
                y_labeled = np.concatenate((y_labeled, pseudo_labels[selected]), axis=0)
                X_pool = X_pool[~selected]

            validation_accuracy = float(
                accuracy_score(
                    split.y_validation,
                    model.predict_proba(split.X_validation).argmax(axis=1),
                )
            )
            coverage = (
                (initial_pool_size - len(X_pool)) / initial_pool_size if initial_pool_size else 0.0
            )
            history.append(
                IterationMetrics(
                    iteration=iteration,
                    validation_accuracy=validation_accuracy,
                    accepted_samples=accepted,
                    remaining_pool=len(X_pool),
                    pool_coverage=float(coverage),
                )
            )
            print(
                f"[self-training] {trial_label}iteration={iteration} "
                f"accepted_samples={accepted} remaining_pool={len(X_pool)} "
                f"pool_coverage={coverage:.4f}",
                flush=True,
            )
            if accepted == 0:
                break

        if history and history[-1].accepted_samples:
            trial_label = f"trial={trial_number} " if trial_number is not None else ""
            print(
                f"[self-training] {trial_label}final_fit_seed={seed} "
                f"labeled_samples={len(X_labeled)}",
                flush=True,
            )
            model.fit_with_validation(
                X_labeled,
                y_labeled,
                split.X_validation,
                split.y_validation,
                seed=seed,
            )
        final_accuracy = float(
            accuracy_score(
                split.y_validation,
                model.predict_proba(split.X_validation).argmax(axis=1),
            )
        )
        final_coverage = history[-1].pool_coverage if history else 0.0
        return SelfTrainingResult(
            metrics={
                "validation_accuracy": final_accuracy,
                "pool_coverage": float(final_coverage),
                "iterations": float(len(history)),
                "pseudo_labeled_samples": float(initial_pool_size - len(X_pool)),
            },
            history=tuple(history),
            model=model,
        )
