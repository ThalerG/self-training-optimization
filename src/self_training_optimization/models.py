"""Supervised classifier components used by self-training strategies."""

from __future__ import annotations

import inspect
from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .components import Array, SupervisedModel
from .registry import SUPERVISED_MODELS, register


@register(SUPERVISED_MODELS, "logistic_regression")
class LogisticRegressionModel(SupervisedModel):
    """Standardized logistic regression with a scikit-learn probability API."""

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 500,
        class_weight: str | None = None,
        **_: Any,
    ) -> None:
        if C <= 0:
            raise ValueError("C must be positive.")
        if max_iter < 1:
            raise ValueError("max_iter must be positive.")
        logistic_parameters: dict[str, Any] = {
            "max_iter": max_iter,
            "class_weight": class_weight,
        }
        if "alpha" in inspect.signature(LogisticRegression).parameters:
            logistic_parameters["alpha"] = 1.0 / C
        else:
            logistic_parameters["C"] = C
        self.classifier = LogisticRegression(**logistic_parameters)
        self.estimator = make_pipeline(
            StandardScaler(),
            self.classifier,
        )

    def fit(self, X: Array, y: Array, seed: int | None = None) -> LogisticRegressionModel:
        if seed is not None:
            self.classifier.set_params(random_state=seed)
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, X: Array) -> Array:
        return self.estimator.predict_proba(X)
