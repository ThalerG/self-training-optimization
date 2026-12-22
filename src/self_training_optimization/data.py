"""Built-in dataset loaders and reproducible train/validation/test splitting."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import numpy as np
from sklearn.datasets import fetch_openml, load_digits
from sklearn.model_selection import train_test_split

from .components import DatasetBundle, DatasetLoader, DatasetSplit
from .registry import DATASETS, register


class _SplitDataset(DatasetLoader):
    def __init__(
        self,
        labeled_samples: int,
        validation_fraction: float = 0.2,
        test_fraction: float = 0.2,
        pool_samples: int | None = None,
    ) -> None:
        if labeled_samples < 1:
            raise ValueError("labeled_samples must be positive.")
        if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
            raise ValueError("validation_fraction and test_fraction must be between 0 and 1.")
        if validation_fraction + test_fraction >= 1:
            raise ValueError("validation_fraction + test_fraction must be less than 1.")
        if pool_samples is not None and pool_samples < 1:
            raise ValueError("pool_samples must be positive when provided.")
        self.labeled_samples = labeled_samples
        self.validation_fraction = validation_fraction
        self.test_fraction = test_fraction
        self.pool_samples = pool_samples
        self._cached_data: tuple[np.ndarray, np.ndarray] | None = None

    @abstractmethod
    def _load_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Load and normalize the complete source dataset."""

    def load(self, seed: int) -> DatasetBundle:
        if self._cached_data is None:
            self._cached_data = self._load_data()
        return self._split(*self._cached_data, seed)

    def _split(self, X: Any, y: Any, seed: int) -> DatasetBundle:
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        X_remaining, X_test, y_remaining, y_test = train_test_split(
            X,
            y,
            test_size=self.test_fraction,
            random_state=seed,
            stratify=y,
        )
        validation_share_of_remaining = self.validation_fraction / (1 - self.test_fraction)
        X_train, X_validation, y_train, y_validation = train_test_split(
            X_remaining,
            y_remaining,
            test_size=validation_share_of_remaining,
            random_state=seed,
            stratify=y_remaining,
        )
        if self.labeled_samples >= len(X_train):
            raise ValueError(
                f"labeled_samples ({self.labeled_samples}) must be smaller than "
                f"the training partition ({len(X_train)})."
            )
        X_labeled, X_unlabeled, y_labeled, _ = train_test_split(
            X_train,
            y_train,
            train_size=self.labeled_samples,
            random_state=seed,
            stratify=y_train,
        )
        if self.pool_samples is not None and self.pool_samples < len(X_unlabeled):
            X_unlabeled, _, _, _ = train_test_split(
                X_unlabeled,
                np.zeros(len(X_unlabeled), dtype=np.int8),
                train_size=self.pool_samples,
                random_state=seed,
            )
        return DatasetBundle(
            split=DatasetSplit(
                X_labeled=X_labeled,
                y_labeled=y_labeled,
                X_unlabeled=X_unlabeled,
                X_validation=X_validation,
                y_validation=y_validation,
            ),
            X_test=X_test,
            y_test=y_test,
        )


@register(DATASETS, "digits")
class DigitsDataset(_SplitDataset):
    """Offline scikit-learn digits dataset, useful for smoke runs and examples."""

    def _load_data(self) -> tuple[np.ndarray, np.ndarray]:
        dataset = load_digits()
        X = dataset.data.astype(np.float32) / 16.0
        return X, dataset.target


@register(DATASETS, "mnist_openml")
class MNISTOpenMLDataset(_SplitDataset):
    """MNIST loaded from OpenML and normalized to the [0, 1] range."""

    def __init__(self, labeled_samples: int = 130, **kwargs: Any) -> None:
        super().__init__(labeled_samples=labeled_samples, **kwargs)

    def _load_data(self) -> tuple[np.ndarray, np.ndarray]:
        dataset = fetch_openml(
            "mnist_784",
            version=1,
            as_frame=False,
            parser="auto",
        )
        X = np.asarray(dataset.data, dtype=np.float32) / 255.0
        return X, dataset.target.astype(np.int64)


class _TorchvisionBenchmarkDataset(DatasetLoader):
    """Dataset with official train/test partitions and an optional SSL pool."""

    def __init__(
        self,
        labeled_samples: int,
        validation_fraction: float = 0.1,
        pool_samples: int | None = None,
        root: str = "data",
        download: bool = True,
    ) -> None:
        if labeled_samples < 1:
            raise ValueError("labeled_samples must be positive.")
        if not 0 < validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1.")
        if pool_samples is not None and pool_samples < 1:
            raise ValueError("pool_samples must be positive when provided.")
        self.labeled_samples = labeled_samples
        self.validation_fraction = validation_fraction
        self.pool_samples = pool_samples
        self.root = root
        self.download = download
        self._cached_splits: (
            tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray] | None
        ) = None
        self._cached_test: tuple[np.ndarray, np.ndarray] | None = None

    @abstractmethod
    def _load_splits(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
        """Return labeled train, optional separate unlabeled, and official test data."""

    def load(self, seed: int) -> DatasetBundle:
        if self._cached_splits is None:
            self._cached_splits = self._load_splits()
        X_train, y_train, X_extra_pool, X_test, y_test = self._cached_splits

        y_train = np.asarray(y_train, dtype=np.int64)
        train_indices = np.arange(len(y_train))
        remaining_indices, validation_indices = train_test_split(
            train_indices,
            test_size=self.validation_fraction,
            random_state=seed,
            stratify=y_train,
        )
        if self.labeled_samples >= len(remaining_indices):
            raise ValueError(
                f"labeled_samples ({self.labeled_samples}) must be smaller than "
                f"the training partition ({len(remaining_indices)})."
            )
        labeled_indices, hidden_indices = train_test_split(
            remaining_indices,
            train_size=self.labeled_samples,
            random_state=seed,
            stratify=y_train[remaining_indices],
        )
        hidden_pool_size = len(hidden_indices)
        extra_pool_size = 0 if X_extra_pool is None else len(X_extra_pool)
        combined_pool_size = hidden_pool_size + extra_pool_size
        if self.pool_samples is not None and self.pool_samples < combined_pool_size:
            selected_pool_indices = np.random.default_rng(seed).choice(
                combined_pool_size,
                size=self.pool_samples,
                replace=False,
            )
        else:
            selected_pool_indices = np.arange(combined_pool_size)

        selected_hidden = selected_pool_indices[selected_pool_indices < hidden_pool_size]
        pool_parts = [self._flatten_images(X_train[hidden_indices[selected_hidden]])]
        selected_extra = selected_pool_indices[selected_pool_indices >= hidden_pool_size]
        if X_extra_pool is not None and len(selected_extra):
            pool_parts.append(self._flatten_images(X_extra_pool[selected_extra - hidden_pool_size]))
        X_unlabeled = np.concatenate(pool_parts, axis=0)

        X_labeled = self._flatten_images(X_train[labeled_indices])
        y_labeled = y_train[labeled_indices]
        X_validation = self._flatten_images(X_train[validation_indices])
        y_validation = y_train[validation_indices]
        if self._cached_test is None:
            self._cached_test = (
                self._flatten_images(X_test),
                np.asarray(y_test, dtype=np.int64),
            )
        X_test, y_test = self._cached_test

        return DatasetBundle(
            split=DatasetSplit(
                X_labeled=X_labeled,
                y_labeled=y_labeled,
                X_unlabeled=X_unlabeled,
                X_validation=X_validation,
                y_validation=y_validation,
            ),
            X_test=X_test,
            y_test=y_test,
        )

    @staticmethod
    def _flatten_images(images: np.ndarray) -> np.ndarray:
        images = np.asarray(images)
        needs_scaling = np.issubdtype(images.dtype, np.integer) or (
            images.size > 0 and images.max() > 1
        )
        images = np.asarray(images, dtype=np.float32)
        if needs_scaling:
            images = images / 255.0
        return np.ascontiguousarray(images.reshape(len(images), -1))


@register(DATASETS, "cifar10")
class CIFAR10Dataset(_TorchvisionBenchmarkDataset):
    """CIFAR-10 official train/test split; hidden train labels form the SSL pool."""

    def __init__(self, labeled_samples: int = 4000, **kwargs: Any) -> None:
        super().__init__(labeled_samples=labeled_samples, **kwargs)

    def _load_splits(
        self,
    ) -> tuple[np.ndarray, np.ndarray, None, np.ndarray, np.ndarray]:
        from torchvision.datasets import CIFAR10

        train = CIFAR10(root=self.root, train=True, download=self.download)
        test = CIFAR10(root=self.root, train=False, download=self.download)
        return (
            train.data,
            np.asarray(train.targets),
            None,
            test.data,
            np.asarray(test.targets),
        )


@register(DATASETS, "stl10")
class STL10Dataset(_TorchvisionBenchmarkDataset):
    """STL-10's labeled, official unlabeled, and test partitions for SSL experiments."""

    def __init__(self, labeled_samples: int = 1000, **kwargs: Any) -> None:
        super().__init__(labeled_samples=labeled_samples, **kwargs)

    def _load_splits(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        from torchvision.datasets import STL10

        train = STL10(root=self.root, split="train", download=self.download)
        unlabeled = STL10(root=self.root, split="unlabeled", download=self.download)
        test = STL10(root=self.root, split="test", download=self.download)
        return (
            train.data,
            np.asarray(train.labels),
            unlabeled.data,
            test.data,
            np.asarray(test.labels),
        )
