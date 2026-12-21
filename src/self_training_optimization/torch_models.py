"""Optional CUDA-enabled PyTorch classifiers for image experiments."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .components import Array, SupervisedModel
from .registry import SUPERVISED_MODELS, register


class _MNISTCNN(nn.Module):
    def __init__(
        self,
        n_filters1: int,
        n_filters2: int,
        n_fc1: int,
        n_fc2: int,
        dropout_conv: float,
        dropout_fc: float,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, n_filters1, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters1),
            nn.ReLU(),
            nn.Conv2d(n_filters1, n_filters1, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_conv),
            nn.Conv2d(n_filters1, n_filters2, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters2),
            nn.ReLU(),
            nn.Conv2d(n_filters2, n_filters2, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_filters2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_conv),
        )
        self.classifier = nn.Sequential(
            nn.Linear(n_filters2 * 7 * 7, n_fc1),
            nn.ReLU(),
            nn.Dropout(dropout_fc),
            nn.Linear(n_fc1, n_fc2),
            nn.ReLU(),
            nn.Dropout(dropout_fc),
            nn.Linear(n_fc2, 10),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs).flatten(start_dim=1)
        return self.classifier(features)


@register(SUPERVISED_MODELS, "torch_mnist_cnn")
class TorchMNISTCNNModel(SupervisedModel):
    """Train-from-scratch CNN whose fit and inference run on the configured device."""

    def __init__(
        self,
        n_filters1: int = 32,
        n_filters2: int = 64,
        n_fc1: int = 256,
        n_fc2: int = 128,
        dropout_conv: float = 0.25,
        dropout_fc: float = 0.3,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        epochs: int = 5,
        batch_size: int = 64,
        optimizer_name: str = "adamw",
        momentum: float = 0.9,
        device: str = "cuda",
        inference_batch_size: int = 512,
    ) -> None:
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in this PyTorch runtime.")
        if learning_rate <= 0 or weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative.")
        if epochs < 1 or batch_size < 1 or inference_batch_size < 1:
            raise ValueError("epochs and batch sizes must be positive.")
        if optimizer_name not in {"adam", "adamw", "sgd"}:
            raise ValueError("optimizer_name must be adam, adamw, or sgd.")
        if not 0 <= dropout_conv < 1 or not 0 <= dropout_fc < 1:
            raise ValueError("dropout rates must be in [0, 1).")
        self.architecture = {
            "n_filters1": n_filters1,
            "n_filters2": n_filters2,
            "n_fc1": n_fc1,
            "n_fc2": n_fc2,
            "dropout_conv": dropout_conv,
            "dropout_fc": dropout_fc,
        }
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.optimizer_name = optimizer_name
        self.momentum = momentum
        self.device = torch.device(device)
        self.inference_batch_size = inference_batch_size
        self.network: _MNISTCNN | None = None

    @staticmethod
    def _format_inputs(X: Array) -> np.ndarray:
        inputs = np.asarray(X, dtype=np.float32)
        if inputs.ndim == 2 and inputs.shape[1] == 28 * 28:
            inputs = inputs.reshape(-1, 1, 28, 28)
        elif inputs.ndim != 4 or inputs.shape[1:] != (1, 28, 28):
            raise ValueError("MNIST CNN expects flattened 784-value rows or NCHW 1x28x28 images.")
        return np.ascontiguousarray(inputs)

    def fit(
        self,
        X: Array,
        y: Array,
        seed: int | None = None,
    ) -> TorchMNISTCNNModel:
        seed = 0 if seed is None else seed
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        inputs = torch.from_numpy(self._format_inputs(X))
        labels = torch.as_tensor(np.asarray(y, dtype=np.int64))
        generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            TensorDataset(inputs, labels),
            batch_size=min(self.batch_size, len(inputs)),
            shuffle=True,
            generator=generator,
            pin_memory=self.device.type == "cuda",
        )
        network = _MNISTCNN(**self.architecture).to(self.device)
        self.network = network
        optimizer_classes: dict[str, type[torch.optim.Optimizer]] = {
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
            "sgd": torch.optim.SGD,
        }
        optimizer_params: dict[str, float] = {
            "lr": self.learning_rate,
            "weight_decay": self.weight_decay,
        }
        if self.optimizer_name == "sgd":
            optimizer_params["momentum"] = self.momentum
        optimizer = optimizer_classes[self.optimizer_name](
            network.parameters(),
            **optimizer_params,
        )
        criterion = nn.CrossEntropyLoss()
        for _ in range(self.epochs):
            network.train()
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(network(batch_X), batch_y)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X: Array) -> Array:
        network = self.network
        if network is None:
            raise RuntimeError("The CNN must be fitted before calling predict_proba.")
        inputs = self._format_inputs(X)
        if not len(inputs):
            return np.empty((0, 10), dtype=np.float32)
        network.eval()
        probabilities = []
        with torch.inference_mode():
            for start in range(0, len(inputs), self.inference_batch_size):
                batch = torch.from_numpy(inputs[start : start + self.inference_batch_size]).to(
                    self.device, non_blocking=True
                )
                logits = network(batch)
                probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(probabilities, axis=0)
