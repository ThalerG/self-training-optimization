"""Optional CUDA-enabled PyTorch classifiers for image experiments."""

from __future__ import annotations

import copy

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


class _WideBasicBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.shortcut = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = torch.relu(self.bn1(inputs))
        outputs = self.conv1(outputs)
        outputs = self.dropout(torch.relu(self.bn2(outputs)))
        outputs = self.conv2(outputs)
        return outputs + self.shortcut(inputs)


class _STL10WideResNet(nn.Module):
    def __init__(self, depth: int, widen_factor: int, dropout: float) -> None:
        super().__init__()
        blocks_per_group = (depth - 4) // 6
        channels = (16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor)
        self.stem = nn.Conv2d(3, channels[0], kernel_size=3, padding=1, bias=False)
        current_channels = channels[0]
        groups = []
        for group_index, out_channels in enumerate(channels[1:]):
            stride = 1 if group_index == 0 else 2
            blocks = [
                _WideBasicBlock(current_channels, out_channels, stride, dropout)
            ]
            blocks.extend(
                _WideBasicBlock(out_channels, out_channels, 1, dropout)
                for _ in range(blocks_per_group - 1)
            )
            groups.append(nn.Sequential(*blocks))
            current_channels = out_channels
        self.groups = nn.Sequential(*groups)
        self.final_bn = nn.BatchNorm2d(current_channels)
        self.classifier = nn.Linear(current_channels, 10)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.stem(inputs)
        outputs = self.groups(outputs)
        outputs = torch.relu(self.final_bn(outputs))
        outputs = nn.functional.adaptive_avg_pool2d(outputs, 1).flatten(start_dim=1)
        return self.classifier(outputs)


@register(SUPERVISED_MODELS, "torch_stl10_wide_resnet")
class TorchSTL10WideResNetModel(SupervisedModel):
    """Wide ResNet classifier for STL-10's 96x96 RGB images."""

    def __init__(
        self,
        depth: int = 28,
        widen_factor: int = 2,
        dropout: float = 0.0,
        learning_rate: float = 0.03,
        weight_decay: float = 0.0005,
        max_epochs: int = 200,
        patience: int = 100,
        validation_check_interval: int = 5,
        batch_size: int = 64,
        momentum: float = 0.9,
        device: str = "cuda",
        inference_batch_size: int = 128,
    ) -> None:
        if depth < 10 or (depth - 4) % 6:
            raise ValueError("depth must be at least 10 and satisfy (depth - 4) % 6 == 0.")
        if widen_factor < 1:
            raise ValueError("widen_factor must be positive.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        if learning_rate <= 0 or weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative.")
        if not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0, 1).")
        if max_epochs < 1 or patience < 1 or validation_check_interval < 1:
            raise ValueError("max_epochs, patience, and validation_check_interval must be positive.")
        if batch_size < 1 or inference_batch_size < 1:
            raise ValueError("batch sizes must be positive.")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in this PyTorch runtime.")
        self.depth = depth
        self.widen_factor = widen_factor
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_check_interval = validation_check_interval
        self.batch_size = batch_size
        self.momentum = momentum
        self.device = torch.device(device)
        self.inference_batch_size = inference_batch_size
        self.network: _STL10WideResNet | None = None
        self.epochs_trained_ = 0

    @staticmethod
    def _format_inputs(X: Array) -> np.ndarray:
        inputs = np.asarray(X, dtype=np.float32)
        if inputs.ndim == 2 and inputs.shape[1] == 3 * 96 * 96:
            inputs = inputs.reshape(-1, 3, 96, 96)
        elif inputs.ndim != 4 or inputs.shape[1:] != (3, 96, 96):
            raise ValueError(
                "STL-10 Wide ResNet expects flattened 27648-value rows or NCHW 3x96x96 images."
            )
        return np.ascontiguousarray(inputs)

    def fit(
        self,
        X: Array,
        y: Array,
        seed: int | None = None,
    ) -> TorchSTL10WideResNetModel:
        return self._fit(X, y, None, None, seed)

    def fit_with_validation(
        self,
        X: Array,
        y: Array,
        X_validation: Array,
        y_validation: Array,
        seed: int | None = None,
    ) -> TorchSTL10WideResNetModel:
        return self._fit(X, y, X_validation, y_validation, seed)

    def _fit(
        self,
        X: Array,
        y: Array,
        X_validation: Array | None,
        y_validation: Array | None,
        seed: int | None,
    ) -> TorchSTL10WideResNetModel:
        if (X_validation is None) != (y_validation is None):
            raise ValueError("X_validation and y_validation must be provided together.")
        if X_validation is not None and len(X_validation) == 0:
            raise ValueError("Validation data must not be empty.")
        seed = 0 if seed is None else seed
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        inputs = torch.from_numpy(self._format_inputs(X))
        labels = torch.as_tensor(np.asarray(y, dtype=np.int64))
        if not len(inputs):
            raise ValueError("Training data must not be empty.")
        loader = DataLoader(
            TensorDataset(inputs, labels),
            batch_size=min(self.batch_size, len(inputs)),
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            pin_memory=self.device.type == "cuda",
        )
        network = _STL10WideResNet(self.depth, self.widen_factor, self.dropout).to(self.device)
        self.network = network
        optimizer = torch.optim.SGD(
            network.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()
        validation_inputs = (
            torch.from_numpy(self._format_inputs(X_validation))
            if X_validation is not None
            else None
        )
        validation_labels = (
            torch.as_tensor(np.asarray(y_validation, dtype=np.int64))
            if y_validation is not None
            else None
        )
        best_validation_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        for epoch in range(1, self.max_epochs + 1):
            network.train()
            epoch_loss_sum = torch.zeros((), device=self.device)
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(network(batch_X), batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss_sum += loss.detach() * len(batch_y)
            self.epochs_trained_ = epoch
            should_validate = (
                validation_inputs is not None
                and (
                    epoch % self.validation_check_interval == 0
                    or epoch == self.max_epochs
                )
            )
            if should_validate:
                network.eval()
                loss_sum = 0.0
                with torch.inference_mode():
                    for start in range(0, len(validation_inputs), self.inference_batch_size):
                        batch_X = validation_inputs[
                            start : start + self.inference_batch_size
                        ].to(self.device, non_blocking=True)
                        batch_y = validation_labels[
                            start : start + self.inference_batch_size
                        ].to(self.device, non_blocking=True)
                        loss_sum += nn.functional.cross_entropy(
                            network(batch_X), batch_y, reduction="sum"
                        ).item()
                validation_loss = loss_sum / len(validation_inputs)
                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    best_state = copy.deepcopy(network.state_dict())
                    best_epoch = epoch
                    improved = True
                else:
                    improved = False
                print(
                    f"[STL-10 Wide ResNet seed={seed}] "
                    f"epoch={epoch}/{self.max_epochs} "
                    f"training_loss={(epoch_loss_sum / len(inputs)).item():.6f} "
                    f"validation_loss={validation_loss:.6f} "
                    f"best_validation_loss={best_validation_loss:.6f} "
                    f"improved={'yes' if improved else 'no'}",
                    flush=True,
                )
                if not improved and epoch - best_epoch >= self.patience:
                    break
        if best_state is not None:
            network.load_state_dict(best_state)
        return self

    def predict_proba(self, X: Array) -> Array:
        network = self.network
        if network is None:
            raise RuntimeError("The Wide ResNet must be fitted before calling predict_proba.")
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
                probabilities.append(torch.softmax(network(batch), dim=1).cpu().numpy())
        return np.concatenate(probabilities, axis=0)
