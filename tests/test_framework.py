from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import optuna
import pytest

from self_training_optimization.components import DatasetSplit, SupervisedModel
from self_training_optimization.config import (
    ComponentConfig,
    ExperimentConfig,
    ObjectiveConfig,
    load_config,
)
from self_training_optimization.data import DigitsDataset, STL10Dataset
from self_training_optimization.optimization import OptunaOptimizer, build_storage_url
from self_training_optimization.runner import run_experiment
from self_training_optimization.self_training import ThresholdSelfTraining


class ConfidentClassifier(SupervisedModel):
    def fit(self, X, y, seed=None):
        self.classes_ = np.unique(y)
        self.seeds = getattr(self, "seeds", []) + [seed]
        return self

    def predict_proba(self, X):
        return np.tile([0.95, 0.05], (len(X), 1))


def test_threshold_self_training_reports_pool_coverage():
    split = DatasetSplit(
        X_labeled=np.array([[0.0], [1.0]]),
        y_labeled=np.array([0, 1]),
        X_unlabeled=np.array([[2.0], [3.0], [4.0]]),
        X_validation=np.array([[5.0], [6.0]]),
        y_validation=np.array([0, 0]),
    )

    result = ThresholdSelfTraining(threshold=0.8, max_iter=5).fit(
        ConfidentClassifier(), split, seed=7
    )

    assert result.metrics["pool_coverage"] == 1.0
    assert result.metrics["pseudo_labeled_samples"] == 3.0
    assert result.metrics["iterations"] == 2.0
    assert result.history[-1].accepted_samples == 0
    assert result.metrics["validation_accuracy"] == 1.0
    assert result.model.seeds == [7, 7]


def test_threshold_self_training_handles_an_empty_pool():
    split = DatasetSplit(
        X_labeled=np.array([[0.0], [1.0]]),
        y_labeled=np.array([0, 1]),
        X_unlabeled=np.empty((0, 1)),
        X_validation=np.array([[5.0], [6.0]]),
        y_validation=np.array([0, 0]),
    )

    result = ThresholdSelfTraining().fit(ConfidentClassifier(), split, seed=0)

    assert result.metrics["pool_coverage"] == 0.0
    assert result.metrics["pseudo_labeled_samples"] == 0.0
    assert len(result.history) == 1
    assert result.model.seeds == [0]


def test_threshold_self_training_fits_final_pseudo_labels_when_iteration_limit_reached():
    split = DatasetSplit(
        X_labeled=np.array([[0.0], [1.0]]),
        y_labeled=np.array([0, 1]),
        X_unlabeled=np.array([[2.0], [3.0]]),
        X_validation=np.array([[5.0], [6.0]]),
        y_validation=np.array([0, 0]),
    )

    result = ThresholdSelfTraining(threshold=0.8, max_iter=1).fit(
        ConfidentClassifier(), split, seed=7
    )

    assert result.metrics["pseudo_labeled_samples"] == 2.0
    assert result.model.seeds == [7, 7]


def test_digits_split_is_reproducible_and_keeps_test_data_separate():
    dataset = DigitsDataset(
        labeled_samples=100,
        validation_fraction=0.2,
        test_fraction=0.2,
        pool_samples=200,
    )

    first = dataset.load(seed=23)
    second = dataset.load(seed=23)
    third = dataset.load(seed=24)

    np.testing.assert_array_equal(first.split.X_labeled, second.split.X_labeled)
    np.testing.assert_array_equal(first.split.y_validation, second.split.y_validation)
    assert not np.array_equal(first.split.X_labeled, third.split.X_labeled)
    assert len(first.split.X_labeled) == 100
    assert len(first.split.X_unlabeled) == 200
    assert len(first.X_test) > 0
    assert not hasattr(first.split, "X_test")
    assert not np.shares_memory(first.X_test, first.split.X_labeled)


def test_stl10_loader_combines_hidden_labeled_partition_and_official_unlabeled_pool(
    monkeypatch,
):
    X_train = np.arange(100, dtype=np.uint8).reshape(100, 1, 1, 1)
    y_train = np.repeat(np.arange(10), 10)
    X_unlabeled = np.arange(150, 170, dtype=np.uint8).reshape(20, 1, 1, 1)
    X_test = np.arange(230, 240, dtype=np.uint8).reshape(10, 1, 1, 1)
    y_test = np.arange(10)
    dataset = STL10Dataset(
        labeled_samples=20,
        validation_fraction=0.2,
        pool_samples=None,
    )
    monkeypatch.setattr(
        dataset,
        "_load_splits",
        lambda: (X_train, y_train, X_unlabeled, X_test, y_test),
    )

    first = dataset.load(seed=13)
    repeated = dataset.load(seed=13)

    assert len(first.split.X_labeled) == 20
    assert len(first.split.X_validation) == 20
    assert len(first.split.X_unlabeled) == 80
    assert len(first.X_test) == 10
    assert len(first.split.y_labeled) == 20
    assert set(np.unique(first.split.y_labeled)) == set(range(10))
    np.testing.assert_array_equal(first.split.X_labeled, repeated.split.X_labeled)
    np.testing.assert_array_equal(first.split.X_unlabeled, repeated.split.X_unlabeled)
    np.testing.assert_allclose(first.X_test[:, 0], X_test.reshape(-1) / 255.0)
    assert np.isin(
        X_unlabeled.reshape(-1).astype(np.float32) / 255.0,
        first.split.X_unlabeled[:, 0],
    ).all()

    capped = STL10Dataset(
        labeled_samples=20,
        validation_fraction=0.2,
        pool_samples=30,
    )
    monkeypatch.setattr(
        capped,
        "_load_splits",
        lambda: (X_train, y_train, X_unlabeled, X_test, y_test),
    )
    capped_first = capped.load(seed=13)
    capped_repeated = capped.load(seed=13)
    assert len(capped_first.split.X_unlabeled) == 30
    np.testing.assert_array_equal(
        capped_first.split.X_unlabeled,
        capped_repeated.split.X_unlabeled,
    )


def test_yaml_config_validates_and_resolves_output_directory(tmp_path):
    config_path = tmp_path / "experiments" / "test.yml"
    config_path.parent.mkdir()
    config_path.write_text(
        """
name: test-run
output_dir: ../artifacts
data: {name: digits, params: {}}
supervised_model: {name: logistic_regression, params: {}}
self_training: {name: threshold, params: {}}
optimizer: {name: optuna, params: {n_trials: 1}}
objectives:
  - {metric: validation_accuracy, direction: maximize}
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.output_dir == tmp_path / "artifacts"
    assert config.objectives[0].metric == "validation_accuracy"
    assert config.repetition_seeds == (42,)


def test_yaml_config_resolves_log_file_relative_to_config(tmp_path):
    config_path = tmp_path / "experiments" / "test.yml"
    config_path.parent.mkdir()
    config_path.write_text(
        """
name: test-run
log_file: logs/run.log
data: {name: digits}
supervised_model: {name: logistic_regression}
self_training: {name: threshold}
optimizer: {name: optuna}
objectives:
  - {metric: validation_accuracy, direction: maximize}
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.log_file == tmp_path / "experiments" / "logs" / "run.log"


def test_yaml_config_loads_explicit_repetition_seeds(tmp_path):
    config_path = tmp_path / "repetitions.yml"
    config_path.write_text(
        """
name: repeated-run
repetitions:
  seeds: [3, 17, 29]
data: {name: digits}
supervised_model: {name: logistic_regression}
self_training: {name: threshold}
optimizer: {name: optuna}
objectives:
  - {metric: validation_accuracy, direction: maximize}
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.repetition_seeds == (3, 17, 29)


def test_example_case_studies_have_isolated_output_directories():
    config_directory = Path(__file__).resolve().parents[1] / "configs"
    config_files = (
        "digits-smoke.yml",
        "mnist-singleobjective.yml",
        "mnist-multiobjective.yml",
        "mnist-cnn-gpu.yml",
        "cifar10-semi-supervised.yml",
        "stl10-semi-supervised.yml",
    )

    output_directories = [
        load_config(config_directory / config_file).output_dir for config_file in config_files
    ]

    assert len(set(output_directories)) == len(config_files)


def test_gpu_cnn_stress_config_has_many_parameters_and_repetitions():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "mnist-cnn-gpu.yml"

    config = load_config(config_path)

    assert config.repetition_seeds == (42, 43, 44)
    assert config.supervised_model.params["device"] == "cuda"
    assert len(config.supervised_model.search_space) + len(config.self_training.search_space) == 13
    assert config.optimizer.params["n_trials"] == 30


def test_stl10_config_uses_pytorch_wide_resnet_and_large_search():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "stl10-semi-supervised.yml"

    config = load_config(config_path)

    assert "self_training_optimization.torch_models" in config.plugins
    assert config.supervised_model.name == "torch_stl10_wide_resnet"
    assert config.supervised_model.params["device"] == "cuda"
    assert config.supervised_model.params["max_epochs"] == 200
    assert config.supervised_model.params["patience"] == 50
    assert config.supervised_model.params["validation_check_interval"] == 5
    assert config.supervised_model.params["batch_size"] == 128
    assert "epochs" not in config.supervised_model.search_space
    assert "batch_size" not in config.supervised_model.search_space
    assert config.self_training.params["max_iter"] == 100
    assert "max_iter" not in config.self_training.search_space
    assert (
        len(config.supervised_model.search_space) + len(config.self_training.search_space)
        == 7
    )
    assert config.optimizer.params["n_trials"] == 100


def test_stl10_wide_resnet_stops_after_validation_loss_patience(monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    from self_training_optimization import torch_models

    class FixedLogits(torch.nn.Module):
        def __init__(self, depth, widen_factor, dropout):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def forward(self, inputs):
            return self.anchor.expand(len(inputs), 10) * 0

    monkeypatch.setattr(torch_models, "_STL10WideResNet", FixedLogits)
    model = torch_models.TorchSTL10WideResNetModel(
        max_epochs=25,
        patience=10,
        validation_check_interval=5,
        batch_size=2,
        device="cpu",
    )
    X = np.zeros((2, 3 * 96 * 96), dtype=np.float32)
    y = np.array([0, 1])

    model.fit_with_validation(X, y, X, y, seed=7)

    assert model.epochs_trained_ == 15
    output = capsys.readouterr().out
    assert output.count("epoch=") == 3
    assert "training_loss=" in output
    assert "validation_loss=" in output
    assert "best_validation_loss=" in output
    assert "improved=yes" in output
    assert "improved=no" in output


def test_sampler_parameters_are_forwarded_and_seed_is_managed_per_repetition(tmp_path):
    config = _experiment_config(
        tmp_path,
        objectives=(ObjectiveConfig("validation_accuracy", "maximize"),),
        sampler="tpe",
        n_trials=1,
    )
    config = replace(config, repetition_seeds=(17,))
    optimizer_config = replace(
        config.optimizer,
        params={
            **config.optimizer.params,
            "sampler_params": {"n_startup_trials": 4, "multivariate": True},
        },
    )
    config = replace(config, optimizer=optimizer_config)

    with patch(
        "self_training_optimization.optimization.optuna.samplers.TPESampler",
        wraps=optuna.samplers.TPESampler,
    ) as sampler_factory:
        study = run_experiment(config)[0]

    sampler_factory.assert_called_once_with(
        seed=17,
        n_startup_trials=4,
        multivariate=True,
    )
    assert len(study.trials) == 1


def test_nsga2_sampler_parameters_are_forwarded(tmp_path):
    config = _experiment_config(
        tmp_path,
        objectives=(
            ObjectiveConfig("validation_accuracy", "maximize"),
            ObjectiveConfig("pool_coverage", "maximize"),
        ),
        sampler="nsga2",
        n_trials=1,
    )
    config = replace(config, repetition_seeds=(17,))
    optimizer_config = replace(
        config.optimizer,
        params={
            **config.optimizer.params,
            "sampler_params": {"population_size": 6, "crossover_prob": 0.75},
        },
    )
    config = replace(config, optimizer=optimizer_config)

    with patch(
        "self_training_optimization.optimization.optuna.samplers.NSGAIISampler",
        wraps=optuna.samplers.NSGAIISampler,
    ) as sampler_factory:
        study = run_experiment(config)[0]

    sampler_factory.assert_called_once_with(
        seed=17,
        population_size=6,
        crossover_prob=0.75,
    )
    assert len(study.trials) == 1


def test_sampler_seed_cannot_override_repetition_seed():
    with pytest.raises(ValueError, match="repetition seed"):
        OptunaOptimizer(sampler_params={"seed": 123})


def test_yaml_config_rejects_duplicate_repetition_seeds(tmp_path):
    config_path = tmp_path / "duplicate-seeds.yml"
    config_path.write_text(
        """
name: repeated-run
repetitions:
  seeds: [3, 3]
data: {name: digits}
supervised_model: {name: logistic_regression}
self_training: {name: threshold}
optimizer: {name: optuna}
objectives:
  - {metric: validation_accuracy, direction: maximize}
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unique seeds"):
        load_config(config_path)


def test_yaml_config_rejects_non_positive_log_search_range(tmp_path):
    config_path = tmp_path / "bad.yml"
    config_path.write_text(
        """
name: bad-run
data: {name: digits}
supervised_model:
  name: logistic_regression
  search_space: {C: {type: float, low: 0, high: 1, log: true}}
self_training: {name: threshold}
optimizer: {name: optuna}
objectives:
  - {metric: validation_accuracy, direction: maximize}
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="positive low value"):
        load_config(config_path)


def test_sqlite_database_path_is_relative_to_output_directory(tmp_path):
    database_path = tmp_path / "nested" / "studies.sqlite3"

    url = build_storage_url(
        {"type": "sqlite", "path": "nested/studies.sqlite3"},
        tmp_path,
    )

    assert url == f"sqlite:///{database_path.as_posix()}"
    assert database_path.parent.is_dir()


def test_default_database_is_sqlite_in_output_directory(tmp_path):
    url = build_storage_url(None, tmp_path)

    assert url == f"sqlite:///{(tmp_path / 'studies.sqlite3').as_posix()}"


def test_postgresql_database_url_can_come_from_environment(monkeypatch, tmp_path):
    url = "postgresql+psycopg://localhost:5432/experiments"
    monkeypatch.setenv("STO_DATABASE_URL", url)

    result = build_storage_url(
        {"type": "postgresql", "url_env": "STO_DATABASE_URL"},
        tmp_path,
    )

    assert result == url


def test_postgresql_database_requires_configured_url(monkeypatch, tmp_path):
    monkeypatch.delenv("STO_DATABASE_URL", raising=False)

    with pytest.raises(ValueError, match="is not set"):
        build_storage_url(
            {"type": "postgresql", "url_env": "STO_DATABASE_URL"},
            tmp_path,
        )


def _experiment_config(tmp_path, *, objectives, sampler, n_trials):
    return ExperimentConfig(
        name=f"{sampler}-smoke-test",
        repetition_seeds=(17, 29),
        data=ComponentConfig(
            "digits",
            {"labeled_samples": 100, "pool_samples": 100, "test_fraction": 0.2},
            {},
        ),
        supervised_model=ComponentConfig("logistic_regression", {"max_iter": 100}, {}),
        self_training=ComponentConfig(
            "threshold",
            {"max_iter": 2},
            {"threshold": {"type": "float", "low": 0.8, "high": 0.95}},
        ),
        optimizer=ComponentConfig(
            "optuna",
            {
                "n_trials": n_trials,
                "sampler": sampler,
                "sampler_params": (
                    {"population_size": 4} if sampler == "nsga2" else {"n_startup_trials": 3}
                ),
                "database": {"type": "sqlite", "path": "studies.sqlite3"},
            },
            {},
        ),
        objectives=objectives,
        output_dir=tmp_path,
    )


def test_multiobjective_study_runs_and_persists_trials(tmp_path):
    config = _experiment_config(
        tmp_path,
        objectives=(
            ObjectiveConfig("validation_accuracy", "maximize"),
            ObjectiveConfig("pool_coverage", "maximize"),
        ),
        sampler="nsga2",
        n_trials=2,
    )

    studies = run_experiment(config)

    assert len(studies) == 2
    assert (tmp_path / "studies.sqlite3").is_file()
    assert (tmp_path / "trials_seed_17.csv").is_file()
    assert (tmp_path / "trials_seed_29.csv").is_file()
    for seed, study in zip((17, 29), studies, strict=True):
        assert study.user_attrs["repetition_seed"] == seed
        assert study.study_name == f"nsga2-smoke-test-seed-{seed}"
        assert len(study.trials) == 2
        assert all(len(trial.values) == 2 for trial in study.trials)
        for trial in study.trials:
            assert trial.user_attrs["repetition_seed"] == seed
            assert trial.values[0] == pytest.approx(trial.user_attrs["validation_accuracy"])
            assert trial.values[1] == pytest.approx(trial.user_attrs["pool_coverage"])


def test_test_accuracy_is_stored_as_trial_user_attribute(tmp_path):
    config = _experiment_config(
        tmp_path,
        objectives=(ObjectiveConfig("validation_accuracy", "maximize"),),
        sampler="tpe",
        n_trials=1,
    )
    config = replace(config, repetition_seeds=(17,))

    study = run_experiment(config)[0]
    trial = study.trials[0]

    assert "validation_accuracy" in trial.user_attrs
    assert 0.0 <= trial.user_attrs["test_accuracy"] <= 1.0


def test_log_file_copies_print_output_and_preserves_console_output(tmp_path, capsys):
    config = _experiment_config(
        tmp_path,
        objectives=(ObjectiveConfig("validation_accuracy", "maximize"),),
        sampler="tpe",
        n_trials=1,
    )
    log_file = tmp_path / "logs" / "experiment.log"
    config = replace(config, repetition_seeds=(17,), log_file=log_file)

    run_experiment(config)

    assert "[optuna] trial=0" in capsys.readouterr().out
    assert "[optuna] trial=0" in log_file.read_text(encoding="utf-8")


def test_cli_summary_is_copied_to_configured_log_file(tmp_path, monkeypatch, capsys):
    config_path = tmp_path / "cli.yml"
    log_file = tmp_path / "logs" / "cli.log"
    config_path.write_text(
        f"""
name: cli-log-test
output_dir: {tmp_path / "output"}
log_file: {log_file}
data:
  name: digits
  params: {{labeled_samples: 100, pool_samples: 100, test_fraction: 0.2}}
supervised_model:
  name: logistic_regression
  params: {{max_iter: 100}}
self_training:
  name: threshold
  params: {{max_iter: 1}}
optimizer:
  name: optuna
  params: {{n_trials: 1}}
objectives:
  - {{metric: validation_accuracy, direction: maximize}}
""",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["sto", str(config_path)])

    from self_training_optimization.cli import main

    main()

    assert '"total_trials": 1' in capsys.readouterr().out
    assert '"total_trials": 1' in log_file.read_text(encoding="utf-8")


def test_single_objective_study_runs_with_tpe(tmp_path):
    config = _experiment_config(
        tmp_path,
        objectives=(ObjectiveConfig("validation_accuracy", "maximize"),),
        sampler="tpe",
        n_trials=1,
    )

    studies = run_experiment(config)

    assert len(studies) == 2
    for seed, study in zip((17, 29), studies, strict=True):
        assert study.user_attrs["repetition_seed"] == seed
        assert len(study.trials) == 1
        assert len(study.trials[0].values) == 1
        assert study.trials[0].state.name == "COMPLETE"


def test_study_resume_targets_completed_trial_count(tmp_path):
    base_config = _experiment_config(
        tmp_path,
        objectives=(ObjectiveConfig("validation_accuracy", "maximize"),),
        sampler="tpe",
        n_trials=2,
    )
    config = replace(base_config, repetition_seeds=(17,))

    initial_study = run_experiment(config)[0]
    assert len(initial_study.trials) == 2

    unchanged_study = run_experiment(config)[0]
    assert len(unchanged_study.trials) == 2

    extended_optimizer = replace(
        config.optimizer,
        params={**config.optimizer.params, "n_trials": 4},
    )
    extended_config = replace(config, optimizer=extended_optimizer)
    resumed_study = run_experiment(extended_config)[0]

    assert len(resumed_study.trials) == 4
    assert all(trial.state.name == "COMPLETE" for trial in resumed_study.trials)
    assert len((tmp_path / "trials_seed_17.csv").read_text().splitlines()) == 5
