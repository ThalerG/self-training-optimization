# Self-Training Optimization

An extensible research framework for comparing single- and multi-objective
hyperparameter optimization of semi-supervised self-training. Experiments are
declared in YAML, composed from interchangeable Python components, and stored
as Optuna studies.

Historical result artifacts remain under `resultados/`; all new experiments
use the package and configuration-driven runner described below.

## Install

Python 3.10 or later and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync --extra dev --extra analysis
```

The framework's current built-in classifier is scikit-learn Logistic
Regression, so its core does not require PyTorch. Install the optional `vision`
extra when adding or using custom PyTorch-based components:

```bash
uv sync --extra dev --extra analysis --extra vision
```

For PostgreSQL-backed Optuna studies, install the driver extra:

```bash
uv sync --extra dev --extra postgres
```

## Run an experiment

```bash
uv run sto configs/digits-smoke.yml
```

The smoke configuration uses scikit-learn's built-in digits dataset and runs
two short trials without downloading data. For an MNIST multi-objective study:

```bash
uv run sto configs/mnist-multiobjective.yml
```

For the matching single-objective accuracy study, use the same fixed data split,
model search space, and trial budget with TPE:

```bash
uv run sto configs/mnist-singleobjective.yml
```

The MNIST dataset is downloaded from OpenML on first use. Each example config
sets its own `output_dir`, so its SQLite database and `trials.csv` stay isolated
under a separate subfolder of `outputs/`. You can also use the module entry
point without installing the console script:

```bash
uv run python -m self_training_optimization.cli configs/digits-smoke.yml
```

## Experiment configuration

Each YAML file defines independent components for `data`, `supervised_model`,
`self_training`, and `optimizer`. Every component has a registered name, fixed
parameters, and (where appropriate) an Optuna `search_space`. Set `seed` for
the Optuna sampler, and list distinct experiment seeds under `repetitions.seeds`:

```yaml
seed: 42
repetitions:
  seeds: [42, 43, 44, 45, 46]
```

Each Optuna trial evaluates its hyperparameters on every listed seed. The
study optimizes the **mean** of each objective across repetitions; sample
standard deviations and each repetition's metrics are saved in trial user
attributes and the exported CSV. If `repetitions` is omitted, the config's
single `seed` is used for one repetition.

Objectives name metrics emitted by self-training and specify their direction:

```yaml
objectives:
  - metric: validation_accuracy
    direction: maximize
  - metric: pool_coverage
    direction: maximize
```

`pool_coverage` is the fraction of the initial unlabeled pool assigned
pseudo-labels. It is an intermediate self-training measure, not a held-out test
score. Validation data is used for optimization; test data is separated by the
dataset loader and is never read by the optimization objective. Choose objective
directions to match the research question (for example, minimizing labeled
sample use is different from maximizing pool coverage).

Supported search-space types are `int`, `float`, and `categorical`. Optuna
samplers currently include `tpe` (single- or multi-objective) and `nsga2`
(multi-objective). The example MNIST configuration uses NSGA-II with accuracy
and pool coverage.

The optimizer's `database` parameter selects either `sqlite` or `postgresql`.
SQLite paths are resolved relative to the experiment's `output_dir`. For
PostgreSQL, keep credentials out of YAML and configure the URL through an
environment variable:

```yaml
optimizer:
  name: optuna
  params:
    database:
      type: postgresql
      url_env: STO_DATABASE_URL
```

```bash
export STO_DATABASE_URL='postgresql+psycopg://USER:PASSWORD@HOST:5432/DATABASE'
uv run sto configs/mnist-multiobjective.yml
```

The database URL must use SQLAlchemy's `postgresql+psycopg://` scheme.

## Architecture

```text
src/self_training_optimization/
  config.py         YAML parsing and validation
  components.py     Dataset, classifier, and self-training interfaces
  registry.py       Component registration and construction
  data.py           Reproducible dataset splits (digits and MNIST/OpenML)
  models.py         Supervised classifiers
  self_training.py  Threshold pseudo-labeling and per-iteration metrics
  optimization.py   Optuna sampler and study lifecycle
  runner.py         Experiment composition and objective evaluation
  cli.py            Command-line entry point
configs/
  digits-smoke.yml
  mnist-singleobjective.yml
  mnist-multiobjective.yml
tests/
```

### Adding components

Implement the relevant interface in `components.py`, then register the class
with `register` from `registry.py`. Component constructors receive the YAML
`params`; supervised models implement `fit` and `predict_proba`, while
self-training algorithms return a `SelfTrainingResult` with numeric metrics.
For plugins outside this package, add their importable module paths to the YAML
`plugins` list; importing a plugin should register its component.

New objective metrics can be added to `SelfTrainingResult.metrics` and selected
in the YAML `objectives` list. Avoid using held-out test labels for tuning or
trial selection.

## Development

```bash
uv run pytest
uv run ruff check src tests
```

New components and experiments should be added to the package rather than
reintroducing dataset-specific standalone scripts.
