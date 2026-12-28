# Self-Training Optimization

An extensible research framework for comparing single- and multi-objective
hyperparameter optimization of semi-supervised self-training. Experiments are
declared in YAML, composed from interchangeable Python components, and stored
as Optuna studies.

## Install

Python 3.10 or later and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync --extra dev --extra analysis
```

The core requires scikit-learn; install the optional `vision` extra to use the
torchvision CIFAR-10 and STL-10 datasets and the built-in PyTorch image models:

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

The repository includes additional small-label benchmark examples:

```bash
uv run sto configs/cifar10-semi-supervised.yml
uv run sto configs/stl10-semi-supervised.yml
```

Both require `uv sync --extra vision --extra dev`. CIFAR-10 uses its official
train/test sets and hides the labels of the non-labeled training images for
self-training. STL-10 uses its official labeled train/test sets and the
separate 100,000-image unlabeled split; downloading that split requires several
gigabytes of disk space. Their files are cached under `data/` and results go
into separate directories under `outputs/`.

For CUDA/CNN work, use the persistent NVIDIA NGC PyTorch development container
through NVIDIA Container Toolkit. The Compose definition is in
[`compose.yaml`](./compose.yaml); open it from the repository root with
`code compose.yaml` or inspect the resolved settings with `docker compose config`.

```bash
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
mkdir -p .container-home
docker compose build cnn-gpu
docker compose up -d cnn-gpu
```

The container stays running as `self-learning-optimization`. Open an interactive
shell with:

```bash
docker exec -it self-learning-optimization bash
```

Or run commands directly in it. Check CUDA, run the unit tests, or launch the
full configured experiment:

```bash
docker exec self-learning-optimization python -c \
  "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
docker exec self-learning-optimization python -m pytest -W error::FutureWarning -q
docker exec -it self-learning-optimization \
  python -m self_training_optimization.cli configs/mnist-cnn-gpu.yml
```

This uses the official `nvcr.io/nvidia/pytorch:24.04-py3` image and NVIDIA
Container Toolkit. The configuration searches 13 CNN and self-training
parameters, runs 30 trials for each of three seeds (90 trials total), and
writes results to `outputs/cnn-gpu/`. CUDA is required; the model fails
explicitly rather than silently falling back to CPU. The database and
seed-specific CSV files are available on the host under that output directory.
Re-running the command resumes each study; completed trials are retained.

Stop the container without removing it, then start it again later:

```bash
docker compose stop cnn-gpu
docker compose start cnn-gpu
```

The project files and results live in the bind-mounted workspace, so they remain
available on the host. `docker compose down` removes the container; use `stop`
if you want to keep it for later.

You can also run the unit tests on the host with `uv sync --extra dev` followed
by `uv run pytest -W error::FutureWarning -q`.

The MNIST dataset is downloaded from OpenML on first use. Each example config
sets its own `output_dir`, so its SQLite database and per-seed CSVs stay
isolated under a separate subfolder of `outputs/`. Each seed produces a
`trials_seed_<seed>.csv` file. You can also use the module entry point without
installing the console script:

```bash
uv run python -m self_training_optimization.cli configs/digits-smoke.yml
```

## Experiment configuration

Each YAML file defines independent components for `data`, `supervised_model`,
`self_training`, and `optimizer`. Every component has a registered name, fixed
parameters, and (where appropriate) an Optuna `search_space`. List distinct
experiment seeds under `repetitions.seeds`:

```yaml
repetitions:
  seeds: [42, 43, 44, 45, 46]
```

Each listed seed runs an independent Optuna study with its own data split,
model randomness, and sampler seed. Every trial in that study evaluates only
that seed's metrics; no cross-seed aggregation is applied. `n_trials` is the
trial budget **per seed**, and each study's trials and CSV are named with that
seed. If `repetitions` is omitted, one study runs with seed `42`.

The configured `n_trials` is a target number of **completed** trials per
seed-study. Studies are resumed from the configured database: completed trials
are retained, only the remaining number are run, and failed trials do not count
toward the target. Re-running at the same target adds no trials; increasing the
target continues each seed-study independently.

Objectives name metrics emitted by self-training and specify their direction:

```yaml
objectives:
  - metric: validation_accuracy
    direction: maximize
  - metric: pool_coverage
    direction: maximize
```

All emitted self-training metrics continue to be stored as trial user
attributes. In addition, the runner evaluates the final model against the
held-out test partition and stores `test_accuracy` as a trial user attribute;
it is not an optimization objective. Inspecting test performance across trials
can still expose held-out results and bias later decisions.

Set `log_file` to copy stdout and stderr output to a file while retaining
console output. Relative paths are resolved from the YAML config directory,
and new run output is appended:

```yaml
log_file: logs/experiment.log
```

`pool_coverage` is the fraction of the initial unlabeled pool assigned
pseudo-labels. It is an intermediate self-training measure, not a held-out test
score. Validation data is used for optimization; test data is separated by the
dataset loader and is never read by the optimization objective. Choose objective
directions to match the research question (for example, minimizing labeled
sample use is different from maximizing pool coverage).

Supported search-space types are `int`, `float`, and `categorical`. Optuna
samplers currently include `tpe` (single- or multi-objective) and `nsga2`
(multi-objective). Set `optimizer.params.sampler_params` to pass options to the
selected Optuna sampler constructor. For example:

```yaml
optimizer:
  name: optuna
  params:
    sampler: tpe
    sampler_params:
      n_startup_trials: 20
      multivariate: true
```

The repetition seed is set automatically and must not be supplied in
`sampler_params`. See the CIFAR-10 and STL-10 examples for TPE and NSGA-II
settings. The example MNIST configuration uses NSGA-II with accuracy and pool
coverage.

The STL-10 Wide ResNet uses validation-loss early stopping. Configure its fixed
`max_epochs`, `patience` (in epochs), and `validation_check_interval` under
`supervised_model.params`; validation is checked every 5 epochs by default.
Batch size remains independently searchable in the example configuration.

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
  data.py           Reproducible splits (digits, MNIST/OpenML, CIFAR-10, STL-10)
  models.py         Supervised classifiers
  self_training.py  Threshold pseudo-labeling and per-iteration metrics
  optimization.py   Optuna sampler and study lifecycle
  runner.py         Experiment composition and objective evaluation
  cli.py            Command-line entry point
  torch_models.py   Optional CUDA CNN plugin
configs/
  digits-smoke.yml
  mnist-singleobjective.yml
  mnist-multiobjective.yml
  cnn-gpu.yml
  cifar10-semi-supervised.yml
  stl10-semi-supervised.yml
tests/
Dockerfile
compose.yaml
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
