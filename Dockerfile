ARG NGC_PYTORCH_IMAGE=nvcr.io/nvidia/pytorch:26.11-py3
FROM ${NGC_PYTORCH_IMAGE}

WORKDIR /workspace

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m pip install --no-cache-dir -e ".[dev]"
