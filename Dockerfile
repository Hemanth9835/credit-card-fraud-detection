FROM python:3.11.14-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.12.8 /uv /usr/local/bin/uv

WORKDIR /app
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never

COPY .python-version pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY configs ./configs
COPY scripts/mlflow_foundation.py ./scripts/mlflow_foundation.py
RUN uv sync --locked --no-dev --no-editable

ARG RELEASE_VERSION=local
LABEL org.opencontainers.image.version="${RELEASE_VERSION}"
CMD ["python", "-m", "uvicorn", "fraud_detection.api:app", "--host", "0.0.0.0", "--port", "8000"]
