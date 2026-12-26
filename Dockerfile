# syntax=docker/dockerfile:1

# ------------------------------------------------------------
# Builder
# ------------------------------------------------------------
FROM python:3.11-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /uvx /bin/

WORKDIR /app

ENV UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

# Copy project metadata and application source.
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/

# Install the complete locked production dependency set.
RUN uv sync \
    --locked \
    --no-dev \
    --no-editable \
    --extra api \
    --extra embeddings \
    --extra huggingface-tokenizer \
    --extra documents \
    --extra qdrant \
    --extra observability


# ------------------------------------------------------------
# Runtime
# ------------------------------------------------------------
FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}" \
    HF_HOME=/app/model-cache \
    HF_HUB_CACHE=/app/model-cache/hub \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    QDRANT_PERSIST_DIRECTORY=/app/data/qdrant

# Install runtime libraries required by CPU PyTorch and HTTPS.
RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        ca-certificates \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user and persistent-data mount points.
RUN groupadd --gid 10001 plugrag \
    && useradd \
        --uid 10001 \
        --gid 10001 \
        --create-home \
        --shell /usr/sbin/nologin \
        plugrag \
    && mkdir -p /app/data/qdrant /app/model-cache \
    && chown -R 10001:10001 /app

WORKDIR /app

COPY --from=builder --chown=10001:10001 /app/.venv /app/.venv

USER 10001:10001

EXPOSE 8000

# Application lifecycle readiness check.
HEALTHCHECK \
    --interval=30s \
    --timeout=5s \
    --start-period=60s \
    --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3)"]

# One worker because embedded local Qdrant is used.
CMD ["uvicorn", "plugrag.bootstrap.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
