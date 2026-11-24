FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS build
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev && uv run --no-sync fraud-train --out /app/models/model.joblib

FROM python:3.12-slim-bookworm
WORKDIR /app
RUN useradd --system --uid 10001 app
COPY --from=build --chown=app /app /app
USER app
ENV PATH="/app/.venv/bin:$PATH" FRAUD_MODEL_PATH=/app/models/model.joblib OMP_NUM_THREADS=1
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "fraud_scoring.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--limit-concurrency", "200", "--timeout-keep-alive", "5", "--no-server-header"]
