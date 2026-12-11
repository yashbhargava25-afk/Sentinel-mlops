# syntax=docker/dockerfile:1
FROM python:3.11-slim AS builder
WORKDIR /app

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLPIPE_APP_DIR=/app

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src

RUN pip install --upgrade pip && pip install ".[boosting]"

# Pre-train a baseline model bundle inside /app/models & /app/data for instant startup
RUN python -m mlpipe.cli train --trials 2


FROM python:3.11-slim AS runtime
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    MLPIPE_APP_DIR=/app \
    MLPIPE_HOST=0.0.0.0 \
    MLPIPE_PORT=8000

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /app/configs ./configs
COPY --from=builder /app/src ./src
COPY --from=builder /app/models ./models
COPY --from=builder /app/data ./data
COPY --from=builder /app/artifacts ./artifacts

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health/live').getcode()==200 else 1)"

CMD ["python", "-m", "mlpipe.cli", "serve"]
