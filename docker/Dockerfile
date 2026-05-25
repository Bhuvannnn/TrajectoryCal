# syntax=docker/dockerfile:1
# TrajectoryCal API — multi-stage build with non-root runtime user.

FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

ENV TRAJECTORYCAL_CONFIG_DIR=/build/configs

RUN mkdir -p data/synthetic artifacts \
    && python scripts/generate_synthetic.py --count 80 \
    && python scripts/train_calibrator.py --legacy-flat --data-dir data --per-domain 80 --no-isotonic

FROM python:3.11-slim AS runtime

RUN groupadd --system --gid 10001 trajectorycal \
    && useradd --system --uid 10001 --gid trajectorycal --home-dir /app trajectorycal

WORKDIR /app

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /build/src ./src
COPY --from=builder /build/configs ./configs
COPY --from=builder /build/artifacts ./artifacts
COPY pyproject.toml README.md ./

ENV PYTHONPATH=/app/src \
    TRAJECTORYCAL_CONFIG_DIR=/app/configs \
    TRAJECTORYCAL_API_HOST=0.0.0.0 \
    TRAJECTORYCAL_API_PORT=8000 \
    TRAJECTORYCAL_SQLITE_PATH=/app/data/trajectorycal.db \
    TRAJECTORYCAL_MODEL_PATH=/app/artifacts/gac_calibrator.joblib

RUN mkdir -p /app/data \
    && chown -R trajectorycal:trajectorycal /app

USER trajectorycal

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "trajectorycal.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
