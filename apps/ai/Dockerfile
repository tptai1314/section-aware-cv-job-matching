# frevia-ai — Dịch vụ AI Matching & CV Parsing (FastAPI, Port 8002)
# Build context = repo root (copy cả `src/` package cvjd + `configs/`).

FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONIOENCODING=utf-8 \
    HF_HUB_DISABLE_XET=1 \
    HF_HOME=/root/.cache/huggingface \
    PYTHONPATH=/app/src \
    PORT=8002 \
    EMBED_MODEL=BAAI/bge-m3 \
    EMBED_DIM=1024 \
    EMBED_DEVICE=cpu

WORKDIR /app

# 1) Install CPU-only PyTorch first (avoids ~2.5GB CUDA wheels)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

# 2) Install Python runtime requirements
COPY apps/ai/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

# 3) Copy application source, shared cvjd package, and configs
COPY apps/ai/app ./app
COPY src ./src
COPY configs ./configs

RUN mkdir -p /app/data/processing_files /root/.cache/huggingface

EXPOSE 8002

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8002} --timeout-keep-alive 75 --workers 1"]
