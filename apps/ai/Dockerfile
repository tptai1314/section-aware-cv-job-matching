# frevia-ai — Dịch vụ AI nội bộ (FastAPI)
#
# Đọc file CV (PDF/DOCX, hỗ trợ OCR tiếng Việt/Anh), trích xuất thông tin có cấu trúc
# bằng LLM (Google Gemini API làm mặc định chính hoặc tùy chọn Ollama qwen3:4b),
# sinh embedding đa ngôn ngữ bằng BAAI/bge-m3 (1,024 chiều) lưu trên PostgreSQL pgvector.
#
# Cách chạy local:
#     pip install -r apps/ai/requirements.txt
#     copy apps/ai/.env.example apps/ai/.env -> cấu hình DATABASE_URL và LLM_PROVIDER
#     uvicorn app.main:app --app-dir apps/ai --port 8003
#
# Endpoint chính:
#     GET  /healthz
#     GET  /readyz
#     POST /api/v1/ai/analyze-cv        (multipart, field `file`) — contract chuẩn của NestJS
#     POST /internal/extract-cv         (alias của analyze-cv)
#     POST /internal/extract-job        (JSON {title?, text})
#     POST /internal/embeddings         (JSON {texts})
#     POST /internal/index              (upsert vector vào PostgreSQL pgvector `ai.document_embeddings`)
#     POST /internal/index/delete       (xoá vector trong PostgreSQL pgvector)
#     POST /internal/recommend          (2-stage pgvector HNSW + Hybrid Reranking, hoặc stateless)
#     POST /internal/explain            (giải thích độ khớp có trích dẫn nguyên văn)
#     POST /internal/jobs               (hàng đợi bất đồng bộ PostgreSQL `ai.processing_jobs`)
#     GET  /internal/jobs/{job_id}      (status/step/progress)
#     DELETE /internal/jobs/{job_id}    (hủy job PENDING)
#     POST /internal/jobs/{job_id}/retry (retry job FAILED)
#
# Build context = repo root (vì copy thêm `src/` package cvjd + `configs/`).

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    PORT=8003 \
    EMBED_MODEL=BAAI/bge-m3 \
    EMBED_DIM=1024

WORKDIR /app

COPY apps/ai/requirements.txt requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY apps/ai/app app
COPY src src
COPY configs configs

EXPOSE 8003

# Không chạy healthcheck bằng uvicorn --reload; entrypoint đơn giản.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8003}"]