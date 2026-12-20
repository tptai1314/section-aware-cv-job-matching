"""frevia-ai — service AI nội bộ (FastAPI)."""

from __future__ import annotations

import os
import sys

# On Windows, psycopg_binary's bundled OpenSSL DLL collides with pyarrow's DLL
# (triggering access violation 0xC0000005) if psycopg is imported before
# sentence_transformers/pyarrow. Pre-import sentence_transformers FIRST here.
if sys.platform == "win32":
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        import sentence_transformers  # noqa: F401
    except Exception:
        pass

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import db as db_mod
from . import errors, routes
from . import llm as llm_mod
from .config import Settings, load_settings
from .explain_tasks import ExplainTaskManager
from .feature_flags import FeatureFlagManager
from .processing.store import make_store
from .processing.worker import ProcessingWorker


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    logging.basicConfig(level=settings.log_level)

    llm_client = llm_mod.OllamaClient(settings)
    logging.getLogger("app.main").info(
        "LLM provider=%s model=%s", settings.llm_provider, settings.ollama_model
    )
    processing_store = make_store(settings)
    processing_worker = ProcessingWorker(processing_store, settings, llm_client)
    feature_flags = FeatureFlagManager(
        settings.database_url, ttl_s=settings.feature_flag_cache_ttl_s
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.processing_worker_enabled:
            # Load embedder (and pyarrow/sentence_transformers DLLs) on the MAIN thread
            # before starting worker threads — importing pyarrow from a non-main thread
            # triggers a Windows native access violation (0xC0000005).
            try:
                from .embeddings import get_embedder

                get_embedder(settings.embed_model, settings.embed_device)
                logging.getLogger("app.main").info(
                    "warmed up embedding model %s", settings.embed_model
                )
            except Exception as exc:
                logging.getLogger("app.main").warning(
                    "embedder warmup skipped (%s: %s)", type(exc).__name__, exc
                )
            processing_worker.start()
            if settings.database_url:
                from .recommend import get_pg_store

                pg_store = get_pg_store(settings)
                if pg_store is not None:
                    threading.Thread(
                        target=pg_store.preload_section_cache,
                        name="pgvector-section-preload",
                        daemon=True,
                    ).start()
        try:
            yield
        finally:
            processing_worker.stop()
            llm_client.close()
            db_mod.close_pools()

    app = FastAPI(title="frevia-ai", version="2.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.llm = llm_client
    app.state.processing_store = processing_store
    app.state.processing_worker = processing_worker
    app.state.feature_flags = feature_flags
    app.state.explain_manager = ExplainTaskManager(
        max_concurrency=settings.explain_max_concurrency
    )

    app.include_router(routes.router)

    @app.exception_handler(errors.ApiError)
    async def api_error_handler(_request: Request, exc: errors.ApiError):
        return JSONResponse(
            status_code=exc.status,
            content={"detail": exc.detail, "message": exc.message},
        )

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request):
        ok = request.app.state.llm.ping()
        depth = request.app.state.processing_store.queue_depth()
        return {
            "status": "ok" if ok else "unavailable",
            "queue_depth": depth.get("PENDING", 0),
            "processing": depth.get("PROCESSING", 0),
            "worker_alive": request.app.state.processing_worker.is_alive(),
        }

    return app


app = create_app()