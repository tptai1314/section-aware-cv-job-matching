"""Unit tests verifying Admin AI Queue concurrency Business Rules BR-01..BR-10."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.processing import store as store_mod


def _settings(tmp_path) -> Settings:
    return Settings(
        ollama_url="http://127.0.0.1:11434",
        ollama_model="qwen3:4b",
        ollama_timeout_s=30,
        max_upload_mb=10,
        max_pages=10,
        max_llm_chars=12000,
        ocr_enabled=False,
        ocr_langs="eng",
        strict_evidence=True,
        allow_legacy_doc=False,
        embed_model="BAAI/bge-m3",
        embed_device="cpu",
        log_level="WARNING",
        database_url=None,
        chroma_path=None,
        processing_db_path=str(tmp_path / "queue_br.db"),
        processing_files_dir=str(tmp_path / "files"),
        processing_worker_enabled=False,
    )


def test_br01_and_br02_bulk_reindex_blocks_concurrent_and_allows_when_paused(tmp_path):
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        # BR-02: Pause worker first, then bulk reindex succeeds with PENDING jobs
        p1 = client.post("/internal/admin/queue/pause")
        assert p1.status_code == 200
        assert p1.json() == {"worker_paused": True, "changed": True}

        # BR-10: Repeated pause is idempotent (changed=False)
        p2 = client.post("/internal/admin/queue/pause")
        assert p2.status_code == 200
        assert p2.json() == {"worker_paused": True, "changed": False}

        payload = {
            "version": 1,
            "documents": [
                {"id": "jd_1", "type": "jd", "title": "React Dev", "skills": ["React"]},
                {"id": "cv_1", "type": "cv", "title": "Frontend Dev", "skills": ["React"]},
            ],
        }
        r1 = client.post("/internal/admin/reindex", json=payload)
        assert r1.status_code == 202
        assert r1.json()["enqueued"] == 2

        # BR-01: Second bulk reindex while previous is still active -> 409 Conflict
        r2 = client.post("/internal/admin/reindex", json={**payload, "version": 2})
        assert r2.status_code == 409
        assert r2.json()["detail"] == "BULK_REINDEX_ALREADY_RUNNING"

        # BR-03 & BR-06: Cancel pending while worker is paused; PROCESSING stays untouched
        store = app.state.processing_store
        processing_job = store.claim_next()
        assert processing_job is not None
        assert processing_job.status == store_mod.PROCESSING

        c1 = client.post("/internal/admin/queue/cancel-pending")
        assert c1.status_code == 200
        assert c1.json()["cancelled"] == 1
        assert store.get(processing_job.id).status == store_mod.PROCESSING

        # BR-09: Repeated cancel pending does not re-cancel already cancelled jobs
        c2 = client.post("/internal/admin/queue/cancel-pending")
        assert c2.status_code == 200
        assert c2.json()["cancelled"] == 0

        # Once processing job finishes, a new bulk reindex is allowed again
        store.mark_ready(processing_job.id)
        r3 = client.post("/internal/admin/reindex", json={**payload, "version": 3})
        assert r3.status_code == 202


def test_br04_br05_br07_br08_retry_failed_dedup_and_paused_worker(tmp_path):
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        store = app.state.processing_store
        worker = app.state.processing_worker

        # Create 2 failed jobs: cv_10 (will ALSO have an active bulk_reindex) and cv_20 (only failed)
        j10_fail, _ = store.create(document_type="cv", document_id="cv_10", version=1, text="old")
        store.claim_next()
        store.mark_failed(j10_fail.id, "boom")

        j20_fail, _ = store.create(document_type="cv", document_id="cv_20", version=1, text="old")
        store.claim_next()
        store.mark_failed(j20_fail.id, "boom")

        # Pause worker before bulk reindex + retry (BR-05)
        client.post("/internal/admin/queue/pause")
        assert worker.is_paused() is True

        # Start bulk reindex containing cv_10 (creates PENDING task for cv_10)
        r_bulk = client.post(
            "/internal/admin/reindex",
            json={"version": 2, "documents": [{"id": "cv_10", "type": "cv", "title": "Dev"}]},
        )
        assert r_bulk.status_code == 202

        # BR-04 & BR-05: Retry failed must ONLY retry cv_20 (skip cv_10 because active task exists)
        # AND must keep worker paused!
        ret1 = client.post("/internal/admin/queue/retry-failed")
        assert ret1.status_code == 200
        assert ret1.json() == {"retried": 1, "worker_paused": True}
        assert worker.is_paused() is True
        assert store.get(j10_fail.id).status == store_mod.FAILED
        assert store.get(j20_fail.id).status == store_mod.PENDING

        # BR-08: Second retry-failed does not retry cv_20 again
        ret2 = client.post("/internal/admin/queue/retry-failed")
        assert ret2.status_code == 200
        assert ret2.json()["retried"] == 0

        # BR-07: Task just retried to PENDING can now be cancelled cleanly
        c = client.post("/internal/admin/queue/cancel-pending")
        assert c.status_code == 200
        assert c.json()["cancelled"] == 2  # cv_10 bulk pending + cv_20 retried pending
        assert store.get(j20_fail.id).status == store_mod.CANCELLED
