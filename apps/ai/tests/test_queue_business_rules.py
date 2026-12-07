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


def test_refresh_match_prioritized_over_bulk_reindex(tmp_path):
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        store = app.state.processing_store

        # Admin triggers bulk reindex with 3 docs
        r_bulk = client.post(
            "/internal/admin/reindex",
            json={
                "version": 1,
                "documents": [
                    {"id": "jd_1", "type": "jd", "title": "Job 1"},
                    {"id": "jd_2", "type": "jd", "title": "Job 2"},
                    {"id": "cv_2", "type": "cv", "title": "CV 2"},
                ],
            },
        )
        assert r_bulk.status_code == 202

        # Freelancer triggers interactive refresh for a new CV (cv_1)
        r_refresh = client.post(
            "/internal/jobs/payload",
            json={
                "document_type": "cv",
                "document_id": "cv_1",
                "version": 2,
                "payload": {"title": "CV 1"},
                "job_type": "refresh_match",
            },
        )
        assert r_refresh.status_code == 202

        # Freelancer cv_2 (already queued in bulk_reindex) clicks refresh -> promoted!
        r_promote = client.post(
            "/internal/jobs/payload",
            json={
                "document_type": "cv",
                "document_id": "cv_2",
                "version": 2,
                "payload": {"title": "CV 2"},
                "job_type": "refresh_match",
            },
        )
        assert r_promote.status_code == 202
        assert r_promote.json()["deduplicated"] is True

        # Interactive refresh jobs must be claimed before remaining bulk_reindex jobs
        claimed_1 = store.claim_next()
        claimed_2 = store.claim_next()
        claimed_3 = store.claim_next()
        assert {claimed_1.document_id, claimed_2.document_id} == {"cv_1", "cv_2"}
        assert claimed_3.document_id == "jd_1"


def test_refresh_match_preflight_blocks_when_disabled_or_paused(tmp_path):
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        store = app.state.processing_store

        # 1. Admin disables best_matches kill switch -> refresh_match for CV blocked with 503 AI_FEATURE_DISABLED
        r_off = client.patch(
            "/internal/admin/feature-flags/best_matches",
            json={"is_enabled": False, "reason": "Scheduled maintenance"},
        )
        assert r_off.status_code == 200

        r_cv = client.post(
            "/internal/jobs/payload",
            json={
                "document_type": "cv",
                "document_id": "cv_99",
                "version": 1,
                "payload": {"title": "Dev"},
                "job_type": "refresh_match",
            },
        )
        assert r_cv.status_code == 503
        assert r_cv.json()["detail"] == "AI_FEATURE_DISABLED"
        assert store.queue_depth()["PENDING"] == 0

        # Re-enable best_matches, disable recommended_freelancers -> JD refresh_match blocked
        client.patch(
            "/internal/admin/feature-flags/best_matches",
            json={"is_enabled": True},
        )
        client.patch(
            "/internal/admin/feature-flags/recommended_freelancers",
            json={"is_enabled": False, "reason": "Admin off"},
        )
        r_jd = client.post(
            "/internal/jobs/payload",
            json={
                "document_type": "jd",
                "document_id": "jd_99",
                "version": 1,
                "payload": {"title": "Job"},
                "job_type": "refresh_match",
            },
        )
        assert r_jd.status_code == 503
        assert r_jd.json()["detail"] == "AI_FEATURE_DISABLED"
        assert store.queue_depth()["PENDING"] == 0

        # 2. Admin pauses worker -> interactive refresh_match blocked with 503 AI_WORKER_PAUSED
        client.patch(
            "/internal/admin/feature-flags/recommended_freelancers",
            json={"is_enabled": True},
        )
        client.post("/internal/admin/queue/pause")

        r_paused = client.post(
            "/internal/jobs/payload",
            json={
                "document_type": "cv",
                "document_id": "cv_99",
                "version": 2,
                "payload": {"title": "Dev"},
                "job_type": "refresh_match",
            },
        )
        assert r_paused.status_code == 503
        assert r_paused.json()["detail"] == "AI_WORKER_PAUSED"
        assert store.queue_depth()["PENDING"] == 0

        # Resume worker -> refresh_match now succeeds
        client.post("/internal/admin/queue/resume")
        r_ok = client.post(
            "/internal/jobs/payload",
            json={
                "document_type": "cv",
                "document_id": "cv_99",
                "version": 3,
                "payload": {"title": "Dev"},
                "job_type": "refresh_match",
            },
        )
        assert r_ok.status_code == 202
        assert store.queue_depth()["PENDING"] == 1


def test_bulk_reindex_multi_chunk_continuation_and_br01_isolation(tmp_path):
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        # Chunk 0 of batch-A succeeds
        r0 = client.post(
            "/internal/admin/reindex",
            json={
                "version": 1,
                "batch_id": "batch-A",
                "batch_index": 0,
                "documents": [{"id": "jd_1", "type": "jd", "title": "Job 1"}],
            },
        )
        assert r0.status_code == 202
        assert r0.json()["enqueued"] == 1

        # Chunk 1 of SAME batch-A succeeds instead of hitting 409
        r1 = client.post(
            "/internal/admin/reindex",
            json={
                "version": 1,
                "batch_id": "batch-A",
                "batch_index": 1,
                "documents": [{"id": "cv_1", "type": "cv", "title": "CV 1"}],
            },
        )
        assert r1.status_code == 202
        assert r1.json()["enqueued"] == 1

        # Different concurrent batch-B (even with batch_index=1) MUST still be blocked with 409 (BR-01)
        r_other = client.post(
            "/internal/admin/reindex",
            json={
                "version": 2,
                "batch_id": "batch-B",
                "batch_index": 1,
                "documents": [{"id": "jd_2", "type": "jd", "title": "Job 2"}],
            },
        )
        assert r_other.status_code == 409
        assert r_other.json()["detail"] == "BULK_REINDEX_ALREADY_RUNNING"

        # Prune orphans endpoint responds cleanly
        r_prune = client.post(
            "/internal/admin/prune-orphans",
            json={"active_cv_ids": ["cv_1"], "active_jd_ids": ["jd_1"]},
        )
        assert r_prune.status_code == 200
        assert r_prune.json() == {"deleted": 0}
