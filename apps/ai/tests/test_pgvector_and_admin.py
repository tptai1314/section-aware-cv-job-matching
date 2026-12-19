"""Tests for pgvector helpers, Kill Switch, PII masking, payload queue, and admin APIs."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
from app.db import canonical_hash, format_vector, parse_entity_id
from app.explain import _grounded, compute_skill_overlap, mask_pii, mask_pii_in_obj
from app.main import create_app


def _make_settings(tmp_path) -> Settings:
    return Settings(
        ollama_url="http://127.0.0.1:11434",
        ollama_model="qwen3:4b",
        ollama_timeout_s=10,
        max_upload_mb=5,
        max_pages=10,
        max_llm_chars=4000,
        ocr_enabled=False,
        ocr_langs="eng",
        strict_evidence=True,
        allow_legacy_doc=False,
        embed_model="BAAI/bge-m3",
        embed_device="cpu",
        log_level="WARNING",
        port=8003,
        embed_dim=1024,
        database_url=None,
        processing_db_path=str(tmp_path / "proc.db"),
        processing_worker_enabled=False,
    )


def test_db_helpers():
    assert format_vector([0.5, -1, 0.1234567]) == "[0.500000,-1.000000,0.123457]"
    assert parse_entity_id("jd_42") == 42
    assert parse_entity_id("cv_7") == 7
    assert parse_entity_id("99") == 99
    assert parse_entity_id("invalid") is None
    assert canonical_hash({"b": 2, "a": 1}) == canonical_hash({"a": 1, "b": 2})


def test_vi_grounding_and_skill_overlap():
    haystack = "kinh nghiệm xây dựng api với nestjs, postgresql và docker trong 3 năm."
    # Minor punctuation differences should still ground
    assert _grounded(haystack, "xây dựng API với NestJS; PostgreSQL và Docker") is True
    # Unrelated hallucinated claim must fail grounding
    assert _grounded(haystack, "kinh nghiệm 5 năm phát triển game Unity C#") is False

    matched, missing = compute_skill_overlap(
        {"required_skills": [{"name": "TypeScript"}, {"name": "Docker"}, {"name": "PostgreSQL"}]},
        {
            "skills": [{"name": "typescript"}],
            "projects": [{"name": "E-commerce", "technologies": ["PostgreSQL", "Redis"]}],
        },
    )
    assert matched == ["TypeScript", "PostgreSQL"]
    assert missing == ["Docker"]


def test_pii_masking():
    text = "Contact me at alice@example.com or 0912345678, CCCD 079123456789."
    masked = mask_pii(text)
    assert "alice@example.com" not in masked
    assert "0912345678" not in masked
    assert "079123456789" not in masked
    assert "[EMAIL]" in masked

    obj = mask_pii_in_obj({"email": "a@b.com", "summary": "Call 0987654321"})
    assert obj["email"] == "[REDACTED]"
    assert "0987654321" not in obj["summary"]


def test_feature_flags_kill_switch_and_admin_endpoints(tmp_path):
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # 1. Default flags are enabled
        r = client.get("/internal/admin/feature-flags")
        assert r.status_code == 200
        flags = {f["feature_key"]: f for f in r.json()["flags"]}
        assert flags["match_explanation"]["is_enabled"] is True
        assert flags["best_matches"]["is_enabled"] is True

        # 2. Disable match_explanation -> /internal/explain returns 503 AI_FEATURE_DISABLED
        r = client.patch(
            "/internal/admin/feature-flags/match_explanation",
            json={"is_enabled": False, "reason": "Ollama overloaded", "updated_by": 1},
        )
        assert r.status_code == 200
        assert r.json()["flag"]["is_enabled"] is False

        r = client.post(
            "/internal/explain",
            json={"job": {"title": "Dev"}, "cv": {"title": "Dev"}},
        )
        assert r.status_code == 503
        assert r.json()["detail"] == "AI_FEATURE_DISABLED"

        # 3. Best matches still works independently (Graceful Degradation)
        r = client.post(
            "/internal/recommend",
            json={
                "direction": "cv2jd",
                "query": {"skills": [{"name": "Python"}]},
                "candidates": [{"id": "jd_1", "required_skills": [{"name": "Python"}]}],
                "top_k": 5,
            },
        )
        assert r.status_code == 200
        assert len(r.json()["results"]) == 1

        # 4. Admin queue pause / resume & payload job enqueue
        r = client.post("/internal/admin/queue/pause")
        assert r.status_code == 200
        assert r.json()["worker_paused"] is True

        r = client.post(
            "/internal/jobs/payload",
            json={
                "document_type": "jd",
                "document_id": "jd_10",
                "version": 45123,
                "payload": {"title": "Backend Engineer"},
            },
        )
        assert r.status_code == 202
        job_id = r.json()["job_id"]

        # Active-job deduplication: another refresh with a higher version for the same entity
        # while the first job is still PENDING returns the same job_id (deduplicated=True)
        r_dup = client.post(
            "/internal/jobs/payload",
            json={
                "document_type": "jd",
                "document_id": "jd_10",
                "version": 45124,
                "payload": {"title": "Backend Engineer"},
            },
        )
        assert r_dup.status_code == 202
        assert r_dup.json()["job_id"] == job_id
        assert r_dup.json()["deduplicated"] is True

        r = client.get("/internal/admin/queue")
        assert r.status_code == 200
        assert r.json()["worker_paused"] is True
        assert r.json()["stats"]["queue_depth"]["PENDING"] >= 1

        r = client.delete(f"/internal/jobs/{job_id}")
        assert r.status_code == 200
        assert r.json()["status"] == "CANCELLED"

        r = client.post("/internal/admin/queue/resume")
        assert r.status_code == 200
        assert r.json()["worker_paused"] is False

        # 5. Debug score & dismiss & usage summary
        r = client.post(
            "/internal/admin/debug-score",
            json={
                "direction": "cv2jd",
                "query": {"skills": [{"name": "TypeScript"}]},
                "candidate": {"id": "jd_5", "required_skills": [{"name": "TypeScript"}]},
            },
        )
        assert r.status_code == 200
        assert r.json()["result"]["id"] == "jd_5"

        r = client.post(
            "/internal/dismiss",
            json={"user_id": 7, "target_type": "jd", "target_id": 5, "reason": "low_budget"},
        )
        assert r.status_code == 200
        assert r.json()["dismissed"] is True


def test_skill_overlap_matches_aliases_and_guards_conflicts():
    matched, missing = compute_skill_overlap(
        {
            "required_skills": [
                {"name": "React"},
                {"name": "Node.js"},
                {"name": "JavaScript"},
                {"name": "React Native"},
            ]
        },
        {
            "skills": [{"name": "Java"}],
            "projects": [{"name": "Portal", "technologies": ["ReactJS", "NodeJS"]}],
        },
    )
    assert matched == ["React", "Node.js"]
    assert missing == ["JavaScript", "React Native"]


def test_pgvector_search_jobs_enforces_expiry_slots_and_active_client(monkeypatch):
    from app.pg_vector_store import PgVectorStore

    captured = {}

    def fake_run_search(self, sql, params):
        captured["sql"] = sql
        captured["params"] = params
        return []

    monkeypatch.setattr(PgVectorStore, "_run_search", fake_run_search)
    store = PgVectorStore("postgresql://mock/db")
    store._search_jobs(
        vec_literal="[0.1,0.2]",
        limit=20,
        requester_user_id=7,
        exclude_owner_id="7",
        exclude_entity_ids=None,
        apply_dismissals=True,
    )
    sql = captured["sql"]
    assert 'JOIN public."User" c ON c.id = j."clientId"' in sql
    assert 'c."isBanned" = FALSE' in sql
    assert 'c."deletedAt" IS NULL' in sql
    assert 'j."expiryDate" IS NULL OR j."expiryDate" > NOW()' in sql
    assert 'j."positionsFilled" < j."positionsRequired"' in sql
