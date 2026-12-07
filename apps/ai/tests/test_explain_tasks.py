"""Unit tests for ExplainTaskManager (UC-44.05):
1. In-flight deduplication (same match key shares one Ollama call).
2. Concurrency limit via asyncio.Semaphore(N).
3. Decoupled background task survives SSE subscriber disconnect & persists cache.
"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

from app import explain as explain_mod
from app.explain_tasks import ExplainTaskManager, make_explain_key


def _dummy_settings():
    return SimpleNamespace(
        ollama_model="qwen3:4b",
        max_llm_chars=12000,
        strict_evidence=False,
        database_url="postgresql://dummy",
    )


class _FakeOllamaClient:
    def __init__(self, delay_s: float = 0.08):
        self.delay_s = delay_s
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()
        self.last_usage = {"prompt_tokens": 100, "completion_tokens": 50}

    def chat(self, system: str, user: str) -> dict:
        with self._lock:
            self.calls += 1
            self.active += 1
            if self.active > self.max_active:
                self.max_active = self.active
        try:
            time.sleep(self.delay_s)
            return {
                "summary": "Strong React and NestJS alignment.",
                "actionable_tip": "Highlight your recent NestJS API projects.",
                "claims": [
                    {
                        "statement": "Candidate matches React requirement",
                        "verdict": "hit",
                        "evidence": "React",
                        "source": "cv",
                        "confidence": 0.9,
                    }
                ],
            }
        finally:
            with self._lock:
                self.active -= 1


def _sample_docs():
    job = {"id": 1, "title": "React Engineer", "description": "Need React and NestJS", "skills": ["React", "NestJS"]}
    cv = {"id": 10, "title": "Full-Stack Dev", "summary": "Experienced in React and NestJS", "skills": ["React", "NestJS"]}
    return job, cv


def test_inflight_deduplication_shares_single_llm_call(monkeypatch):
    saved_calls = []
    monkeypatch.setattr(
        explain_mod,
        "save_cached_explanation",
        lambda *args, **kwargs: saved_calls.append(kwargs),
    )

    async def scenario():
        manager = ExplainTaskManager(max_concurrency=2)
        client = _FakeOllamaClient(delay_s=0.12)
        settings = _dummy_settings()
        job_doc, cv_doc = _sample_docs()
        key = make_explain_key(
            source_type="jd", source_id="jd_1", source_version="v1:freelancer",
            target_type="cv", target_id="cv_10", target_version="v1",
        )

        # 3 concurrent callers for the exact same (job, cv, version, role)
        j1, reused1 = manager.get_or_start(
            key=key, client=client, settings=settings,
            safe_job=job_doc, safe_cv=cv_doc, match=None,
            matched_skills=["React"], missing_skills=[],
            source_type="jd", source_id="jd_1", source_version="v1:freelancer",
            target_type="cv", target_id="cv_10", target_version="v1",
            viewer_role="freelancer",
        )
        j2, reused2 = manager.get_or_start(
            key=key, client=client, settings=settings,
            safe_job=job_doc, safe_cv=cv_doc, match=None,
            matched_skills=["React"], missing_skills=[],
            source_type="jd", source_id="jd_1", source_version="v1:freelancer",
            target_type="cv", target_id="cv_10", target_version="v1",
            viewer_role="freelancer",
        )
        j3, reused3 = manager.get_or_start(
            key=key, client=client, settings=settings,
            safe_job=job_doc, safe_cv=cv_doc, match=None,
            matched_skills=["React"], missing_skills=[],
            source_type="jd", source_id="jd_1", source_version="v1:freelancer",
            target_type="cv", target_id="cv_10", target_version="v1",
            viewer_role="freelancer",
        )

        assert reused1 is False
        assert reused2 is True
        assert reused3 is True
        assert j1 is j2 is j3

        r1, r2, r3 = await asyncio.gather(
            manager.await_job(j1),
            manager.await_job(j2),
            manager.await_job(j3),
        )
        assert r1["ready"] is True
        assert r2["ready"] is True
        assert r3["ready"] is True
        assert client.calls == 1
        assert len(saved_calls) == 1
        assert manager.inflight_count == 0

    asyncio.run(scenario())


def test_semaphore_caps_concurrent_llm_calls(monkeypatch):
    monkeypatch.setattr(explain_mod, "save_cached_explanation", lambda *a, **kw: None)

    async def scenario():
        manager = ExplainTaskManager(max_concurrency=2)
        client = _FakeOllamaClient(delay_s=0.10)
        settings = _dummy_settings()
        job_doc, cv_doc = _sample_docs()

        jobs = []
        for idx in range(6):
            key = make_explain_key(
                source_type="jd", source_id=f"jd_{idx}", source_version="v1",
                target_type="cv", target_id="cv_10", target_version="v1",
            )
            j, _ = manager.get_or_start(
                key=key, client=client, settings=settings,
                safe_job=job_doc, safe_cv=cv_doc, match=None,
                matched_skills=["React"], missing_skills=[],
                source_type="jd", source_id=f"jd_{idx}", source_version="v1",
                target_type="cv", target_id="cv_10", target_version="v1",
                viewer_role="freelancer",
            )
            jobs.append(j)

        results = await asyncio.gather(*(manager.await_job(j) for j in jobs))
        assert all(r["ready"] is True for r in results)
        assert client.calls == 6
        assert client.max_active <= 2
        assert manager.inflight_count == 0

    asyncio.run(scenario())


def test_background_task_survives_subscriber_disconnect_and_caches(monkeypatch):
    saved_calls = []
    monkeypatch.setattr(
        explain_mod,
        "save_cached_explanation",
        lambda *args, **kwargs: saved_calls.append(kwargs),
    )

    async def scenario():
        manager = ExplainTaskManager(max_concurrency=2)
        client = _FakeOllamaClient(delay_s=0.12)
        settings = _dummy_settings()
        job_doc, cv_doc = _sample_docs()
        key = make_explain_key(
            source_type="jd", source_id="jd_99", source_version="v1",
            target_type="cv", target_id="cv_10", target_version="v1",
        )

        # User 1 opens dialog -> subscribes -> closes dialog immediately (unsubscribe)
        inflight, reused = manager.get_or_start(
            key=key, client=client, settings=settings,
            safe_job=job_doc, safe_cv=cv_doc, match=None,
            matched_skills=["React"], missing_skills=[],
            source_type="jd", source_id="jd_99", source_version="v1",
            target_type="cv", target_id="cv_10", target_version="v1",
            viewer_role="freelancer",
        )
        assert reused is False
        q1 = inflight.subscribe()
        first_ev = await q1.get()
        assert first_ev[0] == "progress"
        # Simulate closing dialog / browser tab mid-generation
        inflight.unsubscribe(q1)

        # User re-opens dialog shortly after -> joins same in-flight task
        inflight2, reused2 = manager.get_or_start(
            key=key, client=client, settings=settings,
            safe_job=job_doc, safe_cv=cv_doc, match=None,
            matched_skills=["React"], missing_skills=[],
            source_type="jd", source_id="jd_99", source_version="v1",
            target_type="cv", target_id="cv_10", target_version="v1",
            viewer_role="freelancer",
        )
        assert reused2 is True
        q2 = inflight2.subscribe()

        final_result = None
        while True:
            ev_name, ev_data = await q2.get()
            if ev_name == "done":
                final_result = ev_data
                break

        assert final_result is not None
        assert final_result["ready"] is True
        assert client.calls == 1
        assert len(saved_calls) == 1
        assert manager.inflight_count == 0

    asyncio.run(scenario())
