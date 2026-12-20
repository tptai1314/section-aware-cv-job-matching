"""In-flight deduplication, concurrency limiting, and SSE-decoupled background execution
for AI Match Explanation (UC-44.05).

Guarantees:
1. In-flight Deduplication: concurrent requests for the same
   (source_type, source_id, source_version, target_type, target_id, target_version)
   share a single Ollama execution instead of triggering duplicate LLM calls.
2. Concurrency Limit: an asyncio.Semaphore(max_concurrency) caps simultaneous LLM calls
   so rapid open/close across many jobs cannot saturate Ollama.
3. Decoupled Background Task: LLM generation, evidence grounding, and PostgreSQL cache
   persistence run inside an independent asyncio.Task, so closing the dialog or browser
   only tears down the SSE subscriber while the task finishes and populates cache.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from starlette.concurrency import run_in_threadpool

from . import errors
from . import explain as explain_mod
from . import llm as llm_mod
from .config import Settings


def make_explain_key(
    *,
    source_type: str,
    source_id: str,
    source_version: str,
    target_type: str,
    target_id: str,
    target_version: str,
) -> str:
    return (
        f"{source_type}:{source_id}:{source_version}"
        f"|{target_type}:{target_id}:{target_version}"
    )


@dataclass
class ExplainInflightJob:
    key: str
    task: asyncio.Task[dict[str, Any]] | None = None
    current_stage: str = "generating_llm"
    current_progress: int = 45
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    done: bool = False
    result: dict[str, Any] | None = None
    subscribers: set[asyncio.Queue[tuple[str, dict[str, Any]]]] = field(
        default_factory=set
    )

    def subscribe(self, *, resumed: bool = False) -> asyncio.Queue[tuple[str, dict[str, Any]]]:
        q: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
        if self.done and self.result is not None:
            q.put_nowait(("done", dict(self.result)))
            return q
        q.put_nowait(
            (
                "progress",
                {
                    "stage": self.current_stage,
                    "progress": self.current_progress,
                    "matched_skills": list(self.matched_skills),
                    "missing_skills": list(self.missing_skills),
                    "resumed": resumed,
                },
            )
        )
        self.subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[tuple[str, dict[str, Any]]]) -> None:
        self.subscribers.discard(q)

    def broadcast_progress(self, stage: str, progress: int) -> None:
        self.current_stage = stage
        self.current_progress = progress
        event = ("progress", {"stage": stage, "progress": progress})
        for q in list(self.subscribers):
            q.put_nowait(event)

    def finish(self, result: dict[str, Any]) -> None:
        self.done = True
        self.result = result
        event = ("done", dict(result))
        for q in list(self.subscribers):
            q.put_nowait(event)
        self.subscribers.clear()


class ExplainTaskManager:
    def __init__(self, max_concurrency: int = 2) -> None:
        self.max_concurrency = max(1, int(max_concurrency))
        self._inflight: dict[str, ExplainInflightJob] = {}
        self._sem_loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._sem_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
            self._sem_loop = loop
        return self._semaphore

    @property
    def inflight_count(self) -> int:
        return len(self._inflight)

    def get_inflight(self, key: str) -> ExplainInflightJob | None:
        existing = self._inflight.get(key)
        if existing is not None and not existing.done:
            return existing
        return None

    def get_or_start(
        self,
        *,
        key: str,
        client: llm_mod.OllamaClient,
        settings: Settings,
        safe_job: dict[str, Any],
        safe_cv: dict[str, Any],
        match: dict[str, Any] | None,
        matched_skills: list[str],
        missing_skills: list[str],
        source_type: str,
        source_id: str,
        source_version: str,
        target_type: str,
        target_id: str,
        target_version: str,
        viewer_role: str | None,
        locale: str | None = None,
    ) -> tuple[ExplainInflightJob, bool]:
        existing = self._inflight.get(key)
        if existing is not None and not existing.done:
            return existing, True

        job = ExplainInflightJob(
            key=key,
            matched_skills=list(matched_skills),
            missing_skills=list(missing_skills),
        )
        self._inflight[key] = job
        job.task = asyncio.create_task(
            self._run_job(
                job=job,
                client=client,
                settings=settings,
                safe_job=safe_job,
                safe_cv=safe_cv,
                match=match,
                matched_skills=matched_skills,
                missing_skills=missing_skills,
                source_type=source_type,
                source_id=source_id,
                source_version=source_version,
                target_type=target_type,
                target_id=target_id,
                target_version=target_version,
                viewer_role=viewer_role,
                locale=locale,
            ),
            name=f"explain:{key[:48]}",
        )
        return job, False

    async def await_job(self, job: ExplainInflightJob) -> dict[str, Any]:
        if job.done and job.result is not None:
            return dict(job.result)
        assert job.task is not None
        # Shield so cancelling an HTTP request never cancels the background LLM task.
        result = await asyncio.shield(job.task)
        return dict(result)

    async def _run_job(
        self,
        *,
        job: ExplainInflightJob,
        client: llm_mod.OllamaClient,
        settings: Settings,
        safe_job: dict[str, Any],
        safe_cv: dict[str, Any],
        match: dict[str, Any] | None,
        matched_skills: list[str],
        missing_skills: list[str],
        source_type: str,
        source_id: str,
        source_version: str,
        target_type: str,
        target_id: str,
        target_version: str,
        viewer_role: str | None,
        locale: str | None = None,
    ) -> dict[str, Any]:
        started = time.monotonic()
        result: dict[str, Any] = {
            "ready": False,
            "summary": None,
            "actionable_tip": None,
            "matched_skills": list(matched_skills),
            "missing_skills": list(missing_skills),
            "claims": [],
            "fallback_reason": None,
            "model": settings.ollama_model,
            "cache_hit": False,
            "duration_ms": 0,
        }
        try:
            semaphore = self._get_semaphore()
            async with semaphore:
                job.broadcast_progress("generating_llm", 45)
                prompt = explain_mod.explain_prompt(
                    settings,
                    safe_job,
                    safe_cv,
                    match,
                    viewer_role=viewer_role,
                    matched_skills=matched_skills,
                    missing_skills=missing_skills,
                    locale=locale,
                )
                sys_prompt = explain_mod.explain_system_prompt(locale)
                raw = None
                try:
                    raw = await run_in_threadpool(
                        client.chat, sys_prompt, prompt
                    )
                except errors.ApiError as exc:
                    result["fallback_reason"] = exc.detail
                except Exception as exc:  # noqa: BLE001
                    result["fallback_reason"] = f"INTERNAL:{type(exc).__name__}"

                if raw is not None:
                    usage = getattr(client, "last_usage", None) or {}
                    prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    completion_tokens = int(usage.get("completion_tokens") or 0)

                    job.broadcast_progress("verifying_evidence", 80)
                    claims, summary, err = await run_in_threadpool(
                        explain_mod.parse_explain, raw, safe_job, safe_cv
                    )
                    if not claims:
                        result["fallback_reason"] = err or "NO_CLAIMS"
                    else:
                        tip = (
                            (str(raw.get("actionable_tip") or "").strip()[:500]) or None
                            if isinstance(raw, dict)
                            else None
                        )
                        result.update(
                            {
                                "ready": True,
                                "summary": summary,
                                "actionable_tip": tip,
                                "claims": claims[:12],
                            }
                        )
                        cache_payload = {
                            **result,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                        }
                        await run_in_threadpool(
                            explain_mod.save_cached_explanation,
                            settings.database_url,
                            source_type=source_type,
                            source_id=source_id,
                            source_version=source_version,
                            target_type=target_type,
                            target_id=target_id,
                            target_version=target_version,
                            result=cache_payload,
                            duration_ms=int((time.monotonic() - started) * 1000),
                        )

            result["duration_ms"] = int((time.monotonic() - started) * 1000)
            return result
        finally:
            result["duration_ms"] = int((time.monotonic() - started) * 1000)
            job.finish(result)
            if self._inflight.get(job.key) is job:
                del self._inflight[job.key]
