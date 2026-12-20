"""PostgreSQL processing queue (`ai.processing_jobs`) using FOR UPDATE SKIP LOCKED.

Implements the exact interface of `SqliteProcessingStore` plus Admin queue
controls (list, bulk retry/cancel, throughput & ETA) for UC-51.01 and UC-44.06.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import psycopg

from ..db import connect
from .store import (
    CANCELLED,
    ERROR_MAX_CHARS,
    FAILED,
    PENDING,
    PROCESSING,
    READY,
    STATUSES,
    STEP_RECEIVED,
    TRANSITIONS,
    VISIBILITIES,
    JobRecord,
    TransitionError,
    _percentiles,
    format_error,
    progress_for,
)

PG_DOC_TYPES = ("cv", "jd", "system")

_SELECT_COLS = (
    "id, document_type, document_id, version, status, step, attempt_count, "
    "next_attempt_at, last_error, content_hash, source_kind, source_ref, text, title, "
    "owner_id, visibility, warnings, created_at, updated_at, started_at, finished_at, "
    "duration_ms, job_type, meta"
)


def _row_to_record(row: dict[str, Any]) -> JobRecord:
    warnings = row.get("warnings")
    if isinstance(warnings, str):
        warnings = json.loads(warnings)
    meta = row.get("meta")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except ValueError:
            meta = {}
    return JobRecord(
        id=str(row["id"]),
        document_type=str(row["document_type"]),
        document_id=str(row["document_id"]),
        version=int(row["version"]),
        status=str(row["status"]),
        step=str(row["step"]),
        attempt_count=int(row["attempt_count"]),
        next_attempt_at=float(row["next_attempt_at"]),
        last_error=row.get("last_error"),
        content_hash=row.get("content_hash"),
        source_kind=str(row["source_kind"]),
        source_ref=row.get("source_ref"),
        text=row.get("text"),
        title=row.get("title"),
        owner_id=row.get("owner_id"),
        visibility=row.get("visibility"),
        warnings=list(warnings) if isinstance(warnings, list) else [],
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
        started_at=float(row["started_at"]) if row.get("started_at") is not None else None,
        finished_at=float(row["finished_at"]) if row.get("finished_at") is not None else None,
        duration_ms=int(row["duration_ms"]) if row.get("duration_ms") is not None else None,
        job_type=str(row.get("job_type") or "index_doc"),
        meta=dict(meta) if isinstance(meta, dict) else {},
    )


class PostgresProcessingStore:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def close(self) -> None:
        return None

    def create(
        self,
        *,
        document_type: str,
        document_id: str,
        version: int = 1,
        owner_id: str | None = None,
        visibility: str | None = None,
        source_kind: str = "text",
        source_ref: str | None = None,
        text: str | None = None,
        title: str | None = None,
        job_type: str = "index_doc",
        meta: dict[str, Any] | None = None,
    ) -> tuple[JobRecord, bool]:
        if document_type not in PG_DOC_TYPES:
            raise ValueError(f"invalid document_type: {document_type!r}")
        if visibility is not None and visibility not in VISIBILITIES:
            raise ValueError(f"invalid visibility: {visibility!r}")
        if not (0 < version <= 1000000):
            raise ValueError(f"invalid version: {version!r}")

        now = time.time()
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                # Active-job deduplication: never enqueue duplicate PENDING/PROCESSING jobs for the same entity
                cur.execute(
                    f"SELECT {_SELECT_COLS}, job_type FROM ai.processing_jobs "
                    "WHERE document_type = %s AND document_id = %s AND status IN (%s, %s) "
                    "ORDER BY created_at DESC LIMIT 1",
                    (document_type, document_id, PENDING, PROCESSING),
                )
                active_row = cur.fetchone()
                if active_row is not None:
                    # Promote a queued bulk_reindex job when an interactive refresh/index arrives
                    if (
                        active_row["status"] == PENDING
                        and active_row.get("job_type") == "bulk_reindex"
                        and job_type != "bulk_reindex"
                    ):
                        cur.execute(
                            f"UPDATE ai.processing_jobs "
                            "SET job_type = %s, updated_at = %s "
                            "WHERE id = %s AND status = %s "
                            f"RETURNING {_SELECT_COLS}",
                            (job_type, now, active_row["id"], PENDING),
                        )
                        promoted = cur.fetchone()
                        conn.commit()
                        return _row_to_record(promoted or active_row), True
                    return _row_to_record(active_row), True

                cur.execute(
                    f"SELECT {_SELECT_COLS} FROM ai.processing_jobs "
                    "WHERE document_type = %s AND document_id = %s AND version = %s",
                    (document_type, document_id, version),
                )
                existing_row = cur.fetchone()
                if existing_row is not None:
                    existing = _row_to_record(existing_row)
                    if existing.status in (FAILED, CANCELLED):
                        cur.execute(
                            """
                            UPDATE ai.processing_jobs
                            SET job_type = %s,
                                status = %s,
                                step = %s,
                                progress = %s,
                                attempt_count = 0,
                                next_attempt_at = %s,
                                last_error = NULL,
                                content_hash = NULL,
                                source_kind = %s,
                                source_ref = %s,
                                text = %s,
                                title = %s,
                                owner_id = %s,
                                visibility = %s,
                                warnings = '[]'::jsonb,
                                meta = %s::jsonb,
                                updated_at = %s,
                                started_at = NULL,
                                finished_at = NULL,
                                duration_ms = NULL
                            WHERE id = %s AND status IN (%s, %s)
                            RETURNING """
                            + _SELECT_COLS,
                            (
                                job_type,
                                PENDING,
                                STEP_RECEIVED,
                                progress_for(PENDING, STEP_RECEIVED),
                                now,
                                source_kind,
                                source_ref,
                                text,
                                title,
                                owner_id,
                                visibility,
                                json.dumps(meta or {}, ensure_ascii=False),
                                now,
                                existing.id,
                                FAILED,
                                CANCELLED,
                            ),
                        )
                        updated = cur.fetchone()
                        conn.commit()
                        return (_row_to_record(updated) if updated else existing), True
                    if job_type in ("refresh_match", "bulk_reindex", "parse_cv"):
                        # Avoid silently skipping a refresh/reindex/re-parse if a cyclic timestamp version collides with an old READY job
                        cur.execute(
                            "SELECT COALESCE(MAX(version), 0) AS max_ver "
                            "FROM ai.processing_jobs "
                            "WHERE document_type = %s AND document_id = %s",
                            (document_type, document_id),
                        )
                        max_ver = int((cur.fetchone() or {}).get("max_ver") or 0)
                        if max_ver < 1000000:
                            version = max_ver + 1
                        else:
                            return existing, True
                    else:
                        return existing, True

                job_id = uuid.uuid4().hex
                try:
                    cur.execute(
                        f"""
                        INSERT INTO ai.processing_jobs (
                            id, job_type, document_type, document_id, version,
                            status, step, progress, attempt_count, next_attempt_at,
                            source_kind, source_ref, text, title, owner_id,
                            visibility, warnings, meta, created_at, updated_at
                        )
                        VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, 0, %s,
                            %s, %s, %s, %s, %s,
                            %s, '[]'::jsonb, %s::jsonb, %s, %s
                        )
                        RETURNING {_SELECT_COLS}
                        """,
                        (
                            job_id,
                            job_type,
                            document_type,
                            document_id,
                            version,
                            PENDING,
                            STEP_RECEIVED,
                            progress_for(PENDING, STEP_RECEIVED),
                            now,
                            source_kind,
                            source_ref,
                            text,
                            title,
                            owner_id,
                            visibility,
                            json.dumps(meta or {}, ensure_ascii=False),
                            now,
                            now,
                        ),
                    )
                    inserted = cur.fetchone()
                    conn.commit()
                    return _row_to_record(inserted), False
                except psycopg.errors.UniqueViolation:
                    conn.rollback()
                    raced = self.get_by_doc(document_type, document_id, version)
                    if raced is None:
                        raise
                    return raced, True

    def create_bulk(
        self,
        items: list[dict[str, Any]],
        *,
        job_type: str = "bulk_reindex",
    ) -> list[tuple[JobRecord, bool]]:
        """Insert a batch of jobs in ONE DB connection & transaction (avoids N+1 Supabase round-trips)
        and auto-bumps colliding versions so previous READY jobs never silently suppress a bulk re-index."""
        if not items:
            return []

        now = time.time()
        doc_ids = list({str(it["document_id"]) for it in items})
        results: list[tuple[JobRecord, bool]] = []

        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                # 1. Fetch all currently active (PENDING/PROCESSING) jobs for these document_ids
                cur.execute(
                    f"SELECT {_SELECT_COLS} FROM ai.processing_jobs "
                    "WHERE status IN (%s, %s) AND document_id = ANY(%s) "
                    "ORDER BY created_at DESC",
                    (PENDING, PROCESSING, doc_ids),
                )
                active_by_key: dict[tuple[str, str], JobRecord] = {}
                for row in cur.fetchall():
                    rec = _row_to_record(row)
                    key = (rec.document_type, rec.document_id)
                    if key not in active_by_key:
                        active_by_key[key] = rec

                # 2. Fetch max version per (document_type, document_id) to guarantee zero UNIQUE collisions
                cur.execute(
                    "SELECT document_type, document_id, COALESCE(MAX(version), 0) AS max_ver "
                    "FROM ai.processing_jobs "
                    "WHERE document_id = ANY(%s) "
                    "GROUP BY document_type, document_id",
                    (doc_ids,),
                )
                max_ver_by_key: dict[tuple[str, str], int] = {
                    (str(r["document_type"]), str(r["document_id"])): int(r["max_ver"] or 0)
                    for r in cur.fetchall()
                }

                insert_params: list[tuple[Any, ...]] = []
                pending_records: list[tuple[int, JobRecord]] = []

                for it in items:
                    document_type = str(it["document_type"])
                    document_id = str(it["document_id"])
                    if document_type not in PG_DOC_TYPES:
                        raise ValueError(f"invalid document_type: {document_type!r}")
                    visibility = it.get("visibility")
                    if visibility is not None and visibility not in VISIBILITIES:
                        raise ValueError(f"invalid visibility: {visibility!r}")
                    req_version = int(it.get("version") or 1)
                    if not (0 < req_version <= 1000000):
                        raise ValueError(f"invalid version: {req_version!r}")

                    key = (document_type, document_id)
                    if key in active_by_key:
                        results.append((active_by_key[key], True))
                        continue

                    existing_max = max_ver_by_key.get(key, 0)
                    effective_version = (
                        existing_max + 1
                        if req_version <= existing_max and existing_max < 1000000
                        else req_version
                    )
                    max_ver_by_key[key] = effective_version

                    job_id = uuid.uuid4().hex
                    source_kind = str(it.get("source_kind") or "payload")
                    source_ref = it.get("source_ref")
                    text = it.get("text")
                    title = it.get("title")
                    owner_id = it.get("owner_id")
                    meta_json = json.dumps(it.get("meta") or {}, ensure_ascii=False)

                    rec = JobRecord(
                        id=job_id,
                        document_type=document_type,
                        document_id=document_id,
                        version=effective_version,
                        status=PENDING,
                        step=STEP_RECEIVED,
                        attempt_count=0,
                        next_attempt_at=now,
                        source_kind=source_kind,
                        source_ref=source_ref,
                        text=text,
                        title=title,
                        owner_id=owner_id,
                        visibility=visibility,
                        warnings=[],
                        created_at=now,
                        updated_at=now,
                    )
                    active_by_key[key] = rec
                    idx = len(results)
                    results.append((rec, False))
                    pending_records.append((idx, rec))
                    insert_params.append(
                        (
                            job_id,
                            job_type,
                            document_type,
                            document_id,
                            effective_version,
                            PENDING,
                            STEP_RECEIVED,
                            progress_for(PENDING, STEP_RECEIVED),
                            now,
                            source_kind,
                            source_ref,
                            text,
                            title,
                            owner_id,
                            visibility,
                            meta_json,
                            now,
                            now,
                        )
                    )

                if insert_params:
                    cur.executemany(
                        """
                        INSERT INTO ai.processing_jobs (
                            id, job_type, document_type, document_id, version,
                            status, step, progress, attempt_count, next_attempt_at,
                            source_kind, source_ref, text, title, owner_id,
                            visibility, warnings, meta, created_at, updated_at
                        )
                        VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, 0, %s,
                            %s, %s, %s, %s, %s,
                            %s, '[]'::jsonb, %s::jsonb, %s, %s
                        )
                        ON CONFLICT (document_type, document_id, version) DO NOTHING
                        """,
                        insert_params,
                    )
            conn.commit()
        return results

    def get(self, job_id: str) -> JobRecord | None:
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_SELECT_COLS} FROM ai.processing_jobs WHERE id = %s",
                    (job_id,),
                )
                row = cur.fetchone()
        return _row_to_record(row) if row else None

    def get_by_doc(self, document_type: str, document_id: str, version: int) -> JobRecord | None:
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_SELECT_COLS} FROM ai.processing_jobs "
                    "WHERE document_type = %s AND document_id = %s AND version = %s",
                    (document_type, document_id, version),
                )
                row = cur.fetchone()
        return _row_to_record(row) if row else None

    def get_active_by_doc(self, document_type: str, document_id: str) -> JobRecord | None:
        """Return latest PENDING/PROCESSING job for `(document_type, document_id)`."""
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_SELECT_COLS} FROM ai.processing_jobs "
                    "WHERE document_type = %s AND document_id = %s AND status IN (%s, %s) "
                    "ORDER BY created_at DESC LIMIT 1",
                    (document_type, document_id, PENDING, PROCESSING),
                )
                row = cur.fetchone()
        return _row_to_record(row) if row else None

    def touch(self, job_id: str) -> None:
        """Heartbeat `updated_at` while a PROCESSING job is actively running."""
        now = time.time()
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE ai.processing_jobs SET updated_at = %s "
                    "WHERE id = %s AND status = %s",
                    (now, job_id, PROCESSING),
                )
            conn.commit()

    def list_active(self) -> list[JobRecord]:
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_SELECT_COLS} FROM ai.processing_jobs "
                    "WHERE status IN (%s, %s) ORDER BY created_at ASC",
                    (PENDING, PROCESSING),
                )
                rows = cur.fetchall()
        return [_row_to_record(r) for r in rows]

    def list_jobs(self, *, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        lim = max(1, min(int(limit), 200))
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                if status:
                    cur.execute(
                        f"SELECT {_SELECT_COLS}, job_type, progress FROM ai.processing_jobs "
                        "WHERE status = %s ORDER BY updated_at DESC LIMIT %s",
                        (status, lim),
                    )
                else:
                    cur.execute(
                        f"SELECT {_SELECT_COLS}, job_type, progress FROM ai.processing_jobs "
                        "ORDER BY updated_at DESC LIMIT %s",
                        (lim,),
                    )
                rows = cur.fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            rec = _row_to_record(row).to_dict()
            rec["job_type"] = row.get("job_type", "index_doc")
            rec["progress"] = int(row.get("progress") or progress_for(rec["status"], rec["step"]))
            out.append(rec)
        return out

    def active_bulk_reindex_count(self) -> int:
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) AS n FROM ai.processing_jobs "
                    "WHERE job_type = 'bulk_reindex' AND status IN (%s, %s)",
                    (PENDING, PROCESSING),
                )
                row = cur.fetchone()
        return int((row or {}).get("n") or 0)

    def queue_depth(self) -> dict[str, int]:
        counts = {PENDING: 0, PROCESSING: 0}
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT status, COUNT(*) AS n FROM ai.processing_jobs "
                    "WHERE status IN (%s, %s) GROUP BY status",
                    (PENDING, PROCESSING),
                )
                for row in cur.fetchall():
                    counts[str(row["status"])] = int(row["n"])
        return counts

    def stats(self) -> dict[str, Any]:
        counts = {status: 0 for status in STATUSES}
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT status, COUNT(*) AS n FROM ai.processing_jobs GROUP BY status"
                )
                for row in cur.fetchall():
                    counts[str(row["status"])] = int(row["n"])

                cur.execute(
                    "SELECT duration_ms FROM ai.processing_jobs "
                    "WHERE status = %s AND duration_ms IS NOT NULL "
                    "ORDER BY finished_at DESC LIMIT 500",
                    (READY,),
                )
                durations = [int(r["duration_ms"]) for r in cur.fetchall()]

                cur.execute(
                    "SELECT MIN(created_at) AS t FROM ai.processing_jobs WHERE status = %s",
                    (PENDING,),
                )
                oldest_row = cur.fetchone()
                oldest = oldest_row["t"] if oldest_row else None

                # Speed & ETA over recent 10 minutes (UC-51.01)
                since = time.time() - 600.0
                cur.execute(
                    "SELECT COUNT(*) AS n FROM ai.processing_jobs "
                    "WHERE status = %s AND finished_at >= %s",
                    (READY, since),
                )
                recent_done = int((cur.fetchone() or {}).get("n") or 0)

        remaining = counts[PENDING] + counts[PROCESSING]
        total_non_cancelled = counts[PENDING] + counts[PROCESSING] + counts[READY] + counts[FAILED]
        completion_pct = (
            round(((counts[READY] + counts[FAILED]) / total_non_cancelled) * 100.0, 1)
            if total_non_cancelled > 0
            else 100.0
        )
        jobs_per_min = round(recent_done / 10.0, 2)
        eta_seconds = (
            int((remaining / jobs_per_min) * 60)
            if remaining > 0 and jobs_per_min > 0
            else (0 if remaining == 0 else None)
        )

        return {
            "counts": counts,
            "queue_depth": {PENDING: counts[PENDING], PROCESSING: counts[PROCESSING]},
            "duration_ms": _percentiles(durations),
            "oldest_pending_age_s": (round(time.time() - float(oldest), 1) if oldest else None),
            "failed_total": counts[FAILED],
            "completion_pct": completion_pct,
            "jobs_per_min": jobs_per_min,
            "eta_seconds": eta_seconds,
        }

    # ------------------------------------------------------------------ #
    # State transitions (concurrency-safe via FOR UPDATE SKIP LOCKED)
    # ------------------------------------------------------------------ #

    def claim_next(self, now: float | None = None) -> JobRecord | None:
        ts = time.time() if now is None else float(now)
        sql = f"""
            WITH next_job AS (
                SELECT id
                FROM ai.processing_jobs
                WHERE status = %s AND next_attempt_at <= %s
                ORDER BY
                    CASE job_type
                        WHEN 'refresh_match' THEN 0
                        WHEN 'bulk_reindex' THEN 2
                        ELSE 1
                    END ASC,
                    created_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            UPDATE ai.processing_jobs j
            SET status = %s,
                attempt_count = j.attempt_count + 1,
                started_at = COALESCE(j.started_at, %s),
                updated_at = %s
            FROM next_job
            WHERE j.id = next_job.id
            RETURNING {', '.join('j.' + c.strip() for c in _SELECT_COLS.split(','))}
        """
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (PENDING, ts, PROCESSING, ts, ts))
                row = cur.fetchone()
            conn.commit()
        return _row_to_record(row) if row else None

    def set_step(self, job_id: str, step: str) -> JobRecord:
        return self._apply(
            job_id,
            step=step,
            progress=progress_for(PROCESSING, step),
            _require=PROCESSING,
        )

    def set_content_hash(self, job_id: str, content_hash: str) -> JobRecord:
        return self._apply(job_id, content_hash=content_hash)

    def mark_ready(
        self,
        job_id: str,
        warnings: list[str] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> JobRecord:
        now = time.time()
        extra: dict[str, Any] = {}
        if meta is not None:
            extra["meta"] = meta
        return self._apply(
            job_id,
            status=READY,
            progress=100,
            warnings=list(warnings or []),
            last_error=None,
            finished_at=now,
            _duration=True,
            _require=PROCESSING,
            **extra,
        )

    def mark_failed(self, job_id: str, last_error: str) -> JobRecord:
        now = time.time()
        return self._apply(
            job_id,
            status=FAILED,
            last_error=(last_error or "")[:ERROR_MAX_CHARS],
            finished_at=now,
            _duration=True,
            _require=PROCESSING,
        )

    def requeue(
        self, job_id: str, *, delay_s: float = 0.0, last_error: str | None = None
    ) -> JobRecord:
        now = time.time()
        return self._apply(
            job_id,
            status=PENDING,
            last_error=None if last_error is None else last_error[:ERROR_MAX_CHARS],
            next_attempt_at=now + max(0.0, delay_s),
            _require=PROCESSING,
        )

    def retry(self, job_id: str) -> JobRecord:
        now = time.time()
        return self._apply(
            job_id,
            status=PENDING,
            step=STEP_RECEIVED,
            progress=progress_for(PENDING, STEP_RECEIVED),
            attempt_count=0,
            last_error=None,
            next_attempt_at=now,
            started_at=None,
            finished_at=None,
            duration_ms=None,
            _require=FAILED,
        )

    def cancel(self, job_id: str) -> JobRecord:
        now = time.time()
        return self._apply(
            job_id,
            status=CANCELLED,
            finished_at=now,
            _duration=True,
            _require=PENDING,
        )

    def retry_all_failed(self) -> int:
        """BR-04 / BR-07 / BR-08: Atomically retry only the latest FAILED task per entity
        that does NOT already have an active (PENDING/PROCESSING) task."""
        now = time.time()
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    WITH latest_failed AS (
                        SELECT DISTINCT ON (document_type, document_id) id
                        FROM ai.processing_jobs j
                        WHERE j.status = %s
                          AND NOT EXISTS (
                              SELECT 1
                              FROM ai.processing_jobs active
                              WHERE active.document_type = j.document_type
                                AND active.document_id = j.document_id
                                AND active.status IN (%s, %s)
                          )
                        ORDER BY document_type, document_id, updated_at DESC
                    ),
                    locked AS (
                        SELECT j.id
                        FROM ai.processing_jobs j
                        JOIN latest_failed lf ON lf.id = j.id
                        WHERE j.status = %s
                        FOR UPDATE SKIP LOCKED
                    )
                    UPDATE ai.processing_jobs j
                    SET status = %s,
                        step = %s,
                        progress = %s,
                        attempt_count = 0,
                        last_error = NULL,
                        next_attempt_at = %s,
                        started_at = NULL,
                        finished_at = NULL,
                        duration_ms = NULL,
                        updated_at = %s
                    FROM locked
                    WHERE j.id = locked.id
                    """,
                    (
                        FAILED,
                        PENDING,
                        PROCESSING,
                        FAILED,
                        PENDING,
                        STEP_RECEIVED,
                        progress_for(PENDING, STEP_RECEIVED),
                        now,
                        now,
                    ),
                )
                count = cur.rowcount
            conn.commit()
        return count

    def cancel_all_pending(self) -> int:
        """BR-03 / BR-06 / BR-07 / BR-09: Atomically cancel only PENDING tasks
        (never affects PROCESSING or already CANCELLED tasks)."""
        now = time.time()
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    WITH locked AS (
                        SELECT id
                        FROM ai.processing_jobs
                        WHERE status = %s
                        FOR UPDATE SKIP LOCKED
                    )
                    UPDATE ai.processing_jobs j
                    SET status = %s, finished_at = %s, updated_at = %s
                    FROM locked
                    WHERE j.id = locked.id
                    """,
                    (PENDING, CANCELLED, now, now),
                )
                count = cur.rowcount
            conn.commit()
        return count

    def requeue_stale(self, max_age_s: float, max_attempts: int) -> int:
        now = time.time()
        cutoff = now - max_age_s
        requeued = 0
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_SELECT_COLS} FROM ai.processing_jobs "
                    "WHERE status = %s AND updated_at < %s",
                    (PROCESSING, cutoff),
                )
                rows = cur.fetchall()
        for row in rows:
            record = _row_to_record(row)
            error = format_error(
                record.step,
                "STALE_TIMEOUT",
                f"job kẹt quá {max_age_s:.0f}s, worker có thể đã chết",
            )
            if record.attempt_count >= max_attempts:
                self._apply(
                    record.id,
                    status=FAILED,
                    last_error=error,
                    finished_at=now,
                    _duration=True,
                )
            else:
                self._apply(
                    record.id,
                    status=PENDING,
                    next_attempt_at=now,
                )
            requeued += 1
        return requeued

    def _apply(self, job_id: str, **fields: Any) -> JobRecord:
        required = fields.pop("_require", None)
        want_duration = fields.pop("_duration", False)
        status = fields.get("status")
        now = time.time()

        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_SELECT_COLS} FROM ai.processing_jobs WHERE id = %s FOR UPDATE",
                    (job_id,),
                )
                row = cur.fetchone()
                if row is None:
                    raise KeyError(f"job không tồn tại: {job_id!r}")
                record = _row_to_record(row)
                if required is not None and record.status != required:
                    raise TransitionError(
                        f"thao tác này chỉ hợp lệ khi job ở trạng thái {required}, "
                        f"hiện đang {record.status}"
                    )
                if (
                    status is not None
                    and status != record.status
                    and status not in TRANSITIONS.get(record.status, set())
                ):
                    raise TransitionError(f"không hợp lệ: {record.status} -> {status}")

                updates = dict(fields)
                if want_duration:
                    base = record.started_at or record.created_at
                    updates["duration_ms"] = max(0, int((now - base) * 1000))
                updates["updated_at"] = now

                set_parts: list[str] = []
                values: list[Any] = []
                for col, val in updates.items():
                    if col in ("warnings", "meta"):
                        set_parts.append(f"{col} = %s::jsonb")
                        values.append(json.dumps(val, ensure_ascii=False))
                    else:
                        set_parts.append(f"{col} = %s")
                        values.append(val)
                values.append(job_id)

                cur.execute(
                    f"UPDATE ai.processing_jobs SET {', '.join(set_parts)} "
                    f"WHERE id = %s RETURNING {_SELECT_COLS}",
                    tuple(values),
                )
                updated = cur.fetchone()
            conn.commit()
        return _row_to_record(updated)


__all__ = ["PostgresProcessingStore"]
