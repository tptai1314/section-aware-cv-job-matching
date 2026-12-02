"""Async AI Usage & Error Logs (UC-51.03) + PII masking helper."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

from .db import connect

logger = logging.getLogger("app.usage_logger")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}(?!\d)")
_CCCD_RE = re.compile(r"\b\d{9,12}\b")


def mask_pii(text: str | None) -> str | None:
    """Redact emails, phone numbers, and 9-12 digit IDs before logging or LLM calls."""
    if text is None:
        return None
    out = _EMAIL_RE.sub("[EMAIL]", str(text))
    out = _PHONE_RE.sub(lambda m: "[PHONE]" if sum(c.isdigit() for c in m.group(0)) >= 9 else m.group(0), out)
    out = _CCCD_RE.sub("[ID]", out)
    return out


def mask_pii_in_obj(value: Any) -> Any:
    """Recursively mask PII strings inside dicts/lists without mutating input."""
    if isinstance(value, str):
        return mask_pii(value)
    if isinstance(value, list):
        return [mask_pii_in_obj(v) for v in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if key_lower in ("email", "phone", "phonenumber", "phone_number", "cccd", "id_number", "address"):
                out[k] = "[REDACTED]"
            else:
                out[k] = mask_pii_in_obj(v)
        return out
    return value


class UsageLogger:
    def __init__(self, database_url: str | None) -> None:
        self.database_url = database_url

    def log(
        self,
        *,
        feature_key: str,
        source: str = "api",
        model_name: str | None = None,
        status: str = "SUCCESS",
        cache_hit: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        latency_ms: int = 0,
        error_code: str | None = None,
        error_message: str | None = None,
        user_id: int | None = None,
        entity_ref: str | None = None,
    ) -> None:
        """Insert a single telemetry row into `ai.usage_logs` (safe fire-and-forget)."""
        if not self.database_url:
            return
        pt = max(0, int(prompt_tokens or 0))
        ct = max(0, int(completion_tokens or 0))
        tt = max(0, int(total_tokens if total_tokens is not None else (pt + ct)))
        safe_msg = mask_pii(error_message)
        if safe_msg and len(safe_msg) > 1000:
            safe_msg = safe_msg[:1000]
        try:
            with connect(self.database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO ai.usage_logs (
                            feature_key, source, model_name, status, cache_hit,
                            prompt_tokens, completion_tokens, total_tokens,
                            latency_ms, error_code, error_message, user_id, entity_ref
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            feature_key,
                            source if source in ("api", "worker") else "api",
                            model_name,
                            status if status in ("SUCCESS", "ERROR", "TIMEOUT", "BLOCKED_KILL_SWITCH") else "ERROR",
                            bool(cache_hit),
                            pt,
                            ct,
                            tt,
                            max(0, int(latency_ms or 0)),
                            error_code,
                            safe_msg,
                            int(user_id) if user_id is not None else None,
                            entity_ref,
                        ),
                    )
                conn.commit()
        except Exception as exc:
            logger.warning("failed to write ai.usage_logs (%s: %s)", type(exc).__name__, exc)

    def get_summary(self, *, days: int = 1) -> dict[str, Any]:
        """Aggregate KPIs for UC-51.03 dashboard (calls, tokens, cache hit %, latency, errors)."""
        window_days = max(1, min(int(days), 90))
        empty = {
            "window_days": window_days,
            "total_calls": 0,
            "success_calls": 0,
            "error_calls": 0,
            "blocked_calls": 0,
            "cache_hits": 0,
            "cache_hit_rate": 0.0,
            "error_rate": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "by_feature": [],
        }
        if not self.database_url:
            return empty

        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        COUNT(*) AS total_calls,
                        COUNT(*) FILTER (WHERE status = 'SUCCESS') AS success_calls,
                        COUNT(*) FILTER (WHERE status IN ('ERROR', 'TIMEOUT')) AS error_calls,
                        COUNT(*) FILTER (WHERE status = 'BLOCKED_KILL_SWITCH') AS blocked_calls,
                        COUNT(*) FILTER (WHERE cache_hit) AS cache_hits,
                        COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                        COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                        COALESCE(SUM(total_tokens), 0) AS total_tokens,
                        COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                        COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0) AS p95_latency_ms
                    FROM ai.usage_logs
                    WHERE created_at >= NOW() - (%s || ' days')::interval
                    """,
                    (window_days,),
                )
                row = cur.fetchone() or {}

                cur.execute(
                    """
                    SELECT
                        feature_key,
                        COUNT(*) AS calls,
                        COUNT(*) FILTER (WHERE status = 'SUCCESS') AS success_calls,
                        COUNT(*) FILTER (WHERE status IN ('ERROR', 'TIMEOUT')) AS error_calls,
                        COUNT(*) FILTER (WHERE cache_hit) AS cache_hits,
                        COALESCE(SUM(total_tokens), 0) AS total_tokens,
                        COALESCE(AVG(latency_ms), 0) AS avg_latency_ms
                    FROM ai.usage_logs
                    WHERE created_at >= NOW() - (%s || ' days')::interval
                    GROUP BY feature_key
                    ORDER BY calls DESC
                    """,
                    (window_days,),
                )
                feature_rows = cur.fetchall()

        total = int(row.get("total_calls") or 0)
        cache_hits = int(row.get("cache_hits") or 0)
        errors = int(row.get("error_calls") or 0)
        return {
            "window_days": window_days,
            "total_calls": total,
            "success_calls": int(row.get("success_calls") or 0),
            "error_calls": errors,
            "blocked_calls": int(row.get("blocked_calls") or 0),
            "cache_hits": cache_hits,
            "cache_hit_rate": round((cache_hits * 100.0 / total), 2) if total > 0 else 0.0,
            "error_rate": round((errors * 100.0 / total), 2) if total > 0 else 0.0,
            "prompt_tokens": int(row.get("prompt_tokens") or 0),
            "completion_tokens": int(row.get("completion_tokens") or 0),
            "total_tokens": int(row.get("total_tokens") or 0),
            "avg_latency_ms": round(float(row.get("avg_latency_ms") or 0.0), 1),
            "p95_latency_ms": round(float(row.get("p95_latency_ms") or 0.0), 1),
            "by_feature": [
                {
                    "feature_key": str(r["feature_key"]),
                    "calls": int(r["calls"]),
                    "success_calls": int(r["success_calls"]),
                    "error_calls": int(r["error_calls"]),
                    "cache_hits": int(r["cache_hits"]),
                    "total_tokens": int(r["total_tokens"]),
                    "avg_latency_ms": round(float(r["avg_latency_ms"] or 0.0), 1),
                }
                for r in feature_rows
            ],
        }

    def get_error_logs(
        self, *, limit: int = 50, feature_key: str | None = None
    ) -> list[dict[str, Any]]:
        if not self.database_url:
            return []
        lim = max(1, min(int(limit), 200))
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                if feature_key:
                    cur.execute(
                        """
                        SELECT id, feature_key, source, model_name, status, latency_ms,
                               error_code, error_message, user_id, entity_ref, created_at
                        FROM ai.usage_logs
                        WHERE status != 'SUCCESS' AND feature_key = %s
                        ORDER BY created_at DESC
                        LIMIT %s
                        """,
                        (feature_key, lim),
                    )
                else:
                    cur.execute(
                        """
                        SELECT id, feature_key, source, model_name, status, latency_ms,
                               error_code, error_message, user_id, entity_ref, created_at
                        FROM ai.usage_logs
                        WHERE status != 'SUCCESS'
                        ORDER BY created_at DESC
                        LIMIT %s
                        """,
                        (lim,),
                    )
                rows = cur.fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            if hasattr(item.get("created_at"), "isoformat"):
                item["created_at"] = item["created_at"].isoformat()
            out.append(item)
        return out


__all__ = ["UsageLogger", "mask_pii", "mask_pii_in_obj"]
