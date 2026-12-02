"""AI Feature Flags / Kill Switch (UC-51.02) backed by `ai.feature_flags`.

- Cached in RAM with a short TTL (default 5s) so checking a flag adds ~0ms.
- Immediate cache invalidation when an Admin toggles any feature.
- Also provides `clear_ai_cache()` to flush `ai.match_explanations` / cached recommendations.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from .db import connect

logger = logging.getLogger("app.feature_flags")

DEFAULT_FLAGS: dict[str, dict[str, Any]] = {
    "parse_cv": {
        "feature_key": "parse_cv",
        "display_name": "Parse & Apply CV",
        "is_enabled": True,
        "reason": None,
        "updated_by": None,
        "updated_at": None,
    },
    "best_matches": {
        "feature_key": "best_matches",
        "display_name": "View Best Matches",
        "is_enabled": True,
        "reason": None,
        "updated_by": None,
        "updated_at": None,
    },
    "recommended_freelancers": {
        "feature_key": "recommended_freelancers",
        "display_name": "Recommended Freelancers",
        "is_enabled": True,
        "reason": None,
        "updated_by": None,
        "updated_at": None,
    },
    "match_explanation": {
        "feature_key": "match_explanation",
        "display_name": "AI Match Explanation",
        "is_enabled": True,
        "reason": None,
        "updated_by": None,
        "updated_at": None,
    },
}


class FeatureFlagManager:
    def __init__(self, database_url: str | None, ttl_s: float = 5.0) -> None:
        self.database_url = database_url
        self.ttl_s = max(0.0, float(ttl_s))
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in DEFAULT_FLAGS.items()
        }
        self._expires_at: float = 0.0

    def invalidate_cache(self) -> None:
        with self._lock:
            self._expires_at = 0.0

    def _refresh_locked(self) -> None:
        if not self.database_url:
            self._expires_at = time.monotonic() + self.ttl_s
            return
        try:
            with connect(self.database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT feature_key, display_name, is_enabled, reason, updated_by, updated_at "
                        "FROM ai.feature_flags ORDER BY feature_key"
                    )
                    rows = cur.fetchall()
            fresh = {k: dict(v) for k, v in DEFAULT_FLAGS.items()}
            for row in rows:
                key = str(row["feature_key"])
                fresh[key] = {
                    "feature_key": key,
                    "display_name": str(row["display_name"]),
                    "is_enabled": bool(row["is_enabled"]),
                    "reason": row.get("reason"),
                    "updated_by": row.get("updated_by"),
                    "updated_at": (
                        row["updated_at"].isoformat()
                        if hasattr(row.get("updated_at"), "isoformat")
                        else row.get("updated_at")
                    ),
                }
            self._cache = fresh
            self._expires_at = time.monotonic() + self.ttl_s
        except Exception as exc:
            logger.warning("failed to refresh feature flags (%s: %s)", type(exc).__name__, exc)
            self._expires_at = time.monotonic() + min(self.ttl_s, 2.0)

    def list_flags(self, *, force_refresh: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            if force_refresh or now >= self._expires_at:
                self._refresh_locked()
            return [dict(v) for v in self._cache.values()]

    def get_flag(self, feature_key: str) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if now >= self._expires_at:
                self._refresh_locked()
            found = self._cache.get(feature_key)
            if found is not None:
                return dict(found)
        return {
            "feature_key": feature_key,
            "display_name": feature_key,
            "is_enabled": True,
            "reason": None,
            "updated_by": None,
            "updated_at": None,
        }

    def is_enabled(self, feature_key: str) -> bool:
        return bool(self.get_flag(feature_key).get("is_enabled", True))

    def set_flag(
        self,
        feature_key: str,
        *,
        is_enabled: bool,
        reason: str | None = None,
        updated_by: int | None = None,
    ) -> dict[str, Any]:
        display_name = DEFAULT_FLAGS.get(feature_key, {}).get("display_name", feature_key)
        if not self.database_url:
            with self._lock:
                entry = {
                    "feature_key": feature_key,
                    "display_name": display_name,
                    "is_enabled": bool(is_enabled),
                    "reason": reason,
                    "updated_by": updated_by,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                self._cache[feature_key] = entry
                return dict(entry)

        sql = """
            INSERT INTO ai.feature_flags (feature_key, display_name, is_enabled, reason, updated_by, updated_at)
            VALUES (%s, %s, %s, %s, %s, NOW())
            ON CONFLICT (feature_key) DO UPDATE SET
                is_enabled = EXCLUDED.is_enabled,
                reason     = EXCLUDED.reason,
                updated_by = EXCLUDED.updated_by,
                updated_at = NOW()
            RETURNING feature_key, display_name, is_enabled, reason, updated_by, updated_at
        """
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (feature_key, display_name, bool(is_enabled), reason, updated_by),
                )
                row = cur.fetchone()
            conn.commit()
        self.invalidate_cache()
        if not row:
            return self.get_flag(feature_key)
        return {
            "feature_key": str(row["feature_key"]),
            "display_name": str(row["display_name"]),
            "is_enabled": bool(row["is_enabled"]),
            "reason": row.get("reason"),
            "updated_by": row.get("updated_by"),
            "updated_at": (
                row["updated_at"].isoformat()
                if hasattr(row.get("updated_at"), "isoformat")
                else row.get("updated_at")
            ),
        }

    def clear_ai_cache(self, scope: str = "all") -> dict[str, int]:
        """Clear cached AI explanations and/or recommendation cache rows (UC-51.02)."""
        cleared = {"explanations": 0, "recommendations": 0}
        if not self.database_url:
            return cleared
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                if scope in ("all", "explanations"):
                    cur.execute("DELETE FROM ai.match_explanations")
                    cleared["explanations"] = cur.rowcount
                if scope in ("all", "recommendations"):
                    try:
                        cur.execute('DELETE FROM public."Recommendation"')
                        cleared["recommendations"] = cur.rowcount
                    except Exception:
                        conn.rollback()
                        return cleared
            conn.commit()
        return cleared


__all__ = ["DEFAULT_FLAGS", "FeatureFlagManager"]
