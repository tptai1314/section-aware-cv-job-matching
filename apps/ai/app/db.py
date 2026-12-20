"""PostgreSQL connection helper for Supabase + pgvector (psycopg3).

- Always sets `prepare_threshold=None` so it works cleanly behind Supabase
  PgBouncer (both Session pooler :5432 and Transaction pooler :6543).
- Uses `psycopg_pool.ConnectionPool` when installed, falling back to direct
  `psycopg.connect` context managers otherwise.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.rows import dict_row

try:
    from psycopg_pool import ConnectionPool  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional runtime speedup
    ConnectionPool = None  # type: ignore[assignment]

_POOL_LOCK = threading.Lock()
_POOLS: dict[str, Any] = {}


def get_pool(database_url: str):
    if ConnectionPool is None:
        return None
    with _POOL_LOCK:
        pool = _POOLS.get(database_url)
        if pool is None:
            pool = ConnectionPool(
                conninfo=database_url,
                min_size=1,
                max_size=10,
                max_idle=300.0,
                max_lifetime=1800.0,
                check=ConnectionPool.check_connection,
                kwargs={
                    "prepare_threshold": None,
                    "row_factory": dict_row,
                    "keepalives": 1,
                    "keepalives_idle": 30,
                    "keepalives_interval": 10,
                    "keepalives_count": 5,
                },
                open=True,
            )
            _POOLS[database_url] = pool
        return pool


def close_pools() -> None:
    with _POOL_LOCK:
        for pool in _POOLS.values():
            try:
                pool.close()
            except Exception:
                pass
        _POOLS.clear()


@contextmanager
def connect(database_url: str, *, autocommit: bool = False) -> Iterator[psycopg.Connection]:
    """Yield a psycopg connection configured for Supabase + dict_row."""
    pool = None if autocommit else get_pool(database_url)
    if pool is not None:
        with pool.connection() as conn:
            yield conn
        return
    with psycopg.connect(
        database_url,
        prepare_threshold=None,
        row_factory=dict_row,
        autocommit=autocommit,
    ) as conn:
        yield conn


def format_vector(vector: Sequence[float]) -> str:
    """Format a float vector into pgvector text literal '[v1,v2,...]'."""
    return "[" + ",".join(f"{float(v):.6f}" for v in vector) + "]"


def parse_entity_id(doc_id: str) -> int | None:
    """Extract numeric entity id from 'jd_12', 'cv_45', or '45'."""
    match = re.fullmatch(r"(?:cv|jd)_(\d+)|(\d+)", str(doc_id).strip())
    if not match:
        return None
    raw = match.group(1) or match.group(2)
    return int(raw) if raw is not None else None


def canonical_hash(payload: Mapping[str, Any]) -> str:
    """Stable SHA-256 hash of a structured payload (for skip-reembed / dedupe)."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


__all__ = [
    "canonical_hash",
    "close_pools",
    "connect",
    "format_vector",
    "get_pool",
    "parse_entity_id",
]
