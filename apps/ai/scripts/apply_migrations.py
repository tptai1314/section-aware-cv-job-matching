"""Apply SQL migrations in apps/ai/migrations/ against Supabase PostgreSQL."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import psycopg


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        root = Path(__file__).resolve().parent.parent
        for candidate in (root / ".env", root.parent.parent / ".env"):
            if candidate.is_file():
                load_dotenv(candidate, override=False)
    except ImportError:
        pass


def main() -> int:
    _load_env()
    database_url = (
        os.environ.get("DIRECT_URL") or os.environ.get("DATABASE_URL") or ""
    ).strip()
    if not database_url:
        print("ERROR: DIRECT_URL or DATABASE_URL is required.", file=sys.stderr)
        return 1

    migrations_dir = Path(__file__).resolve().parent.parent / "migrations"
    sql_files = sorted(migrations_dir.glob("*.sql"))
    if not sql_files:
        print("No migration files found.")
        return 0

    with psycopg.connect(database_url, prepare_threshold=None, autocommit=True) as conn:
        with conn.cursor() as cur:
            for sql_file in sql_files:
                print(f"Applying {sql_file.name}...")
                cur.execute(sql_file.read_text(encoding="utf-8"))
                print(f"Applied {sql_file.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
