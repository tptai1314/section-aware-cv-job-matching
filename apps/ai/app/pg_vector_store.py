"""PostgreSQL + pgvector document & vector store (replaces Chroma + JSONL).

Stores both the BGE-M3 1024-dim vector and the structured JSONB payload in
`ai.document_embeddings`, enabling 1-query Stage-1 pre-filtering + HNSW
similarity search directly joined with `public."Job"` / `public."FreelancerProfile"`
and `ai.match_dismissals`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .db import canonical_hash, connect, format_vector, parse_entity_id

logger = logging.getLogger("app.pg_vector_store")


@dataclass(frozen=True)
class CandidateHit:
    doc_id: str
    entity_id: int | None
    semantic: float
    payload: dict[str, Any]
    section_embeddings: dict[str, list[float]]
    is_newcomer: bool = False


class PgVectorStore:
    def __init__(self, database_url: str, embed_dim: int = 1024) -> None:
        self.database_url = database_url
        self.embed_dim = embed_dim

    def upsert_document(
        self,
        *,
        doc_type: str,
        doc_id: str,
        embedding: Sequence[float],
        payload: Mapping[str, Any],
        version: int = 1,
        embed_model: str = "BAAI/bge-m3",
        content_hash: str | None = None,
        owner_id: str | None = None,
        visibility: str = "public",
        title: str | None = None,
        section_embeddings: Mapping[str, Sequence[float]] | None = None,
    ) -> bool:
        """Upsert embedding + payload into `ai.document_embeddings`.

        Anti-race-condition (UC-51.04): only updates when incoming `version` is
        >= existing `version`. Returns True if inserted/updated, False if skipped
        because a newer version already exists.
        """
        vec_literal = format_vector(embedding)
        entity_id = parse_entity_id(doc_id)
        digest = content_hash or canonical_hash(payload)
        payload_json = json.dumps(dict(payload), ensure_ascii=False, default=str)
        sections_json = json.dumps(
            {k: [float(x) for x in v] for k, v in (section_embeddings or {}).items()},
            ensure_ascii=False,
        )

        sql = """
            INSERT INTO ai.document_embeddings (
                doc_type, doc_id, entity_id, owner_id, visibility, title,
                content_hash, version, embed_model, embedding,
                section_embeddings, payload, status, updated_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s::vector,
                %s::jsonb, %s::jsonb, 'READY', NOW()
            )
            ON CONFLICT (doc_type, doc_id) DO UPDATE SET
                entity_id          = EXCLUDED.entity_id,
                owner_id           = COALESCE(EXCLUDED.owner_id, ai.document_embeddings.owner_id),
                visibility         = EXCLUDED.visibility,
                title              = COALESCE(EXCLUDED.title, ai.document_embeddings.title),
                content_hash       = EXCLUDED.content_hash,
                version            = EXCLUDED.version,
                embed_model        = EXCLUDED.embed_model,
                embedding          = EXCLUDED.embedding,
                section_embeddings = EXCLUDED.section_embeddings,
                payload            = EXCLUDED.payload,
                status             = 'READY',
                updated_at         = NOW()
            WHERE ai.document_embeddings.version <= EXCLUDED.version
            RETURNING doc_id
        """
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        doc_type,
                        doc_id,
                        entity_id,
                        owner_id,
                        visibility or "public",
                        title or payload.get("title"),
                        digest,
                        int(version),
                        embed_model,
                        vec_literal,
                        sections_json,
                        payload_json,
                    ),
                )
                row = cur.fetchone()
            conn.commit()
        return row is not None

    def delete_documents(self, docs: Iterable[tuple[str, str]]) -> int:
        pairs = [(str(t), str(i)) for t, i in docs if t and i]
        if not pairs:
            return 0
        deleted = 0
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                for doc_type, doc_id in pairs:
                    cur.execute(
                        "DELETE FROM ai.document_embeddings WHERE doc_type = %s AND doc_id = %s",
                        (doc_type, doc_id),
                    )
                    deleted += cur.rowcount
            conn.commit()
        return deleted

    def prune_orphans(
        self,
        *,
        active_cv_ids: list[str],
        active_jd_ids: list[str],
    ) -> int:
        """Delete stale embeddings for jobs/profiles that are no longer open/active."""
        deleted = 0
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                if active_cv_ids:
                    cur.execute(
                        "DELETE FROM ai.document_embeddings "
                        "WHERE doc_type = 'cv' AND NOT (doc_id = ANY(%s))",
                        (active_cv_ids,),
                    )
                else:
                    cur.execute("DELETE FROM ai.document_embeddings WHERE doc_type = 'cv'")
                deleted += cur.rowcount

                if active_jd_ids:
                    cur.execute(
                        "DELETE FROM ai.document_embeddings "
                        "WHERE doc_type = 'jd' AND NOT (doc_id = ANY(%s))",
                        (active_jd_ids,),
                    )
                else:
                    cur.execute("DELETE FROM ai.document_embeddings WHERE doc_type = 'jd'")
                deleted += cur.rowcount
            conn.commit()
        return deleted

    def get_document(self, doc_type: str, doc_id: str) -> dict[str, Any] | None:
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT doc_type, doc_id, entity_id, owner_id, visibility, title,
                           content_hash, version, embed_model, payload,
                           section_embeddings, status, updated_at
                    FROM ai.document_embeddings
                    WHERE doc_type = %s AND doc_id = %s
                    """,
                    (doc_type, doc_id),
                )
                row = cur.fetchone()
        return dict(row) if row else None

    def get_document_vectors(
        self, doc_type: str, doc_id: str
    ) -> tuple[list[float], dict[str, list[float]]] | None:
        """Read pre-computed BGE-M3 embedding + section_embeddings to avoid re-encoding on CPU."""
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT embedding::text AS emb_text, section_embeddings
                    FROM ai.document_embeddings
                    WHERE doc_type = %s AND doc_id = %s
                      AND status = 'READY' AND embedding IS NOT NULL
                    """,
                    (doc_type, doc_id),
                )
                row = cur.fetchone()
        if not row or not row.get("emb_text"):
            return None
        raw = str(row["emb_text"]).strip().strip("[]")
        if not raw:
            return None
        vec = [float(x) for x in raw.split(",")]
        sections = row.get("section_embeddings") or {}
        if isinstance(sections, str):
            sections = json.loads(sections)
        sec_vecs = {
            str(k): [float(x) for x in v]
            for k, v in sections.items()
            if isinstance(v, list) and v
        }
        return vec, sec_vecs

    def has_ready_document(
        self,
        doc_type: str,
        doc_id: str,
        version: int,
        content_hash: str | None = None,
        embed_model: str | None = None,
    ) -> bool:
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT version, content_hash, embed_model, status
                    FROM ai.document_embeddings
                    WHERE doc_type = %s AND doc_id = %s AND status = 'READY'
                    """,
                    (doc_type, doc_id),
                )
                row = cur.fetchone()
        if not row:
            return False
        if embed_model and row.get("embed_model") != embed_model:
            return False
        # If content_hash matches an already-indexed READY embedding with the same model,
        # we can safely skip re-embedding even if a refresh bumped `version`.
        if content_hash and row.get("content_hash") == content_hash:
            return True
        if int(row["version"]) < int(version):
            return False
        if content_hash and row.get("content_hash") != content_hash:
            return False
        return True

    def count_embeddings(self) -> dict[str, int]:
        counts = {"cv": 0, "jd": 0, "total": 0}
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT doc_type, COUNT(*) AS n FROM ai.document_embeddings "
                    "WHERE status = 'READY' GROUP BY doc_type"
                )
                for row in cur.fetchall():
                    counts[str(row["doc_type"])] = int(row["n"])
        counts["total"] = counts["cv"] + counts["jd"]
        return counts

    # ------------------------------------------------------------------ #
    # Stage 1 Retrieval: Hard Filters + pgvector HNSW Top-K
    # ------------------------------------------------------------------ #

    def search_candidates(
        self,
        *,
        target_type: str,
        query_embedding: Sequence[float],
        pool_size: int = 100,
        requester_user_id: int | None = None,
        exclude_owner_id: str | None = None,
        exclude_entity_ids: Sequence[int] | None = None,
        job_id_for_proposal_filter: int | None = None,
        require_open_job: bool = True,
        require_kyc: bool = True,
        exclude_busy_freelancers: bool = True,
        apply_dismissals: bool = True,
    ) -> list[CandidateHit]:
        """Stage 1 retrieval using pgvector cosine distance + live SQL hard filters."""
        vec_literal = format_vector(query_embedding)
        limit = max(1, min(int(pool_size), 500))

        try:
            if target_type == "jd" and require_open_job:
                return self._search_jobs(
                    vec_literal=vec_literal,
                    limit=limit,
                    requester_user_id=requester_user_id,
                    exclude_owner_id=exclude_owner_id,
                    exclude_entity_ids=exclude_entity_ids,
                    apply_dismissals=apply_dismissals,
                )
            if target_type == "cv" and (require_kyc or exclude_busy_freelancers or job_id_for_proposal_filter):
                return self._search_freelancers(
                    vec_literal=vec_literal,
                    limit=limit,
                    requester_user_id=requester_user_id,
                    exclude_owner_id=exclude_owner_id,
                    exclude_entity_ids=exclude_entity_ids,
                    job_id=job_id_for_proposal_filter,
                    require_kyc=require_kyc,
                    exclude_busy=exclude_busy_freelancers,
                    apply_dismissals=apply_dismissals,
                )
        except Exception as exc:
            logger.warning(
                "live business-table join failed (%s: %s) — falling back to ai.document_embeddings only",
                type(exc).__name__,
                exc,
            )

        return self._search_embeddings_only(
            target_type=target_type,
            vec_literal=vec_literal,
            limit=limit,
            requester_user_id=requester_user_id,
            exclude_owner_id=exclude_owner_id,
            exclude_entity_ids=exclude_entity_ids,
            apply_dismissals=apply_dismissals,
        )

    def _search_jobs(
        self,
        *,
        vec_literal: str,
        limit: int,
        requester_user_id: int | None,
        exclude_owner_id: str | None,
        exclude_entity_ids: Sequence[int] | None,
        apply_dismissals: bool,
    ) -> list[CandidateHit]:
        clauses = [
            "e.doc_type = 'jd'",
            "e.status = 'READY'",
            "e.embedding IS NOT NULL",
            "j.status = 'OPEN'",
            'j."deletedAt" IS NULL',
            'c."isBanned" = FALSE',
            'c."deletedAt" IS NULL',
            '(j."expiryDate" IS NULL OR j."expiryDate" > NOW())',
            'j."positionsFilled" < j."positionsRequired"',
        ]
        params: list[Any] = [vec_literal]

        if exclude_owner_id is not None and str(exclude_owner_id).isdigit():
            clauses.append('j."clientId" != %s')
            params.append(int(exclude_owner_id))

        if requester_user_id is not None:
            # Exclude jobs the freelancer already applied to (UC-44.01 hard filter)
            clauses.append(
                'NOT EXISTS (SELECT 1 FROM public."Proposal" p '
                'WHERE p."jobId" = j.id AND p."freelancerId" = %s '
                'AND p."deletedAt" IS NULL AND p.status != \'WITHDRAWN\')'
            )
            params.append(int(requester_user_id))
            if apply_dismissals:
                clauses.append(
                    "NOT EXISTS (SELECT 1 FROM ai.match_dismissals d "
                    "WHERE d.user_id = %s AND d.target_type = 'jd' AND d.target_id = j.id)"
                )
                params.append(int(requester_user_id))

        if exclude_entity_ids:
            clauses.append("j.id != ALL(%s)")
            params.append([int(x) for x in exclude_entity_ids])

        params.extend([vec_literal, limit])
        sql = f"""
            SELECT e.doc_id,
                   e.entity_id,
                   e.payload,
                   e.section_embeddings,
                   GREATEST(0.0, LEAST(1.0, 1.0 - (e.embedding <=> %s::vector))) AS semantic,
                   FALSE AS is_newcomer
            FROM ai.document_embeddings e
            JOIN public."Job" j ON j.id = e.entity_id
            JOIN public."User" c ON c.id = j."clientId"
            WHERE {' AND '.join(clauses)}
            ORDER BY e.embedding <=> %s::vector ASC
            LIMIT %s
        """
        return self._run_search(sql, params)

    def _search_freelancers(
        self,
        *,
        vec_literal: str,
        limit: int,
        requester_user_id: int | None,
        exclude_owner_id: str | None,
        exclude_entity_ids: Sequence[int] | None,
        job_id: int | None,
        require_kyc: bool,
        exclude_busy: bool,
        apply_dismissals: bool,
    ) -> list[CandidateHit]:
        clauses = [
            "e.doc_type = 'cv'",
            "e.status = 'READY'",
            "e.embedding IS NOT NULL",
            'u."deletedAt" IS NULL',
            'u."isBanned" = FALSE',
        ]
        params: list[Any] = [vec_literal]

        if require_kyc:
            clauses.append('fp."idVerified" = TRUE')

        if exclude_busy:
            clauses.append('pr."availabilityStatus" != \'BUSY\'')

        if exclude_owner_id is not None and str(exclude_owner_id).isdigit():
            clauses.append('pr."userId" != %s')
            params.append(int(exclude_owner_id))

        if job_id is not None:
            # Exclude freelancers who already applied to this job (UC-44.03 hard filter)
            clauses.append(
                'NOT EXISTS (SELECT 1 FROM public."Proposal" p '
                'WHERE p."jobId" = %s AND p."freelancerId" = pr."userId" '
                'AND p."deletedAt" IS NULL AND p.status != \'WITHDRAWN\')'
            )
            params.append(int(job_id))

        if requester_user_id is not None and apply_dismissals:
            clauses.append(
                "NOT EXISTS (SELECT 1 FROM ai.match_dismissals d "
                "WHERE d.user_id = %s AND d.target_type = 'cv' AND d.target_id = fp.id)"
            )
            params.append(int(requester_user_id))

        if exclude_entity_ids:
            clauses.append("fp.id != ALL(%s)")
            params.append([int(x) for x in exclude_entity_ids])

        params.extend([vec_literal, limit])
        sql = f"""
            SELECT e.doc_id,
                   e.entity_id,
                   e.payload,
                   e.section_embeddings,
                   GREATEST(0.0, LEAST(1.0, 1.0 - (e.embedding <=> %s::vector))) AS semantic,
                   FALSE AS is_newcomer
            FROM ai.document_embeddings e
            JOIN public."FreelancerProfile" fp ON fp.id = e.entity_id
            JOIN public."Profile" pr ON pr.id = fp."profileId"
            JOIN public."User" u ON u.id = pr."userId"
            WHERE {' AND '.join(clauses)}
            ORDER BY e.embedding <=> %s::vector ASC
            LIMIT %s
        """
        return self._run_search(sql, params)

    def _search_embeddings_only(
        self,
        *,
        target_type: str,
        vec_literal: str,
        limit: int,
        requester_user_id: int | None,
        exclude_owner_id: str | None,
        exclude_entity_ids: Sequence[int] | None,
        apply_dismissals: bool,
    ) -> list[CandidateHit]:
        clauses = [
            "e.doc_type = %s",
            "e.status = 'READY'",
            "e.embedding IS NOT NULL",
        ]
        params: list[Any] = [vec_literal, target_type]

        if exclude_owner_id is not None:
            clauses.append("(e.owner_id IS NULL OR e.owner_id != %s)")
            params.append(str(exclude_owner_id))

        if requester_user_id is not None and apply_dismissals:
            clauses.append(
                "NOT EXISTS (SELECT 1 FROM ai.match_dismissals d "
                "WHERE d.user_id = %s AND d.target_type = e.doc_type AND d.target_id = e.entity_id)"
            )
            params.append(int(requester_user_id))

        if exclude_entity_ids:
            clauses.append("(e.entity_id IS NULL OR e.entity_id != ALL(%s))")
            params.append([int(x) for x in exclude_entity_ids])

        params.extend([vec_literal, limit])
        sql = f"""
            SELECT e.doc_id,
                   e.entity_id,
                   e.payload,
                   e.section_embeddings,
                   GREATEST(0.0, LEAST(1.0, 1.0 - (e.embedding <=> %s::vector))) AS semantic,
                   FALSE AS is_newcomer
            FROM ai.document_embeddings e
            WHERE {' AND '.join(clauses)}
            ORDER BY e.embedding <=> %s::vector ASC
            LIMIT %s
        """
        return self._run_search(sql, params)

    def _run_search(self, sql: str, params: Sequence[Any]) -> list[CandidateHit]:
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()
        hits: list[CandidateHit] = []
        for row in rows:
            payload = row.get("payload") or {}
            if isinstance(payload, str):
                payload = json.loads(payload)
            sections = row.get("section_embeddings") or {}
            if isinstance(sections, str):
                sections = json.loads(sections)
            hits.append(
                CandidateHit(
                    doc_id=str(row["doc_id"]),
                    entity_id=row.get("entity_id"),
                    semantic=float(row.get("semantic") or 0.0),
                    payload=dict(payload),
                    section_embeddings=dict(sections),
                    is_newcomer=bool(row.get("is_newcomer")),
                )
            )
        return hits

    # ------------------------------------------------------------------ #
    # Dismissals (UC-44.07)
    # ------------------------------------------------------------------ #

    def upsert_dismissal(
        self,
        *,
        user_id: int,
        target_type: str,
        target_id: int,
        reason: str | None = None,
    ) -> dict[str, Any]:
        sql = """
            INSERT INTO ai.match_dismissals (user_id, target_type, target_id, reason)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (user_id, target_type, target_id) DO UPDATE SET
                reason = COALESCE(EXCLUDED.reason, ai.match_dismissals.reason),
                created_at = NOW()
            RETURNING id, user_id, target_type, target_id, reason, created_at
        """
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (int(user_id), target_type, int(target_id), reason))
                row = cur.fetchone()
            conn.commit()
        return dict(row) if row else {}

    def list_dismissals(self, user_id: int, target_type: str | None = None) -> list[dict[str, Any]]:
        with connect(self.database_url) as conn:
            with conn.cursor() as cur:
                if target_type:
                    cur.execute(
                        "SELECT id, user_id, target_type, target_id, reason, created_at "
                        "FROM ai.match_dismissals WHERE user_id = %s AND target_type = %s "
                        "ORDER BY created_at DESC",
                        (int(user_id), target_type),
                    )
                else:
                    cur.execute(
                        "SELECT id, user_id, target_type, target_id, reason, created_at "
                        "FROM ai.match_dismissals WHERE user_id = %s ORDER BY created_at DESC",
                        (int(user_id),),
                    )
                rows = cur.fetchall()
        return [dict(r) for r in rows]


__all__ = ["CandidateHit", "PgVectorStore"]
