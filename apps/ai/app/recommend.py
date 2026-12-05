"""Internal hybrid ranking + pgvector indexing module (2-Stage Retrieval + Hybrid Reranking).

Modes for `/internal/recommend`:
  - **pgvector retrieval** (default when `DATABASE_URL` is configured and `candidates` is empty):
      Stage 1: SQL hard filters + pgvector HNSW Top-K (in `ai.document_embeddings`).
      Stage 2: Python Hybrid Reranking (`cvjd.service.MatchingService.rank_structured`)
               + section-level cosine breakdown + Cold Start / Newcomer Boost.
  - **stateless**: `candidates` provided in payload -> Stage 2 Hybrid Reranking directly.
"""

from __future__ import annotations

import logging
import math
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Allow importing `cvjd` outside PYTHONPATH or inside Docker container
_CURR = Path(__file__).resolve()
_SRC = None
for _p in _CURR.parents:
    _candidate = _p / "src"
    if (_candidate / "cvjd").is_dir():
        _SRC = _candidate
        break

if _SRC and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from cvjd.data import document_from_payload
from cvjd.service import MatchingService
from cvjd.utils.config import load_config

from . import explain as explain_mod
from .db import canonical_hash
from .index_store import DocumentStore
from .pg_vector_store import PgVectorStore

_lock = threading.Lock()
_pg_stores: dict[str, PgVectorStore] = {}
_mem_stores: dict[str, DocumentStore] = {}
_clients: dict[str, Any] = {}
_services: dict[str, MatchingService] = {}
_stateless: MatchingService | None = None

logger = logging.getLogger("app.recommend")

# 4 Freelance-oriented sections tuned for Frevia marketplace
FREELANCE_SECTION_WEIGHTS: dict[str, float] = {
    "skills": 0.40,
    "experience_projects": 0.30,
    "role_domain": 0.25,
    "credentials": 0.05,
}


def get_stateless_service() -> MatchingService:
    """Pure formula MatchingService (no embedder/DB) for Stage 2 hybrid scoring."""
    global _stateless
    with _lock:
        if _stateless is None:
            _stateless = MatchingService(None, None, config=load_config())
        return _stateless


def get_pg_store(settings) -> PgVectorStore | None:
    db_url = getattr(settings, "database_url", None)
    if not db_url:
        return None
    with _lock:
        store = _pg_stores.get(db_url)
        if store is None:
            store = PgVectorStore(db_url, embed_dim=getattr(settings, "embed_dim", 1024))
            _pg_stores[db_url] = store
        return store


def get_store(settings) -> DocumentStore:
    """In-memory / file fallback store used only when DATABASE_URL is unset."""
    key = getattr(settings, "chroma_path", None) or "__memory__"
    with _lock:
        store = _mem_stores.get(key)
        if store is None:
            path = f"{settings.chroma_path}.documents.jsonl" if getattr(settings, "chroma_path", None) else None
            store = DocumentStore(path)
            _mem_stores[key] = store
        return store


def get_client(settings):
    """Legacy ephemeral fallback client used only by offline tests when DATABASE_URL is unset."""
    from cvjd.storage import chroma as chroma_mod

    key = getattr(settings, "chroma_path", None) or "__memory__"
    with _lock:
        client = _clients.get(key)
        if client is None:
            client = chroma_mod.build_client(getattr(settings, "chroma_path", None))
            chroma_mod.ensure_collections(client)
            _clients[key] = client
        return client


def get_service(settings) -> MatchingService:
    """Legacy fallback MatchingService used only when DATABASE_URL is unset."""
    from .embeddings import get_embedder

    key = getattr(settings, "chroma_path", None) or "__memory__"
    with _lock:
        service = _services.get(key)
        if service is None:
            embedder = get_embedder(settings.embed_model, settings.embed_device)
            service = MatchingService(
                get_client(settings),
                embedder,
                embed_model=settings.embed_model,
                config=load_config(),
            )
            _services[key] = service
        return service


def reset_cache() -> None:
    global _stateless
    with _lock:
        _pg_stores.clear()
        _mem_stores.clear()
        _clients.clear()
        _services.clear()
        _stateless = None


def _join_skill_names(items: Any) -> str:
    if not isinstance(items, Sequence) or isinstance(items, str):
        return ""
    out: list[str] = []
    for item in items:
        if isinstance(item, Mapping):
            name = str(item.get("name") or "").strip()
            if name:
                out.append(name)
        elif str(item or "").strip():
            out.append(str(item).strip())
    return ", ".join(out)


def _format_experience_projects(payload: Mapping[str, Any], doc_type: str) -> str:
    parts: list[str] = []
    if doc_type == "cv":
        for exp in payload.get("experience") or ():
            if not isinstance(exp, Mapping):
                continue
            head = " - ".join(
                str(v).strip() for v in (exp.get("title"), exp.get("company")) if str(v or "").strip()
            )
            desc = str(exp.get("description") or "").strip()
            line = ": ".join(p for p in (head, desc) if p)
            if line:
                parts.append(line)
        for proj in payload.get("projects") or ():
            if not isinstance(proj, Mapping):
                continue
            title = str(proj.get("name") or proj.get("title") or "").strip()
            techs = _join_skill_names(proj.get("technologies"))
            desc = str(proj.get("description") or "").strip()
            head = " — ".join(p for p in (title, techs) if p)
            line = ": ".join(p for p in (head, desc) if p)
            if line:
                parts.append(line)
        for legacy in payload.get("legacy_experience") or ():
            text = str(legacy or "").strip()
            if text:
                parts.append(text)
    else:
        resps = payload.get("responsibilities")
        if isinstance(resps, Sequence) and not isinstance(resps, str):
            parts.extend(str(r).strip() for r in resps if str(r or "").strip())
        desc = str(payload.get("summary") or payload.get("description") or "").strip()
        if desc:
            parts.append(desc)
    return "\n".join(parts).strip()


def _format_credentials(payload: Mapping[str, Any]) -> str:
    parts: list[str] = []
    langs = _join_skill_names(payload.get("languages"))
    if langs:
        parts.append(f"Languages: {langs}")
    certs = _join_skill_names(payload.get("certifications"))
    if certs:
        parts.append(f"Certifications: {certs}")
    for edu in payload.get("education") or ():
        if isinstance(edu, Mapping):
            line = ", ".join(
                str(v).strip() for v in (edu.get("degree"), edu.get("school")) if str(v or "").strip()
            )
            if line:
                parts.append(line)
        elif str(edu or "").strip():
            parts.append(str(edu).strip())
    return "\n".join(parts).strip()


def _compose_document_sections(doc_id: str, doc_type: str, payload: Mapping[str, Any]) -> tuple[str, dict[str, str]]:
    """Build combined document text and 4 Freelance-oriented sections for BGE-M3 embedding."""
    sections: dict[str, str] = {}

    # 1. skills
    if doc_type == "cv":
        skills_text = _join_skill_names(payload.get("skills"))
    else:
        req = _join_skill_names(payload.get("required_skills") or payload.get("skills"))
        opt = _join_skill_names(payload.get("optional_skills"))
        skills_text = ", ".join(p for p in (req, opt) if p)
    if skills_text:
        sections["skills"] = skills_text

    # 2. experience_projects (CV: experience + portfolio projects <-> JD: responsibilities + description)
    exp_proj = _format_experience_projects(payload, doc_type)
    if exp_proj:
        sections["experience_projects"] = exp_proj

    # 3. role_domain (title + jobCategories + summary/bio)
    categories = _join_skill_names(payload.get("categories"))
    role_parts = [
        str(payload.get("title") or "").strip(),
        f"Categories: {categories}" if categories else "",
        str(payload.get("summary") or payload.get("description") or "").strip()[:600],
    ]
    role_domain = "\n".join(p for p in role_parts if p).strip()
    if role_domain:
        sections["role_domain"] = role_domain

    # 4. credentials (languages + certifications + education; lightweight bonus only)
    credentials = _format_credentials(payload)
    if credentials:
        sections["credentials"] = credentials

    combined = "\n".join(f"{k}: {v}" for k, v in sections.items()).strip()
    return combined or doc_id, sections


def _weighted_section_semantic(section_scores: Mapping[str, float], fallback_semantic: float) -> float:
    """Blend section-level similarities using FREELANCE_SECTION_WEIGHTS without penalizing missing credentials."""
    if not section_scores:
        return fallback_semantic
    total_w = 0.0
    weighted = 0.0
    for sec_name, score in section_scores.items():
        w = FREELANCE_SECTION_WEIGHTS.get(sec_name, 0.0)
        if w > 0.0:
            weighted += w * float(score)
            total_w += w
    if total_w <= 0.0:
        return fallback_semantic
    sec_avg = weighted / total_w
    # Blend 60% section-aware + 40% full-doc HNSW cosine for stability
    return round(min(1.0, max(0.0, 0.6 * sec_avg + 0.4 * fallback_semantic)), 4)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def existing_ready_document(
    settings, doc_type: str, doc_id: str, version: int, content_hash: str | None = None
) -> bool:
    """Check whether `(doc_type, doc_id, version)` is already READY in pgvector (or legacy fallback)."""
    pg_store = get_pg_store(settings)
    if pg_store is not None:
        try:
            return pg_store.has_ready_document(doc_type, doc_id, version, content_hash=content_hash)
        except Exception as exc:
            logger.warning(
                "failed to check existing pgvector doc %s:%s v%d (%s: %s)",
                doc_type, doc_id, version, type(exc).__name__, exc,
            )
            return False
    try:
        from cvjd.storage import chroma as chroma_mod

        records = chroma_mod.get_document(get_client(settings), doc_type, doc_id, version=version)
        if not records or any((rec.get("metadata") or {}).get("status") != "READY" for rec in records):
            return False
        return get_store(settings).get(doc_id) is not None
    except Exception:
        return False


def _record(document: Mapping[str, Any]) -> dict[str, Any] | None:
    data = dict(document)
    doc_id = str(data.pop("id", None) or data.pop("doc_id", None) or "").strip()
    if not doc_id:
        return None
    doc_type = str(data.pop("type", None) or data.pop("doc_type", None) or "cv")
    record: dict[str, Any] = {
        "id": doc_id,
        "type": doc_type if doc_type in ("cv", "jd") else "cv",
        "payload": data,
    }
    owner_id = data.pop("owner_id", None)
    visibility = data.pop("visibility", None)
    version = data.pop("version", None)
    if owner_id is not None:
        record["owner_id"] = str(owner_id)
    if visibility is not None:
        record["visibility"] = str(visibility)
    if version is not None:
        record["version"] = int(version)
    return record


def index(documents: Sequence[Mapping[str, Any]], settings, version: int = 1) -> dict[str, Any]:
    """Embed documents with BGE-M3 and upsert into PostgreSQL `ai.document_embeddings`."""
    from .embeddings import embed_texts

    records = [record for record in (_record(d) for d in documents) if record]
    if not records:
        return {"indexed": 0, "skipped": 0, "stats": {}}

    pg_store = get_pg_store(settings)
    if pg_store is None:
        docs = [
            document_from_payload(record["id"], record["type"], record["payload"])
            for record in records
        ]
        meta = {
            record["id"]: {
                "owner_id": record.get("owner_id"),
                "visibility": record.get("visibility"),
            }
            for record in records
            if record.get("owner_id") or record.get("visibility")
        }
        stats = get_service(settings).index(docs, version=version, meta=meta)
        stored = get_store(settings).upsert(records)
        return {"indexed": stored, "skipped": 0, "stats": stats}

    # Batch embed all combined document texts + section texts
    texts_to_embed: list[str] = []
    doc_spans: list[tuple[dict[str, Any], str, int, list[tuple[str, int]]]] = []
    skipped = 0

    for rec in records:
        rec_version = int(rec.get("version") or version)
        digest = canonical_hash(rec["payload"])
        if getattr(settings, "skip_reembed", True) and pg_store.has_ready_document(
            rec["type"],
            rec["id"],
            rec_version,
            content_hash=digest,
            embed_model=settings.embed_model,
        ):
            skipped += 1
            continue
        combined, sections = _compose_document_sections(rec["id"], rec["type"], rec["payload"])
        main_idx = len(texts_to_embed)
        texts_to_embed.append(combined)
        sec_indices: list[tuple[str, int]] = []
        for sec_name, sec_text in sections.items():
            sec_indices.append((sec_name, len(texts_to_embed)))
            texts_to_embed.append(sec_text)
        doc_spans.append((rec, digest, main_idx, sec_indices))

    if not doc_spans:
        return {"indexed": 0, "skipped": skipped, "stats": {"backend": "pgvector"}}

    vectors = embed_texts(texts_to_embed, settings)
    indexed = 0
    for rec, digest, main_idx, sec_indices in doc_spans:
        rec_version = int(rec.get("version") or version)
        section_vecs = {name: vectors[idx] for name, idx in sec_indices}
        updated = pg_store.upsert_document(
            doc_type=rec["type"],
            doc_id=rec["id"],
            embedding=vectors[main_idx],
            payload=rec["payload"],
            version=rec_version,
            embed_model=settings.embed_model,
            content_hash=digest,
            owner_id=rec.get("owner_id"),
            visibility=rec.get("visibility", "public"),
            title=rec["payload"].get("title"),
            section_embeddings=section_vecs,
        )
        if updated:
            indexed += 1

    return {
        "indexed": indexed,
        "skipped": skipped,
        "stats": {"backend": "pgvector", "model": settings.embed_model},
    }


def delete(documents: Sequence[Mapping[str, Any]], settings) -> dict[str, Any]:
    """Delete embeddings from PostgreSQL `ai.document_embeddings`."""
    records = [record for record in (_record(d) for d in documents) if record]
    if not records:
        return {"deleted": 0, "stats": {}}

    pg_store = get_pg_store(settings)
    if pg_store is not None:
        deleted = pg_store.delete_documents((r["type"], r["id"]) for r in records)
        return {"deleted": deleted, "stats": {"backend": "pgvector"}}

    service = get_service(settings)
    vectors = sum(service.delete(r["id"], r["type"]) for r in records)
    stored = get_store(settings).delete(r["id"] for r in records)
    return {"deleted": stored, "stats": {"vectors": vectors}}


def recommend(
    query: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]] | None,
    direction: str,
    top_k: int,
    keyword_scores: Mapping[str, float] | None,
    keyword_alpha: float | None,
    settings,
    pool_size: int | None = None,
    owner_id: str | None = None,
    visibilities: Sequence[str] | None = None,
    requester_user_id: int | None = None,
    exclude_entity_ids: Sequence[int] | None = None,
    job_id_for_proposal_filter: int | None = None,
    require_kyc: bool = True,
    exclude_busy_freelancers: bool = True,
    apply_cold_start_boost: bool = True,
    llm_client=None,
    explain: bool = False,
    explain_top_n: int = 3,
) -> list[dict[str, Any]]:
    target_type = "cv" if direction == "jd2cv" else "jd"
    if candidates:
        items = _rank_payloads(
            query, candidates, target_type, top_k, keyword_scores, keyword_alpha, settings
        )
        payload_by_id = {
            str(c["id"]): dict(c) for c in candidates if c.get("id") is not None
        }
    else:
        items, payload_by_id = _retrieve_and_rank_pg(
            query=query,
            target_type=target_type,
            top_k=top_k,
            keyword_scores=keyword_scores,
            keyword_alpha=keyword_alpha,
            settings=settings,
            pool_size=pool_size,
            requester_user_id=requester_user_id,
            exclude_owner_id=owner_id,
            visibilities=visibilities,
            exclude_entity_ids=exclude_entity_ids,
            job_id_for_proposal_filter=job_id_for_proposal_filter,
            require_kyc=require_kyc,
            exclude_busy_freelancers=exclude_busy_freelancers,
            apply_cold_start_boost=apply_cold_start_boost,
        )
    if explain and llm_client is not None and explain_top_n > 0:
        _attach_explanations(
            items, query, payload_by_id, direction, llm_client, settings, explain_top_n
        )
    return items


def _rank_payloads(
    query: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    target_type: str,
    top_k: int,
    keyword_scores: Mapping[str, float] | None,
    keyword_alpha: float | None,
    settings,
) -> list[dict[str, Any]]:
    semantic_scores = {
        str(c["id"]): float(c["semantic"])
        for c in candidates
        if c.get("id") is not None and c.get("semantic") is not None
    }
    recommendations = get_stateless_service().rank_structured(
        query,
        target_type,
        candidates,
        semantic_scores=semantic_scores or None,
        top_k=top_k,
        keyword_scores=keyword_scores,
        keyword_alpha=keyword_alpha,
    )
    return _to_items(recommendations)


def _retrieve_and_rank_pg(
    *,
    query: Mapping[str, Any],
    target_type: str,
    top_k: int,
    keyword_scores: Mapping[str, float] | None,
    keyword_alpha: float | None,
    settings,
    pool_size: int | None,
    requester_user_id: int | None,
    exclude_owner_id: str | None,
    visibilities: Sequence[str] | None,
    exclude_entity_ids: Sequence[int] | None,
    job_id_for_proposal_filter: int | None,
    require_kyc: bool,
    exclude_busy_freelancers: bool,
    apply_cold_start_boost: bool,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    from .embeddings import embed_texts

    pg_store = get_pg_store(settings)
    if pg_store is None:
        from cvjd.storage import chroma as chroma_mod

        service = get_service(settings)
        store = get_store(settings)
        query_type = "jd" if target_type == "cv" else "cv"
        query_doc = document_from_payload(
            str(query.get("id") or query.get("doc_id") or "query"), query_type, query
        )
        where = chroma_mod.access_where(exclude_owner_id, visibilities or ("public",))
        results = service.retriever.retrieve(
            query_doc,
            target_type,
            pool_size=pool_size or settings.recommend_pool_size,
            top_k=0,
            where=dict(where) if where is not None else None,
        )
        semantic_scores = {r.doc_id: r.semantic for r in results}
        section_components = {r.doc_id: r.components for r in results}
        payloads = []
        for r in results:
            rec = store.get(r.doc_id)
            if rec is not None:
                payloads.append({"id": r.doc_id, **rec["payload"]})
        payload_by_id = {str(p["id"]): p for p in payloads}
        recommendations = service.rank_structured(
            query,
            target_type,
            payloads,
            semantic_scores=semantic_scores,
            section_components=section_components,
            top_k=top_k,
            keyword_scores=keyword_scores,
            keyword_alpha=keyword_alpha,
        )
        return _to_items(recommendations), payload_by_id

    query_type = "jd" if target_type == "cv" else "cv"
    query_id = str(query.get("id") or query.get("doc_id") or "query")

    # Fast-path: reuse pre-computed BGE-M3 vectors from ai.document_embeddings (~15ms vs ~2-3s CPU)
    stored_vecs = (
        pg_store.get_document_vectors(query_type, query_id)
        if query_id != "query"
        else None
    )
    if stored_vecs is not None:
        query_vec, query_sec_vecs = stored_vecs
    else:
        combined, query_sections = _compose_document_sections(query_id, query_type, query)
        texts = [combined] + list(query_sections.values())
        vecs = embed_texts(texts, settings)
        query_vec = vecs[0]
        query_sec_vecs = dict(zip(query_sections.keys(), vecs[1:]))

    hits = pg_store.search_candidates(
        target_type=target_type,
        query_embedding=query_vec,
        pool_size=pool_size or settings.recommend_pool_size,
        requester_user_id=requester_user_id,
        exclude_owner_id=exclude_owner_id,
        exclude_entity_ids=exclude_entity_ids,
        job_id_for_proposal_filter=job_id_for_proposal_filter,
        require_kyc=require_kyc,
        exclude_busy_freelancers=exclude_busy_freelancers,
    )
    if not hits:
        return [], {}

    semantic_scores: dict[str, float] = {}
    section_components: dict[str, dict[str, float]] = {}
    payloads: list[dict[str, Any]] = []

    for hit in hits:
        sec_scores: dict[str, float] = {}
        for sec_name, q_vec in query_sec_vecs.items():
            c_vec = hit.section_embeddings.get(sec_name)
            if c_vec:
                sec_scores[sec_name] = round(_cosine(q_vec, c_vec), 4)
        semantic_scores[hit.doc_id] = _weighted_section_semantic(sec_scores, hit.semantic)
        section_components[hit.doc_id] = sec_scores
        payloads.append({"id": hit.doc_id, **hit.payload})

    payload_by_id = {str(p["id"]): p for p in payloads}
    recommendations = get_stateless_service().rank_structured(
        query,
        target_type,
        payloads,
        semantic_scores=semantic_scores,
        section_components=section_components,
        top_k=top_k,
        keyword_scores=keyword_scores,
        keyword_alpha=keyword_alpha,
    )
    min_score = float(getattr(settings, "recommend_min_score", 0.25) or 0.0)
    filtered = [
        item for item in _to_items(recommendations) if float(item.get("score") or 0.0) >= min_score
    ]
    return filtered[:top_k], payload_by_id


def _attach_explanations(
    items: list[dict[str, Any]],
    query: Mapping[str, Any],
    payload_by_id: Mapping[str, dict[str, Any]],
    direction: str,
    llm_client,
    settings,
    top_n: int,
) -> None:
    for item in items[:top_n]:
        candidate = payload_by_id.get(str(item["id"]))
        if candidate is None:
            item["explanation"] = None
            continue
        if direction == "jd2cv":
            job, cv = query, candidate
        else:
            job, cv = candidate, query
        exp = explain_mod.explain_with_llm(
            llm_client, settings, dict(job), dict(cv), item
        )
        exp.pop("prompt_tokens", None)
        exp.pop("completion_tokens", None)
        item["explanation"] = exp


def _to_items(recommendations) -> list[dict[str, Any]]:
    return [
        {
            "id": r.doc_id,
            "score": r.score,
            "components": {
                "semantic": r.semantic,
                "skills": r.skills,
                "experience": r.experience,
                "budget": r.budget,
                "preferences": r.preferences,
                "keyword": r.keyword,
            },
            "section_components": dict(r.section_components),
        }
        for r in recommendations
    ]


__all__ = [
    "delete",
    "existing_ready_document",
    "get_client",
    "get_pg_store",
    "get_service",
    "get_stateless_service",
    "get_store",
    "index",
    "recommend",
    "reset_cache",
]
