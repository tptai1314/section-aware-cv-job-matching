"""Canonicalize extracted CV skill names directly against PostgreSQL `public."Skill"`.

Single Source of Truth: reads active skills (`deletedAt IS NULL`) straight from the
shared Frevia `public."Skill"` table (no static `skills_taxonomy.json` dependency).

Two-tier pipeline (preserves verbatim Vietnamese `evidence`):
1. Tier 1 (deterministic, <0.1ms):
   - Exact & collapsed punctuation/whitespace lookup over `Skill.name`, `Skill.slug`,
     and any `- Aliases: ...` present in `Skill.description`
   - Common tech abbreviations & curated Vietnamese aliases resolved strictly against
     rows currently active in `public."Skill"`
2. Tier 2 (cross-lingual semantic fallback via BGE-M3):
   - Lazily embeds & caches active `public."Skill"` rows (auto-rebuilds only when
     the DB skill list fingerprint changes)
   - Maps remaining Vietnamese/free-form skill phrases whose cosine similarity
     passes threshold, with sensitive-token conflict guards (Java vs JavaScript,
     React vs React Native, C vs C++/C#, Next vs Nest, etc.).
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .db import connect

logger = logging.getLogger("app.skill_canonicalizer")

_CATALOG_TTL_S = 60.0

_lock = threading.Lock()
_catalog_cache: dict[str, tuple[float, _CatalogIndex]] = {}
_emb_cache: dict[tuple[str, str, str], tuple[np.ndarray, list[str]]] = {}


@dataclass(frozen=True)
class CatalogSkill:
    id: int
    name: str
    slug: str
    description: str | None = None


@dataclass(frozen=True)
class _CatalogIndex:
    skills: tuple[CatalogSkill, ...]
    fingerprint: str
    exact_map: dict[str, str]
    collapsed_map: dict[str, str]


# Common tech abbreviations & Vietnamese phrases -> collapsed target lookup keys.
# Resolved strictly against active rows in `public."Skill"` (never invents non-DB skills).
_ALIAS_TARGET_KEYS: dict[str, tuple[str, ...]] = {
    "js": ("javascript",),
    "ts": ("typescript",),
    "reactjs": ("react",),
    "nodejs": ("nodejs", "node"),
    "postgres": ("postgresql",),
    "postgresdb": ("postgresql",),
    "mongo": ("mongodb",),
    "nextjs": ("nextjs",),
    "vuejs": ("vuejs", "vue"),
    "angularjs": ("angular",),
    "expressjs": ("express", "expressjs"),
    "dotnet": ("net", "dotnet"),
    "csharp": ("c#",),
    "cpp": ("c++",),
    # Design & Creative
    "thietkedohoa": ("graphicdesign",),
    "dohoa": ("graphicdesign",),
    "thietkeuiux": ("uxdesign", "uiuxdesign"),
    "thietkegiaodien": ("uxdesign", "uidesign"),
    "thietketrainghiemnguoidung": ("uxdesign",),
    "thietkelogo": ("logodesign",),
    "nhandienthuonghieu": ("brandingidentity",),
    "thietkethuonghieu": ("brandingidentity",),
    "thietkebanner": ("banneradsdesign",),
    "veminhhoa": ("digitalpaintingillustration",),
    "chinhsuavideo": ("videoediting", "videoeditingproduction"),
    "dungphim": ("videoediting", "videoeditingproduction"),
    "bientapvideo": ("videoediting", "videoeditingproduction"),
    "chinhsuaamthanh": ("audioediting",),
    "thietke3d": ("3dmodeling", "3dmodelingrendering"),
    "dunghinh3d": ("3dmodeling", "3dmodelingrendering"),
    "chinhsuaanh": ("photoshop", "adobephotoshop"),
    # Accounting, Finance & Legal (Vietnam)
    "ketoan": ("financialaccounting",),
    "ketoantaichinh": ("financialaccounting",),
    "ketoantonghop": ("financialaccounting",),
    "ketoanquantri": ("managerialaccounting",),
    "ketoanchiphi": ("managerialaccounting",),
    "ketoanthue": ("taxaccounting", "taxaccountingvietnamesetaxlaws"),
    "khaibaothue": ("taxaccounting", "taxaccountingvietnamesetaxlaws"),
    "quyettoanthue": ("taxaccounting", "taxaccountingvietnamesetaxlaws"),
    "thuethunhapcanhan": ("personalincometax",),
    "thuetncn": ("personalincometax",),
    "thuegiatrigiatang": ("vatcompliance",),
    "thuegtgt": ("vatcompliance",),
    "hoadondientu": ("vatcompliance",),
    "kiemtoan": ("auditinginternalaudit",),
    "kiemtoannoibo": ("auditinginternalaudit",),
    "chuanmucketoanvietnam": ("vasstandards",),
    "ketoantaisancodinh": ("fixedassetsmanagement",),
    "phanmemmisa": ("misaaccounting",),
    "misa": ("misaaccounting",),
    "ketoanmisa": ("misaaccounting",),
    "phanmembravo": ("bravoaccounting",),
    "ketoanfast": ("fastaccounting",),
    "soanthaohopdong": ("contractdraftingreview",),
    "rasoathopdong": ("contractdraftingreview",),
    "tuvanphaply": ("contractdraftingreview",),
    "hopdonglaodong": ("laborcontracts",),
    "baohiemxahoi": ("socialinsurancebhxh",),
    "bhxh": ("socialinsurancebhxh",),
    "bhyt": ("socialinsurancebhxh",),
    "baohothuonghieu": ("trademarkregistration",),
    "dangkybanquyen": ("copyrightregistration",),
    # Marketing & Content
    "tiepthiso": ("digitalmarketing", "digitalmarketingstrategy"),
    "tiepthikythuatso": ("digitalmarketing", "digitalmarketingstrategy"),
    "quangcaofacebook": ("facebookads",),
    "chayquangcaofacebook": ("facebookads",),
    "quangcaogoogle": ("googleads",),
    "chayquangcaogoogle": ("googleads",),
    "quangcaotiktok": ("tiktokmarketing",),
    "tiepthimangxahoi": ("socialmediamarketing",),
    "quantrifanpage": ("socialmediamanagement",),
    "chamsocfanpage": ("socialmediamanagement",),
    "toiuuhoacongcutimkiem": ("seo",),
    "toiuuseo": ("seo",),
    "vietbaichuanseo": ("seocontentwriting",),
    "vietcontent": ("contentwriting",),
    "vietnoidung": ("contentwriting",),
    "sangtaonoidung": ("contentwriting",),
    "vietquangcao": ("copywriting",),
    "tiepthinoidung": ("contentmarketing",),
    "tiepthilienket": ("affiliatemarketing",),
    "tiepthiquaemail": ("emailmarketing",),
    "tochucsukien": ("eventmarketing",),
    "nghiencuutukhoa": ("keywordresearch",),
    # Translation & Writing
    "biendich": ("translationenvi", "englishvietnamesetranslation"),
    "phiendich": ("translationenvi", "englishvietnamesetranslation"),
    "dichthuat": ("translationenvi", "englishvietnamesetranslation"),
    "dichthuatanhviet": ("translationenvi", "englishvietnamesetranslation"),
    "dichthuattienganh": ("translationenvi", "englishvietnamesetranslation"),
    "dichthuattiengnhat": ("japanesetranslation",),
    "dichthuattienghan": ("koreantranslation",),
    "dichthuattiengtrung": ("chinesetranslation",),
    "dichthuattiengphap": ("frenchtranslation",),
    "dichthuattiengduc": ("germantranslation",),
    "dichthuatphaply": ("legaltranslation",),
    "dichthuatcongchung": ("legaltranslation",),
    "lamphude": ("transcriptionsubtitling",),
    # Management, Business, HR & Operations
    "quanlyduan": ("projectmanagementgeneral", "projectmanagement"),
    "quantriduan": ("projectmanagementgeneral", "projectmanagement"),
    "quanlysanpham": ("productmanagement",),
    "phantichnghiepvu": ("businessanalysis", "bapm"),
    "phantichkinhdoanh": ("businessanalysis", "bapm"),
    "phantichdulieu": ("dataanalytics",),
    "kysudulieu": ("dataengineering",),
    "lamsachdulieu": ("datacleansing",),
    "nhaplieu": ("dataentry",),
    "xulydulieu": ("dataentry",),
    "quantrinhansu": ("humanresourcesgeneral",),
    "quanlynhansu": ("humanresourcesgeneral",),
    "tuyendung": ("recruitmenttalentacquisition",),
    "tuyendungit": ("itrecruitmentheadhunting",),
    "tinhluong": ("payrolladministration",),
    "chamcongtinhluong": ("payrolladministration",),
    "hanhchinhvanphong": ("administrativesupport",),
    "trolyhanhchinh": ("administrativesupport",),
    "chamsockhachhang": ("customersupport",),
    "hotrokhachhang": ("customersupport",),
    "banhangb2b": ("b2bsales",),
    "kinhdoanhb2b": ("b2bsales",),
    "banhangb2c": ("b2csales",),
    "quanlychuoicungung": ("supplychainlogistics",),
    "haucan": ("supplychainlogistics",),
    # Office & Tech
    "tinhocvanphong": ("microsoftoffice",),
    "soanthaovanban": ("microsoftword",),
    "kiemthuphanmem": ("manualtesting",),
    "kiemthuthucong": ("manualtesting",),
    "kiemthutudong": ("automationtesting",),
    "kiemthuapi": ("apitesting",),
    "cautrucdulieuvagiaithuat": ("datastructuresalgorithms",),
    "toiuucosodulieu": ("databaseoptimization",),
    "cosodulieu": ("database",),
}

# Pairs that must never be cross-mapped semantically in Tier 2
_CONFLICT_GROUPS: tuple[tuple[set[str], set[str]], ...] = (
    ({"java"}, {"javascript", "js"}),
    ({"c"}, {"c++", "cpp", "c#", "csharp", "objective-c"}),
    ({"c++", "cpp"}, {"c#", "csharp"}),
    ({"react", "reactjs"}, {"react native", "reactnative"}),
    ({"next", "nextjs", "next.js"}, {"nest", "nestjs", "nest.js"}),
    ({"mysql"}, {"postgresql", "postgres", "mssql", "mongodb"}),
    ({"postgresql", "postgres"}, {"mysql", "mssql", "mongodb"}),
    ({"ios", "swift"}, {"android", "kotlin"}),
    ({"vue", "vuejs"}, {"nuxt", "nuxtjs"}),
)

_PARENS_RE = re.compile(r"\([^)]*\)")
_SEP_RE = re.compile(r"[._\-/\\&]+")
_NON_WORD_RE = re.compile(r"[^\w+#]+", re.UNICODE)


def _collapse_key(value: str) -> str:
    """Accent-, punctuation-, and whitespace-collapsed lookup key (keeps C#/C++ intact)."""
    s = unicodedata.normalize("NFD", str(value).lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "d")
    s = unicodedata.normalize("NFKC", s).strip()
    s = _PARENS_RE.sub(" ", s)
    s = _SEP_RE.sub(" ", s)
    s = re.sub(r"\s+", "", s)
    return s


def _token_set(text: str) -> set[str]:
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = norm.replace("react native", "reactnative")
    norm = norm.replace("objective-c", "objective-c")
    return {p for p in _NON_WORD_RE.split(norm) if p}


def _has_token_conflict(raw_name: str, canonical: str) -> bool:
    raw_low = unicodedata.normalize("NFKC", raw_name).lower().strip()
    can_low = unicodedata.normalize("NFKC", canonical).lower().strip()
    if raw_low == can_low:
        return False
    raw_toks = _token_set(raw_low)
    can_toks = _token_set(can_low)
    for group_a, group_b in _CONFLICT_GROUPS:
        a_in_raw = bool(raw_toks & group_a) or any(g in raw_low for g in group_a if " " in g)
        b_in_raw = bool(raw_toks & group_b) or any(g in raw_low for g in group_b if " " in g)
        a_in_can = bool(can_toks & group_a) or any(g in can_low for g in group_a if " " in g)
        b_in_can = bool(can_toks & group_b) or any(g in can_low for g in group_b if " " in g)
        if (a_in_raw and b_in_can and not b_in_raw) or (b_in_raw and a_in_can and not a_in_raw):
            return True
    return False


def _extract_description_aliases(description: str | None) -> list[str]:
    if not description:
        return []
    idx = description.find("Aliases:")
    if idx == -1:
        return []
    return [part.strip() for part in description[idx + len("Aliases:") :].split(",") if part.strip()]


def _build_index(rows: Sequence[CatalogSkill]) -> _CatalogIndex:
    skills = tuple(rows)
    h = hashlib.sha256()
    exact_map: dict[str, str] = {}
    collapsed_map: dict[str, str] = {}

    # Pass 1: canonical names and slugs always take precedence
    for s in skills:
        h.update(f"{s.id}|{s.name}|{s.slug}|{s.description or ''}\n".encode("utf-8"))
        low_name = unicodedata.normalize("NFC", s.name).strip().lower()
        low_slug = unicodedata.normalize("NFC", s.slug).strip().lower()
        if low_name and low_name not in exact_map:
            exact_map[low_name] = s.name
        if low_slug and low_slug not in exact_map:
            exact_map[low_slug] = s.name
        for candidate in (s.name, s.slug):
            k = _collapse_key(candidate)
            if k and k not in collapsed_map:
                collapsed_map[k] = s.name

    # Pass 2: aliases stored in `Skill.description` (`- Aliases: ...`)
    for s in skills:
        for alias in _extract_description_aliases(s.description):
            low_alias = unicodedata.normalize("NFC", alias).strip().lower()
            if low_alias and low_alias not in exact_map:
                exact_map[low_alias] = s.name
            k = _collapse_key(alias)
            if k and k not in collapsed_map:
                collapsed_map[k] = s.name

    return _CatalogIndex(
        skills=skills,
        fingerprint=h.hexdigest()[:16],
        exact_map=exact_map,
        collapsed_map=collapsed_map,
    )


def _coerce_catalog_skills(raw_skills: Sequence[CatalogSkill | Mapping[str, Any]]) -> list[CatalogSkill]:
    out: list[CatalogSkill] = []
    for idx, item in enumerate(raw_skills):
        if isinstance(item, CatalogSkill):
            out.append(item)
        elif isinstance(item, Mapping):
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            out.append(
                CatalogSkill(
                    id=int(item.get("id") or (idx + 1)),
                    name=name,
                    slug=str(item.get("slug") or name.lower()).strip(),
                    description=(str(item["description"]).strip() if item.get("description") else None),
                )
            )
    return out


def _load_db_catalog(database_url: str, ttl_s: float = _CATALOG_TTL_S) -> _CatalogIndex | None:
    now = time.monotonic()
    with _lock:
        cached = _catalog_cache.get(database_url)
        if cached is not None and (now - cached[0]) < ttl_s:
            return cached[1]

    try:
        with connect(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    'SELECT id, name, slug, description '
                    'FROM public."Skill" '
                    'WHERE "deletedAt" IS NULL '
                    'ORDER BY id ASC'
                )
                rows = cur.fetchall()
        skills = [
            CatalogSkill(
                id=int(r["id"]),
                name=str(r["name"]).strip(),
                slug=str(r["slug"]).strip(),
                description=str(r["description"]).strip() if r.get("description") else None,
            )
            for r in rows
            if r.get("name")
        ]
        index = _build_index(skills)
        with _lock:
            _catalog_cache[database_url] = (now, index)
        return index
    except Exception as exc:  # noqa: BLE001 — never fail CV parsing if DB skill query fails
        logger.warning(
            'Could not load skills from public."Skill" (%s: %s)',
            type(exc).__name__,
            exc,
        )
        with _lock:
            stale = _catalog_cache.get(database_url)
            return stale[1] if stale is not None else None


def _tier1_lookup(name: str, index: _CatalogIndex) -> str | None:
    clean = unicodedata.normalize("NFC", name).strip()
    if not clean:
        return None

    low = clean.lower()
    if low in index.exact_map:
        return index.exact_map[low]

    ckey = _collapse_key(clean)
    if not ckey:
        return None

    if ckey in index.collapsed_map:
        candidate = index.collapsed_map[ckey]
        if not _has_token_conflict(clean, candidate):
            return candidate

    for target_key in _ALIAS_TARGET_KEYS.get(ckey, ()):
        if target_key in index.collapsed_map:
            return index.collapsed_map[target_key]

    return None


def _get_catalog_matrix(
    index: _CatalogIndex,
    embed_fn: Callable[[list[str]], list[list[float]]],
    cache_key: tuple[str, str, str] | None,
) -> tuple[np.ndarray, list[str]]:
    if cache_key is not None:
        with _lock:
            cached = _emb_cache.get(cache_key)
            if cached is not None:
                return cached

    texts: list[str] = []
    canonicals: list[str] = []
    for s in index.skills:
        canonicals.append(s.name)
        aliases = _extract_description_aliases(s.description)[:3]
        texts.append(f"{s.name} ({', '.join(aliases)})" if aliases else s.name)

    vecs = np.asarray(embed_fn(texts), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-9, norms, 1.0)
    matrix = vecs / norms

    if cache_key is not None:
        with _lock:
            # Keep only latest fingerprint per (model_id, device)
            stale_keys = [
                k for k in _emb_cache if k[0] == cache_key[0] and k[1] == cache_key[1] and k[2] != cache_key[2]
            ]
            for k in stale_keys:
                _emb_cache.pop(k, None)
            _emb_cache[cache_key] = (matrix, canonicals)
    return matrix, canonicals


def _is_short_ascii_acronym(name: str) -> bool:
    s = name.strip()
    return s.isascii() and len(s) <= 3


def canonicalize_skills(
    skills: Sequence[dict[str, Any]],
    *,
    settings: Any = None,
    catalog_skills: Sequence[CatalogSkill | Mapping[str, Any]] | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[dict[str, Any]]:
    """Map extracted CV skill items to active names from PostgreSQL `public."Skill"`.

    Preserves `evidence`, `proficiency_level`, and `confidence` intact.
    """
    if not skills:
        return []

    out = [dict(s) for s in skills]

    if catalog_skills is not None:
        index = _build_index(_coerce_catalog_skills(catalog_skills))
    else:
        database_url = getattr(settings, "database_url", None) if settings is not None else None
        if not database_url:
            return out
        index = _load_db_catalog(database_url)
        if index is None or not index.skills:
            return out

    unresolved_indices: list[int] = []
    for idx, item in enumerate(out):
        raw_name = str(item.get("name") or "").strip()
        if not raw_name:
            continue
        mapped = _tier1_lookup(raw_name, index)
        if mapped:
            item["name"] = mapped
        else:
            unresolved_indices.append(idx)

    if not unresolved_indices:
        return out

    use_semantic = embed_fn is not None or bool(
        getattr(settings, "skill_semantic_canonicalize", False)
    )
    if not use_semantic:
        return out

    semantic_indices = [
        idx
        for idx in unresolved_indices
        if not _is_short_ascii_acronym(str(out[idx].get("name") or ""))
    ]
    if not semantic_indices:
        return out

    base_threshold = float(getattr(settings, "skill_semantic_threshold", 0.82) or 0.82)
    vi_threshold = max(0.75, base_threshold - 0.04)

    try:
        if embed_fn is not None:
            active_embed_fn = embed_fn
            cache_key = None
        else:
            from .embeddings import embed_texts

            active_embed_fn = lambda texts: embed_texts(texts, settings)
            cache_key = (
                str(getattr(settings, "embed_model", "BAAI/bge-m3")),
                str(getattr(settings, "embed_device", "cpu")),
                index.fingerprint,
            )

        matrix, canonicals = _get_catalog_matrix(index, active_embed_fn, cache_key)
        query_texts = [str(out[idx]["name"]).strip() for idx in semantic_indices]
        q_vecs = np.asarray(active_embed_fn(query_texts), dtype=np.float32)
        q_norms = np.linalg.norm(q_vecs, axis=1, keepdims=True)
        q_norms = np.where(q_norms > 1e-9, q_norms, 1.0)
        q_vecs = q_vecs / q_norms

        sim_matrix = q_vecs @ matrix.T
        for row_i, skill_idx in enumerate(semantic_indices):
            raw_name = query_texts[row_i]
            scores = sim_matrix[row_i]
            best_pos = int(np.argmax(scores))
            best_score = float(scores[best_pos])
            threshold = base_threshold if raw_name.isascii() else vi_threshold
            if best_score < threshold:
                continue
            candidate = canonicals[best_pos]
            if _has_token_conflict(raw_name, candidate):
                continue
            out[skill_idx]["name"] = candidate
    except Exception as exc:  # noqa: BLE001 — never fail CV parsing if embedder is unavailable
        logger.warning(
            "Semantic skill canonicalization skipped (%s: %s)",
            type(exc).__name__,
            exc,
        )

    return out


def reset_cache() -> None:
    """Clear in-memory DB catalog & embedding caches (for tests)."""
    with _lock:
        _catalog_cache.clear()
        _emb_cache.clear()
