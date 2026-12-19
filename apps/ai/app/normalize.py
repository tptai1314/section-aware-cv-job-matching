"""Chuẩn hoá kết quả LLM (spec mục 7): ngày, dedupe, giới hạn, kiểm tra evidence."""

from __future__ import annotations

import re
import unicodedata

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    "thang1": 1, "thang2": 2, "thang3": 3, "thang4": 4, "thang5": 5, "thang6": 6,
    "thang7": 7, "thang8": 8, "thang9": 9, "thang10": 10, "thang11": 11, "thang12": 12,
}

_DATE_FULL = re.compile(r"(?P<y>(?:19|20)\d{2})\s*-\s*(?P<m>\d{1,2})\b")
_DATE_IT = re.compile(r"\b(?P<y>(?:19|20)\d{2})\s*[/-]\s*(?P<m>\d{1,2})\b")
_DATE_VI_T = re.compile(r"\bt(?P<m>\d{1,2})\s*[/-]\s*(?P<y>(?:19|20)\d{2})\b")
_DATE_MONTH_YEAR = re.compile(r"\b(?P<m>\d{1,2})\s*[/-]\s*(?P<y>(?:19|20)\d{2})\b")
_DATE_VI_MONTH_SPACE = re.compile(r"\bthang\s*(?P<m>\d{1,2})\s*(?:[,/\-]|\s+nam)?\s*(?P<y>(?:19|20)\d{4}|(?:19|20)\d{2})\b")
_DATE_EN_WORD = re.compile(r"\b(?P<m>[A-Za-z]{3,9})[\.,]?\s+(?P<y>(?:19|20)\d{2})\b")
_DATE_YEAR = re.compile(r"(?<![0-9/-])(?:19|20)\d{2}\b")

_CURRENT_MARKERS = frozenset(
    {
        "present",
        "now",
        "current",
        "currently",
        "ongoing",
        "to present",
        "till now",
        "until now",
        "today",
        "hien tai",
        "hien nay",
        "nay",
        "dang lam",
        "den nay",
        "cho den nay",
        "toi nay",
    }
)

_PUNCT_RE = re.compile(r"[^\w+#]+", flags=re.UNICODE)


def _strip_accents(text: str) -> str:
    s = unicodedata.normalize("NFD", text.lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "d")
    return " ".join(s.split())


def normalize_date(value: str | None) -> str | None:
    """Chuẩn hoá ngày về YYYY-MM hoặc YYYY; không suy diễn => None."""
    if not value:
        return None
    s = (
        unicodedata.normalize("NFKC", value)
        .strip()
        .lower()
        .replace("tháng", "thang")
        .replace("năm", "nam")
        .replace(".", "/")
    )
    m = _DATE_FULL.search(s)
    if m:
        month = int(m.group("m"))
        return f"{m.group('y')}-{month:02d}" if 1 <= month <= 12 else None
    m = _DATE_IT.search(s)
    if m:
        month = int(m.group("m"))
        return f"{m.group('y')}-{month:02d}" if 1 <= month <= 12 else None
    m = _DATE_VI_T.search(s)
    if m:
        month = int(m.group("m"))
        return f"{m.group('y')}-{month:02d}" if 1 <= month <= 12 else None
    m = _DATE_MONTH_YEAR.search(s)
    if m:
        month = int(m.group("m"))
        return f"{m.group('y')}-{month:02d}" if 1 <= month <= 12 else None
    m = _DATE_VI_MONTH_SPACE.search(s)
    if m:
        month = int(m.group("m"))
        return f"{m.group('y')}-{month:02d}" if 1 <= month <= 12 else None
    m = _DATE_EN_WORD.search(s)
    if m:
        month = _MONTHS.get(m.group("m")[:3])
        if month:
            return f"{m.group('y')}-{month:02d}"
    m = _DATE_YEAR.search(s)
    if m:
        return m.group(0)
    return None


def is_current_marker(value: str | None) -> bool:
    if not value:
        return False
    return _strip_accents(value.strip()) in _CURRENT_MARKERS


def dedupe(items: list[dict], key_fn) -> list[dict]:
    seen: set[str] = set()
    result: list[dict] = []
    for item in items:
        key = key_fn(item)
        if key is None:
            result.append(item)
            continue
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def dedupe_skills(skills: list[dict]) -> list[dict]:
    """Deduplicate skills by lowercased name, merging higher proficiency/confidence when duplicates collapse."""
    by_key: dict[str, dict] = {}
    result: list[dict] = []
    for item in skills:
        key = (item.get("name") or "").strip().lower() or None
        if key is None:
            result.append(item)
            continue
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = item
            result.append(item)
            continue
        # Merge richer metadata when two aliases canonicalize to the same skill
        new_prof = item.get("proficiency_level")
        cur_prof = existing.get("proficiency_level")
        if new_prof is not None and (cur_prof is None or new_prof > cur_prof):
            existing["proficiency_level"] = new_prof
        new_conf = item.get("confidence")
        cur_conf = existing.get("confidence")
        if new_conf is not None and (cur_conf is None or new_conf > cur_conf):
            existing["confidence"] = new_conf
        if not existing.get("evidence") and item.get("evidence"):
            existing["evidence"] = item["evidence"]
    return result


def dedupe_technologies(techs: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for t in techs:
        key = t.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(t.strip())
    return result


def _norm_for_match(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).lower())


def _norm_tokens(text: str) -> list[str]:
    cleaned = _PUNCT_RE.sub(" ", unicodedata.normalize("NFKC", text).lower())
    return [tok for tok in cleaned.split() if tok]


def _evidence_grounded(
    needle_raw: str,
    body_compact: str,
    body_tokens_str: str,
    body_token_set: set[str],
) -> bool:
    """Punctuation- and Unicode-tolerant grounding check for EN / VI / bilingual CV quotes."""
    compact = _norm_for_match(needle_raw)
    if not compact:
        return False
    if compact in body_compact:
        return True

    tokens = _norm_tokens(needle_raw)
    if not tokens:
        return False
    phrase = " ".join(tokens)
    if f" {phrase} " in body_tokens_str:
        return True

    if len(tokens) >= 3:
        overlap = sum(1 for tok in tokens if tok in body_token_set) / len(tokens)
        return overlap >= 0.80
    return False


def check_evidence(skills: list[dict], cv_text: str, strict: bool) -> list[str]:
    """Kiểm chứng `evidence` (hoặc tên skill khi thiếu evidence) xuất hiện trong CV.

    - Chịu sai khác Unicode (NFC/NFKC) và dấu câu nhỏ (EN/VI/song ngữ) để không xoá oan skill thật.
    - Không cho skill bịa có `evidence=None` lọt qua khi `strict=True` (chỉ giữ nếu tên skill xuất hiện thật trong CV).
    """
    if not cv_text:
        return []
    body_compact = _norm_for_match(cv_text)
    body_tokens = _norm_tokens(cv_text)
    body_tokens_str = f" {' '.join(body_tokens)} "
    body_token_set = set(body_tokens)

    dropped: list[str] = []
    kept: list[dict] = []
    for sk in skills:
        ev = (sk.get("evidence") or "").strip()
        name = (sk.get("name") or "").strip()

        if ev:
            grounded = _evidence_grounded(ev, body_compact, body_tokens_str, body_token_set)
        elif name:
            # Missing evidence: only accept if the literal skill name appears in CV text
            grounded = _evidence_grounded(name, body_compact, body_tokens_str, body_token_set)
            if grounded:
                sk["evidence"] = name
        else:
            grounded = False

        if not grounded:
            if strict:
                dropped.append(name or "?")
                continue
            sk["confidence"] = float(
                min(sk.get("confidence") if sk.get("confidence") is not None else 2, 0.3)
            )
        kept.append(sk)
    if dropped:
        skills[:] = kept
    return dropped


def clamp(items: list[dict], limit: int, warnings: list[str], label: str) -> list[dict]:
    if len(items) > limit:
        warnings.append(f"LIMIT_{label.upper()}_TRIMMED")
        return items[:limit]
    return items