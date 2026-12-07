"""Pipeline xử lý một job: EXTRACTING → PARSING → EMBEDDING → FINALIZING.

Tái dùng đúng các khối đã có của AI service (thiết kế §5.2):
- `text.py`      — đọc file, magic bytes, trích xuất PDF/DOCX/OCR, làm sạch văn bản
- `routes.py`    — prompt LLM + `normalize_cv`/`normalize_job` (import TRỄN trong
                   `parse_payload` để tránh vòng phụ thuộc routes ↔ processing)
- `recommend.py` — `index()` nhúng + upsert Chroma (metadata `status=READY`) +
                   payload store cho hybrid ranking

Phân loại lỗi (thiết kế §6): lỗi *vĩnh viễn* (file hỏng, text rỗng...) -> FAILED
ngay; lỗi *tạm thời* (Ollama timeout, Chroma lock...) -> worker retry có backoff.
"""

from __future__ import annotations

import hashlib
import io
import logging
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .. import errors
from .. import recommend as recommend_mod
from .. import text as text_mod
from ..config import Settings
from . import store as store_mod
from .store import JobRecord

logger = logging.getLogger("app.processing")

# Mã lỗi coi là vĩnh viễn — retry không cứu được (thiết kế §6)
PERMANENT_CODES = {"CV_FILE_REQUIRED", "CV_FILE_INVALID", "CV_FILE_TOO_LARGE",
                   "CV_TEXT_EMPTY", "CV_ENCRYPTED", "CV_NOT_VALID"}

MIN_TEXT_CHARS = 50  # đồng bộ route analyze-cv


class JobError(Exception):
    """Lỗi đã phân loại; code khớp `errors.ApiError.detail` hoặc mã nội bộ."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class PermanentError(JobError):
    """Không retry — chuyển thẳng FAILED."""


class TransientError(JobError):
    """Có thể retry (mạng, model, lock...) — worker backoff rồi thử lại."""


@dataclass(frozen=True)
class Source:
    """Kết quả bước EXTRACTING."""

    text: str
    kind: str  # pdf | docx | doc | text
    label: str  # pdf_text | pdf_ocr | docx | doc | job_text | text
    pages: int = 0
    ocr_used: bool = False
    warnings: list[str] = field(default_factory=list)


def read_source(job: JobRecord, settings: Settings) -> Source:
    """Đọc nội dung job: file đã lưu (CV upload) hoặc text gửi thẳng (JD).

    File thiếu/không đọc được là lỗi vĩnh viễn (không thuộc loại sự cố tạm thời).
    """
    if job.source_kind == "text":
        label = "job_text" if job.document_type == "jd" else "text"
        return Source(text=job.text or "", kind="text", label=label)

    if not job.source_ref:
        raise PermanentError("SOURCE_MISSING", "job file nhưng thiếu source_ref")
    try:
        raw = Path(job.source_ref).read_bytes()
    except OSError as exc:
        raise PermanentError("SOURCE_MISSING", f"không đọc được file nguồn: {exc}") from exc

    kind = text_mod.classify(raw[:1024], settings.allow_legacy_doc)
    if kind == "docx":  # zip hợp lệ phải có word/document.xml (đồng bộ read_upload)
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise errors.cv_file_invalid()
        except errors.ApiError:
            raise
        except Exception as exc:  # zip hỏng / thiếu entry -> file không hợp lệ
            raise errors.cv_file_invalid() from exc

    with text_mod.temp_file(raw) as path:
        text, pages, ocr_used, warnings = text_mod.extract_text(path, kind, settings)
    label = "pdf_ocr" if (kind == "pdf" and ocr_used) else (
        "pdf_text" if kind == "pdf" else kind
    )
    return Source(text=text, kind=kind, label=label, pages=pages,
                  ocr_used=ocr_used, warnings=list(warnings))


def prepare_text(source: Source, settings: Settings, warnings: list[str]) -> str:
    """Làm sạch + gộp dòng ngắt quèn + giới hạn độ dài (đồng bộ route analyze-cv)."""
    cleaned = text_mod.merge_broken_lines(text_mod.clean_text(source.text))
    if len(cleaned) > settings.max_llm_chars:
        cleaned = cleaned[: settings.max_llm_chars]
        warnings.append("TRUNCATED")
    return cleaned


def parse_payload(
    job: JobRecord, cleaned: str, settings: Settings, llm, warnings: list[str]
) -> dict:
    """Gọi LLM trích xuất rồi chuẩn hoá payload (prompt + normalize dùng chung route)."""
    from .. import routes as routes_mod  # import trễ: routes phụ thuộc processing.store

    if job.document_type == "cv":
        # Mask PII (email, phone, CCCD, labeled address) before sending CV text to LLM
        safe_text = routes_mod.explain_mod.mask_pii(cleaned) or cleaned
        data = llm.chat(routes_mod.llm_mod.SYSTEM_PROMPT,
                        routes_mod._user_cv_prompt(settings, safe_text))
        normalized = routes_mod.normalize_cv(data, safe_text, settings, warnings)
        if getattr(job, "job_type", "index_doc") == "parse_cv":
            routes_mod.validate_cv_structure(data, normalized)
        return normalized
    data = llm.chat(routes_mod.llm_mod.SYSTEM_PROMPT,
                    routes_mod._user_job_prompt(settings, job.title, cleaned))
    return routes_mod.normalize_job(data, settings, warnings)


def build_record(job: JobRecord, payload: dict) -> dict:
    """Tài liệu cho `/internal/index`: id + type + payload + metadata truy cập."""
    record: dict = {"id": job.document_id, "type": job.document_type, **payload}
    if job.owner_id:
        record["owner_id"] = job.owner_id
    if job.visibility:
        record["visibility"] = job.visibility
    return record


def _from_api_error(exc: errors.ApiError) -> JobError:
    if exc.detail in PERMANENT_CODES:
        return PermanentError(exc.detail, exc.message)
    return TransientError(exc.detail, exc.message)


def _index_present(lookup, job: JobRecord, settings: Settings) -> bool:
    """Gọi `lookup(settings, doc_type, doc_id, version)` — lỗi thì coi như chưa có."""
    try:
        return bool(lookup(settings, job.document_type, job.document_id, job.version))
    except Exception as exc:  # noqa: BLE001 — moi loi khi doc index -> coi nhu chua co
        logger.warning(
            "không kiểm tra được index cũ của %s:%s v%d (%s: %s) — sẽ index lại",
            job.document_type, job.document_id, job.version, type(exc).__name__, exc,
        )
        return False


def run(
    job: JobRecord,
    store: store_mod.SqliteProcessingStore,
    settings: Settings,
    llm,
    *,
    index_fn=None,
    index_lookup=None,
) -> JobRecord:
    """Chạy hết một job đã claim (status PROCESSING); cập nhật store qua checkpoint.

    `index_fn(documents, settings, version=...)` mặc định là `recommend.index`
    (nhúng BGE-M3 + upsert Chroma + payload store) — inject được cho test.

    `index_lookup(settings, doc_type, doc_id, version)` trả True khi bản ghi đã
    được index đầy đủ ở lần chạy trước; mặc định `recommend.existing_ready_document`
    (OQ6). Khi hash text không đổi và index còn nguyên -> bỏ qua PARSING + EMBEDDING.

    Nâng cấp TransientError/PermanentError cho worker xử lý retry (không tự đổi
    trạng thái tại đây để mọi transition đi qua store — kiểm soát tập trung theo §2.2).
    """
    index_fn = index_fn or recommend_mod.index
    index_lookup = index_lookup or recommend_mod.existing_ready_document
    warnings: list[str] = []

    try:
        # Fast-path: structured JSON payload queued directly for vector indexing (UC-51.04 / UC-44.02 / UC-44.04)
        if job.source_kind == "payload" and job.text:
            store.set_step(job.id, store_mod.STEP_EXTRACTING)
            import json as _json

            payload = _json.loads(job.text)
            content_hash = hashlib.sha256(job.text.encode("utf-8")).hexdigest()
            unchanged = job.content_hash == content_hash
            store.set_content_hash(job.id, content_hash)

            if (
                settings.skip_reembed
                and unchanged
                and _index_present(index_lookup, job, settings)
            ):
                warnings.append("REUSED_INDEX")
                store.set_step(job.id, store_mod.STEP_FINALIZING)
                return store.mark_ready(job.id, warnings=warnings)

            store.set_step(job.id, store_mod.STEP_EMBEDDING)
            record = build_record(job, payload)
            index_fn([record], settings, version=job.version)
            store.set_step(job.id, store_mod.STEP_FINALIZING)
            return store.mark_ready(job.id, warnings=warnings)

        store.set_step(job.id, store_mod.STEP_EXTRACTING)
        source = read_source(job, settings)
        warnings.extend(source.warnings)
        cleaned = prepare_text(source, settings, warnings)
        if len(cleaned) < MIN_TEXT_CHARS:
            raise errors.cv_text_empty()

        content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        unchanged = job.content_hash == content_hash
        store.set_content_hash(job.id, content_hash)

        if (
            settings.skip_reembed
            and unchanged
            and _index_present(index_lookup, job, settings)
        ):
            logger.info(
                "job=%s doc=%s:%s v%d đã index sẵn với text không đổi — bỏ qua parse + embed",
                job.id, job.document_type, job.document_id, job.version,
            )
            warnings.append("REUSED_INDEX")
            store.set_step(job.id, store_mod.STEP_FINALIZING)
            return store.mark_ready(job.id, warnings=warnings)

        store.set_step(job.id, store_mod.STEP_PARSING)
        parse_started = time.monotonic()
        hb_stop = threading.Event()

        def _heartbeat() -> None:
            while not hb_stop.wait(15.0):
                try:
                    if hasattr(store, "touch"):
                        store.touch(job.id)
                except Exception:
                    pass

        hb_thread = threading.Thread(
            target=_heartbeat, name=f"job-hb-{job.id[:8]}", daemon=True
        )
        hb_thread.start()
        try:
            payload = parse_payload(job, cleaned, settings, llm, warnings)
        finally:
            hb_stop.set()
        parse_duration_ms = int((time.monotonic() - parse_started) * 1000)

        # UC-07.07: Background CV Parsing stores extracted draft payload into job.meta
        # and skips vector embedding until the freelancer reviews & confirms the draft (BR-CVA-01).
        if getattr(job, "job_type", "index_doc") == "parse_cv":
            deduped_warnings = list(dict.fromkeys(warnings))[:20]
            actual_model = getattr(llm, "last_model", None) or settings.ollama_model
            parsed_cv = {
                **payload,
                "meta": {
                    "source": source.label,
                    "pages": source.pages,
                    "chars": len(cleaned),
                    "truncated": "TRUNCATED" in deduped_warnings,
                    "ocr_used": source.ocr_used,
                    "model": actual_model,
                    "duration_ms": parse_duration_ms,
                    "warnings": deduped_warnings,
                },
            }
            merged_meta = {**(getattr(job, "meta", None) or {}), "parsed_cv": parsed_cv}
            store.set_step(job.id, store_mod.STEP_FINALIZING)
            return store.mark_ready(job.id, warnings=deduped_warnings, meta=merged_meta)

        store.set_step(job.id, store_mod.STEP_EMBEDDING)
        record = build_record(job, payload)
        index_result = index_fn([record], settings, version=job.version)
        logger.debug("indexed job=%s result=%s", job.id, index_result)

        store.set_step(job.id, store_mod.STEP_FINALIZING)
        return store.mark_ready(job.id, warnings=warnings)
    except JobError:
        raise
    except errors.ApiError as exc:
        raise _from_api_error(exc) from exc
    except Exception as exc:  # sự cố không lường trước -> tạm thời (worker retry)
        raise TransientError("INTERNAL", f"{type(exc).__name__}: {exc}") from exc


__all__ = [
    "JobError", "PermanentError", "Source", "TransientError", "build_record",
    "parse_payload", "prepare_text", "read_source", "run",
]
