"""Các router: analyze-cv / extract-cv, extract-job, embeddings, jobs (hàng đợi xử lý)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from . import embeddings as emb_mod
from . import errors, normalize, schemas
from . import explain as explain_mod
from . import explain_tasks as explain_tasks_mod
from . import llm as llm_mod
from . import recommend as recommend_mod
from . import skill_canonicalizer as skill_canon_mod
from . import text as text_mod
from .config import Settings
from .processing import store as store_mod
from .security import require_internal_token

router = APIRouter(dependencies=[Depends(require_internal_token)])

JSON_ONLY_NOTE = "Trả về DUY NHẤT JSON, không kèm giải thích."

CV_SCHEMA_DOC = """{
  "is_valid_cv": true|false,
  "skills": [{"name": "str", "proficiency_level": 1..10|null, "confidence": 0..1|null, "evidence": "đoạn text ngắn trong CV"}],
  "experience": [{"title", "company", "start_date": "YYYY-MM|YYYY|null", "end_date": "YYYY-MM|YYYY|null",
                  "is_current": bool, "description", "confidence"}],
  "education": [{"degree", "school", "start_year": null|int, "end_year": null|int, "description", "confidence"}],
  "projects": [{"name", "technologies": ["str"], "description", "confidence"}],
  "summary": "str|null"
}"""

JOB_SCHEMA_DOC = """{
  "title": "str|null",
  "summary": "str|null (mô tả công việc đã làm sạch, không thêm nhận xét)",
  "required_skills": [{"name", "confidence", "evidence": "đoạn text trong văn bản"}],
  "optional_skills": [{"name", "confidence", "evidence": "đoạn text trong văn bản"}],
  "responsibilities": ["str"],
  "min_years_experience": int|null,
  "budget": {"min": number|null, "max": number|null, "currency": "str|null"} | null
}"""


def _user_cv_prompt(settings: Settings, text: str) -> str:
    return (
        f"Schema json cần trả về:\n{CV_SCHEMA_DOC}\n\n"
        "Quy tắc:\n"
        "- Đặt \"is_valid_cv\": false (và để trống các mảng) nếu văn bản KHÔNG phải là CV/hồ sơ năng lực cá nhân (ví dụ: hóa đơn, báo cáo, bài tập, đề thi, hợp đồng, sách, ảnh chụp màn hình...).\n"
        "- Giữ nguyên ngôn ngữ gốc của CV cho `summary`, `experience` (`title`, `description`), `education` (`degree`, `description`) và `projects` (`name`, `description`): CV tiếng Anh xuất tiếng Anh, CV tiếng Việt xuất tiếng Việt, CV song ngữ Anh-Việt giữ nguyên ngôn ngữ từng mục (không tự dịch).\n"
        "- Mỗi skill PHẢI có `evidence` là đoạn trích NGUYÊN VĂN xuất hiện y hệt trong văn bản CV (tiếng Việt giữ tiếng Việt, tiếng Anh giữ tiếng Anh, không dịch `evidence`); không tìm thấy thì loại bỏ.\n"
        "- Với trường `name` của mỗi skill: chỉ trích TÊN KỸ NĂNG CỐT LÕI (bỏ động từ/mức độ thừa như \"Thành thạo\", \"Sử dụng\", \"Lập trình\", \"Proficient in\", \"Experienced with\") và chuẩn hoá về tên kỹ năng tiếng Anh phổ biến trong ngành (ví dụ CV ghi \"Thành thạo Thiết kế đồ họa\" -> name=\"Graphic Design\", evidence=\"Thành thạo Thiết kế đồ họa\"; \"Kế toán thuế\" -> name=\"Tax Accounting & Vietnamese Tax Laws\"; \"Quản lý dự án\" -> name=\"Project Management\"). Giữ nguyên tên công cụ/phần mềm đặc thù (MISA, BRAVO, Figma, React, Node.js...).\n"
        "- Với `proficiency_level` (1..10): chỉ ước lượng khi CV nêu rõ mức độ thành thạo hoặc thời gian sử dụng (1-3: Cơ bản/Beginner/<1 năm; 4-7: Trung bình-Khá/Intermediate/1-3 năm hoặc đã dùng trong dự án thực tế; 8-10: Thành thạo-Chuyên gia/Expert/Senior/>3 năm hoặc lead). Nếu CV chỉ liệt kê tên kỹ năng không kèm bối cảnh mức độ thì để null.\n"
        "- Không tự chia nhỏ/ghép kỹ năng (React != React Native, Java != JavaScript). Ngày tháng chỉ lấy khi CV ghi rõ (ưu tiên định dạng YYYY-MM hoặc YYYY).\n"
        f"{JSON_ONLY_NOTE}\n\n"
        f"{llm_mod.UNTRUSTED_NOTE}\n\n"
        f"NỘI DUNG CV (tối đa {settings.max_llm_chars} ký tự đã chuẩn hoá):\n---\n{text}\n---"
    )


def _user_job_prompt(settings: Settings, title: str | None, text: str) -> str:
    return (
        f"Schema json cần trả về:\n{JOB_SCHEMA_DOC}\n\n"
        "Quy tắc:\n"
        "- Mỗi skill chỉ trích xuất khi ĐƯỢC NHẮC ĐẾN trong văn bản, kèm evidence.\n"
        "- min_years_experience là số nguyên; không có thì null. Budget chỉ lấy khi có số liệu cụ thể.\n"
        f"{JSON_ONLY_NOTE}\n\n"
        f"{llm_mod.UNTRUSTED_NOTE}\n\n"
        f"Tiêu đề job (nếu có): {title or '(không rõ)'}\n"
        f"NỘI DUNG JOB (tối đa {settings.max_llm_chars} ký tự):\n---\n{text}\n---"
    )


def _as_list(value) -> list:
    return value if isinstance(value, list) else []


def _clamp_confidence(value) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    return min(max(float(value), 0.0), 1.0)


def _norm_skill(item, settings: Settings) -> dict | None:
    if not isinstance(item, dict):
        return None
    name = str(item.get("name") or "").strip()
    if not name or len(name) > 100:
        return None
    prof = item.get("proficiency_level")
    if isinstance(prof, str):
        prof = int(prof) if prof.strip().isdigit() else None
    prof = prof if isinstance(prof, int) and 1 <= prof <= 10 else None
    return {
        "name": name,
        "proficiency_level": prof,
        "confidence": _clamp_confidence(item.get("confidence")),
        "evidence": (str(item.get("evidence") or "").strip()[:200]) or None,
    }


def _norm_experience(item) -> dict | None:
    if not isinstance(item, dict):
        return None
    title = (str(item.get("title") or "")).strip()[:150] or None
    company = (str(item.get("company") or "")).strip()[:150] or None
    end_raw = item.get("end_date")
    is_current = bool(item.get("is_current")) or normalize.is_current_marker(
        str(end_raw) if end_raw else None
    )
    end = None if is_current else normalize.normalize_date(str(end_raw) if end_raw else None)
    return {
        "title": title,
        "company": company,
        "start_date": normalize.normalize_date(item.get("start_date")),
        "end_date": end,
        "is_current": is_current,
        "description": (str(item.get("description") or "").strip()[:1000]) or None,
        "confidence": _clamp_confidence(item.get("confidence")),
    }


def _to_year(value) -> int | None:
    try:
        y = int(str(value))
    except (TypeError, ValueError):
        return None
    return y if 1950 <= y <= 2100 else None


def _norm_education(item) -> dict | None:
    if not isinstance(item, dict):
        return None
    return {
        "degree": (str(item.get("degree") or "").strip()[:150]) or None,
        "school": (str(item.get("school") or "").strip()[:150]) or None,
        "start_year": _to_year(item.get("start_year")),
        "end_year": _to_year(item.get("end_year")),
        "description": (str(item.get("description") or "").strip()[:1000]) or None,
        "confidence": _clamp_confidence(item.get("confidence")),
    }


def _norm_project(item) -> dict | None:
    if not isinstance(item, dict):
        return None
    techs = _as_list(item.get("technologies"))
    techs = normalize.dedupe_technologies([str(t) for t in techs])[:30]
    return {
        "name": (str(item.get("name") or "").strip()[:150]) or None,
        "technologies": techs,
        "description": (str(item.get("description") or "").strip()[:1000]) or None,
        "confidence": _clamp_confidence(item.get("confidence")),
    }


def normalize_cv(data: dict, cv_full_text: str, settings: Settings, warnings: list[str]) -> dict:
    """Biến raw LLM output thành payload đúng schema, thực thi mục 7."""
    raw_skills = _as_list(data.get("skills"))
    skills = []
    for s in raw_skills:
        item = _norm_skill(s, settings)
        if item:
            skills.append(item)
    if not skills:
        warnings.append("EMPTY_SECTION:skills")
    dropped = normalize.check_evidence(skills, cv_full_text, settings.strict_evidence)
    if dropped and settings.strict_evidence:
        warnings.append(f"EVIDENCE_MISSING:{len(dropped)}")
    skills = skill_canon_mod.canonicalize_skills(skills, settings=settings)
    skills = normalize.dedupe_skills(skills)
    skills = normalize.clamp(skills, schemas.LIMIT_SKILLS, warnings, "skills")

    experiences = [_norm_experience(e) for e in _as_list(data.get("experience"))]
    experiences = [e for e in experiences if e]
    if not experiences:
        warnings.append("EMPTY_SECTION:experience")
    experiences = normalize.clamp(experiences, schemas.LIMIT_EXPERIENCE, warnings, "experience")

    educations = [_norm_education(e) for e in _as_list(data.get("education"))]
    educations = [e for e in educations if e]
    if not educations:
        warnings.append("EMPTY_SECTION:education")
    educations = normalize.clamp(educations, schemas.LIMIT_EDUCATION, warnings, "education")

    projects = [_norm_project(p) for p in _as_list(data.get("projects"))]
    projects = [p for p in projects if p]
    if not projects:
        warnings.append("EMPTY_SECTION:projects")
    projects = normalize.clamp(projects, schemas.LIMIT_PROJECTS, warnings, "projects")

    summary = (str(data.get("summary") or "").strip())[:1500] or None

    return {
        "skills": skills,
        "experience": experiences,
        "education": educations,
        "projects": projects,
        "summary": summary,
    }


def validate_cv_structure(raw_llm_data: dict, normalized: dict) -> None:
    """Reject non-CV documents (invoices, reports, homework, screenshots) instead of returning an empty draft."""
    if raw_llm_data.get("is_valid_cv") is False:
        raise errors.cv_not_valid()
    has_core_content = bool(
        normalized.get("skills")
        or normalized.get("experience")
        or normalized.get("education")
        or normalized.get("projects")
    )
    if not has_core_content:
        raise errors.cv_not_valid()


def _norm_job_skill(item) -> dict | None:
    if not isinstance(item, dict):
        return None
    name = str(item.get("name") or "").strip()
    if not name or len(name) > 100:
        return None
    return {
        "name": name,
        "confidence": _clamp_confidence(item.get("confidence")),
        "evidence": (str(item.get("evidence") or "").strip()[:200]) or None,
    }


def normalize_job(data: dict, settings: Settings, warnings: list[str]) -> dict:
    req = [_norm_job_skill(s) for s in _as_list(data.get("required_skills"))]
    req = normalize.dedupe_skills([r for r in req if r])
    req = normalize.clamp(req, schemas.LIMIT_SKILLS, warnings, "required_skills")

    opt = [_norm_job_skill(s) for s in _as_list(data.get("optional_skills"))]
    opt = normalize.dedupe_skills([o for o in opt if o])
    opt = normalize.clamp(opt, schemas.LIMIT_SKILLS, warnings, "optional_skills")

    responsibilities = [str(r).strip()[:200] for r in _as_list(data.get("responsibilities"))]
    responsibilities = normalize.dedupe([r for r in responsibilities if r], lambda it: it)
    responsibilities = normalize.clamp(responsibilities, 20, warnings, "responsibilities")

    title = (str(data.get("title") or "").strip())[:150] or None
    summary = (str(data.get("summary") or "").strip())[:3000] or None

    years = data.get("min_years_experience")
    try:
        years = int(years) if years is not None else None
    except (TypeError, ValueError):
        years = None
    if years is not None and not (0 <= years <= 20):
        years = None

    budget = None
    raw_budget = data.get("budget")
    if isinstance(raw_budget, dict):
        budget = {
            "min": float(raw_budget["min"]) if isinstance(raw_budget.get("min"), (int, float)) and raw_budget["min"] >= 0 else None,
            "max": float(raw_budget["max"]) if isinstance(raw_budget.get("max"), (int, float)) and raw_budget["max"] >= 0 else None,
            "currency": (str(raw_budget.get("currency") or "").strip()[:10]) or None,
        }

    return {
        "title": title,
        "summary": summary,
        "required_skills": req,
        "optional_skills": opt,
        "responsibilities": responsibilities,
        "min_years_experience": years,
        "budget": budget,
    }


def _source(kind: str, ocr_used: bool) -> str:
    if kind == "pdf":
        return "pdf_ocr" if ocr_used else "pdf_text"
    return "docx" if kind == "docx" else "doc"


def _enforce_feature_flag(request: Request, feature_key: str, background_tasks: BackgroundTasks | None = None, user_id: int | None = None) -> None:
    flags = getattr(request.app.state, "feature_flags", None)
    if flags is None:
        return
    flag = flags.get_flag(feature_key)
    if not flag.get("is_enabled", True):
        raise errors.ai_feature_disabled(feature_key, flag.get("reason"))


@router.post("/api/v1/ai/analyze-cv", response_model=schemas.CvResponse)
@router.post("/internal/extract-cv", response_model=schemas.CvResponse, include_in_schema=False)
async def analyze_cv(
    background_tasks: BackgroundTasks,
    file: UploadFile | None = File(default=None),
    request: Request = None,
):
    settings: Settings = request.app.state.settings
    client: llm_mod.OllamaClient = request.app.state.llm
    _enforce_feature_flag(request, "parse_cv", background_tasks)
    started = time.monotonic()

    try:
        raw, kind = await text_mod.read_upload(file, settings)
        with text_mod.temp_file(raw) as path:
            text, pages, ocr_used, warnings = await run_in_threadpool(
                text_mod.extract_text, path, kind, settings
            )
        cleaned = text_mod.merge_broken_lines(text_mod.clean_text(text))
        chars = len(cleaned)
        if chars < 50:
            raise errors.cv_text_empty()
        if chars > settings.max_llm_chars:
            cleaned = cleaned[: settings.max_llm_chars]
            warnings.append("TRUNCATED")

        masked = explain_mod.mask_pii(cleaned) or cleaned
        data = await run_in_threadpool(
            client.chat, llm_mod.SYSTEM_PROMPT, _user_cv_prompt(settings, masked)
        )
        body = normalize_cv(data, masked, settings, warnings)
        validate_cv_structure(data, body)
        elapsed_ms = int((time.monotonic() - started) * 1000)
    except errors.ApiError:
        raise

    meta = schemas.Meta(
        source=_source(kind, ocr_used),
        pages=pages,
        chars=chars,
        truncated="TRUNCATED" in warnings,
        ocr_used=ocr_used,
        model=getattr(client, "last_model", None) or settings.ollama_model,
        duration_ms=elapsed_ms,
        warnings=list(dict.fromkeys(warnings))[:20],
    )
    return schemas.CvResponse(**body, meta=meta)


@router.post("/internal/extract-job", response_model=schemas.JobResponse)
async def extract_job(payload: dict, request: Request):
    settings: Settings = request.app.state.settings
    client: llm_mod.OllamaClient = request.app.state.llm
    started = time.monotonic()

    text = (str(payload.get("text") or "")).strip()
    if len(text) < 10:
        raise errors.cv_text_empty()
    title = (str(payload.get("title") or "").strip()) or None
    cleaned = text_mod.merge_broken_lines(text_mod.clean_text(text))
    if len(cleaned) > settings.max_llm_chars:
        cleaned = cleaned[: settings.max_llm_chars]

    data = await run_in_threadpool(
        client.chat, llm_mod.SYSTEM_PROMPT, _user_job_prompt(settings, title, cleaned)
    )
    warnings: list[str] = []
    body = normalize_job(data, settings, warnings)
    meta = schemas.Meta(
        source="job_text",
        chars=len(cleaned),
        truncated=len(text) > settings.max_llm_chars,
        model=settings.ollama_model,
        duration_ms=int((time.monotonic() - started) * 1000),
        warnings=list(dict.fromkeys(warnings))[:20],
    )
    return schemas.JobResponse(**body, meta=meta)


@router.post("/internal/embeddings", response_model=schemas.EmbeddingsResponse)
async def embeddings(body: schemas.EmbeddingsRequest, request: Request):
    settings: Settings = request.app.state.settings
    vectors = await run_in_threadpool(
        emb_mod.embed, body.texts, settings.embed_model, settings.embed_device
    )
    return schemas.EmbeddingsResponse(model=settings.embed_model, dim=len(vectors[0]), vectors=vectors)


def _get_explain_manager(request: Request) -> explain_tasks_mod.ExplainTaskManager:
    manager = getattr(request.app.state, "explain_manager", None)
    if manager is None:
        settings: Settings = request.app.state.settings
        manager = explain_tasks_mod.ExplainTaskManager(
            max_concurrency=getattr(settings, "explain_max_concurrency", 2)
        )
        request.app.state.explain_manager = manager
    return manager


def _resolve_explain_cache_keys(body: schemas.ExplainRequest) -> tuple[str, str, str, str]:
    s_id = str(body.source_id or body.job.get("id") or "job")
    t_id = str(body.target_id or body.cv.get("id") or "cv")
    role_tag = f":{body.viewer_role}" if body.viewer_role else ""
    locale_tag = f":{explain_mod.normalize_locale(body.locale)}" if body.locale else ""
    s_ver = (
        explain_mod._resolve_version(
            body.source_version, body.job if body.source_type == "jd" else body.cv
        )
        + role_tag
        + locale_tag
    )
    t_ver = explain_mod._resolve_version(
        body.target_version, body.cv if body.target_type == "cv" else body.job
    )
    return s_id, s_ver, t_id, t_ver


@router.post("/internal/explain", response_model=schemas.ExplainResponse, include_in_schema=False)
async def explain(
    body: schemas.ExplainRequest,
    request: Request,
    background_tasks: BackgroundTasks,
):
    """Evidence-grounded explanation with versioned PG cache, PII masking, in-flight dedup & semaphore (UC-44.05)."""
    settings: Settings = request.app.state.settings
    client: llm_mod.OllamaClient = request.app.state.llm
    _enforce_feature_flag(request, "match_explanation", background_tasks, user_id=body.user_id)
    started = time.monotonic()

    safe_job = explain_mod.mask_pii_in_obj(body.job)
    safe_cv = explain_mod.mask_pii_in_obj(body.cv)
    matched_skills, missing_skills = explain_mod.compute_skill_overlap(safe_job, safe_cv)
    s_id, s_ver, t_id, t_ver = _resolve_explain_cache_keys(body)

    cached = await run_in_threadpool(
        explain_mod.get_cached_explanation,
        settings.database_url,
        source_type=body.source_type,
        source_id=s_id,
        source_version=s_ver,
        target_type=body.target_type,
        target_id=t_id,
        target_version=t_ver,
    )
    if cached is not None:
        cached.pop("prompt_tokens", None)
        cached.pop("completion_tokens", None)
        cached["matched_skills"] = matched_skills
        cached["missing_skills"] = missing_skills
        cached["duration_ms"] = int((time.monotonic() - started) * 1000)
        return cached

    manager = _get_explain_manager(request)
    dedup_key = explain_tasks_mod.make_explain_key(
        source_type=body.source_type,
        source_id=s_id,
        source_version=s_ver,
        target_type=body.target_type,
        target_id=t_id,
        target_version=t_ver,
    )
    inflight_job, _reused = manager.get_or_start(
        key=dedup_key,
        client=client,
        settings=settings,
        safe_job=safe_job,
        safe_cv=safe_cv,
        match=body.match,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        source_type=body.source_type,
        source_id=s_id,
        source_version=s_ver,
        target_type=body.target_type,
        target_id=t_id,
        target_version=t_ver,
        viewer_role=body.viewer_role,
        locale=body.locale,
    )
    result = await manager.await_job(inflight_job)
    result.pop("prompt_tokens", None)
    result.pop("completion_tokens", None)
    result["duration_ms"] = int((time.monotonic() - started) * 1000)
    return result


@router.post("/internal/explain/stream", include_in_schema=False)
async def explain_stream(
    body: schemas.ExplainRequest,
    request: Request,
    background_tasks: BackgroundTasks,
):
    """SSE real-time stage progress + token/chunk streaming decoupled from background LLM task (UC-44.05)."""
    settings: Settings = request.app.state.settings
    client: llm_mod.OllamaClient = request.app.state.llm
    manager = _get_explain_manager(request)
    _enforce_feature_flag(request, "match_explanation", background_tasks, user_id=body.user_id)

    async def event_gen():
        started = time.monotonic()

        safe_job = explain_mod.mask_pii_in_obj(body.job)
        safe_cv = explain_mod.mask_pii_in_obj(body.cv)
        matched_skills, missing_skills = explain_mod.compute_skill_overlap(safe_job, safe_cv)
        s_id, s_ver, t_id, t_ver = _resolve_explain_cache_keys(body)
        dedup_key = explain_tasks_mod.make_explain_key(
            source_type=body.source_type,
            source_id=s_id,
            source_version=s_ver,
            target_type=body.target_type,
            target_id=t_id,
            target_version=t_ver,
        )

        # Fast-path 1: If a background task for this exact match is ALREADY running,
        # skip Stage 1 (15%) & Stage 2 (30%) and resume directly at its current live stage.
        existing_inflight = manager.get_inflight(dedup_key)
        result = None

        if existing_inflight is not None:
            sub_queue = existing_inflight.subscribe(resumed=True)
            try:
                while True:
                    ev_name, ev_data = await sub_queue.get()
                    if ev_name == "progress":
                        yield (
                            "event: progress\n"
                            f"data: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
                        )
                    elif ev_name == "done":
                        result = ev_data
                        break
            finally:
                existing_inflight.unsubscribe(sub_queue)
        else:
            # Fast-path 2: Check versioned cache first so cached hits return immediately
            # without flashing synthetic early stages.
            cached = await run_in_threadpool(
                explain_mod.get_cached_explanation,
                settings.database_url,
                source_type=body.source_type,
                source_id=s_id,
                source_version=s_ver,
                target_type=body.target_type,
                target_id=t_id,
                target_version=t_ver,
            )

            if cached is not None:
                cached["matched_skills"] = matched_skills
                cached["missing_skills"] = missing_skills
                result = cached
            else:
                # Stage 1 (15%): Deterministic skill overlap (<1ms) — returned immediately to UI
                yield (
                    "event: progress\n"
                    f"data: {json.dumps({'stage': 'matching_skills', 'progress': 15, 'matched_skills': matched_skills, 'missing_skills': missing_skills}, ensure_ascii=False)}\n\n"
                )

                # Stage 2 (30%): Cache miss confirmed, starting background task
                yield (
                    "event: progress\n"
                    f"data: {json.dumps({'stage': 'checking_cache', 'progress': 30})}\n\n"
                )

                inflight_job, reused = manager.get_or_start(
                    key=dedup_key,
                    client=client,
                    settings=settings,
                    safe_job=safe_job,
                    safe_cv=safe_cv,
                    match=body.match,
                    matched_skills=matched_skills,
                    missing_skills=missing_skills,
                    source_type=body.source_type,
                    source_id=s_id,
                    source_version=s_ver,
                    target_type=body.target_type,
                    target_id=t_id,
                    target_version=t_ver,
                    viewer_role=body.viewer_role,
                    locale=body.locale,
                )
                sub_queue = inflight_job.subscribe(resumed=reused)
                try:
                    while True:
                        ev_name, ev_data = await sub_queue.get()
                        if ev_name == "progress":
                            yield (
                                "event: progress\n"
                                f"data: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
                            )
                        elif ev_name == "done":
                            result = ev_data
                            break
                finally:
                    inflight_job.unsubscribe(sub_queue)

        if result is None:
            return

        elapsed_ms = int((time.monotonic() - started) * 1000)
        result.pop("prompt_tokens", None)
        result.pop("completion_tokens", None)
        result["duration_ms"] = elapsed_ms

        # Stage 5 (95%): Finalize & stream summary + claims.
        # Skip synthetic finalizing/token streaming on cache hits so reopening an
        # already-explained match renders immediately without flashing a progress bar.
        if result.get("ready") and not result.get("cache_hit"):
            yield (
                "event: progress\n"
                f"data: {json.dumps({'stage': 'finalizing', 'progress': 95})}\n\n"
            )
            summary = result.get("summary") or ""
            if summary:
                words = summary.split()
                for i in range(0, len(words), 6):
                    chunk = " ".join(words[i : i + 6])
                    yield f"event: token\ndata: {json.dumps({'text': chunk + ' '}, ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0.02)
            for claim in result.get("claims") or []:
                yield f"event: claim\ndata: {json.dumps(claim, ensure_ascii=False)}\n\n"

        yield f"event: done\ndata: {json.dumps(result, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.post("/internal/rerank", response_model=schemas.RerankResponse, include_in_schema=False)
async def rerank(body: schemas.RerankRequest, request: Request):
    """Pointwise rubric reranking (E18). Mỗi candidate ready=False nếu LLM lỗi."""
    settings: Settings = request.app.state.settings
    client: llm_mod.OllamaClient = request.app.state.llm
    started = time.monotonic()
    results = await run_in_threadpool(
        explain_mod.rerank_with_llm, client, settings, body.job, body.candidates
    )
    return schemas.RerankResponse(
        model=settings.ollama_model,
        duration_ms=int((time.monotonic() - started) * 1000),
        results=results,
    )


@router.post(
    "/internal/index",
    response_model=schemas.IndexResponse,
    include_in_schema=False,
)
async def index(body: schemas.IndexRequest, request: Request):
    """Upsert tài liệu đã trích xuất vào PostgreSQL pgvector (`ai.document_embeddings`, BGE-M3)."""
    settings: Settings = request.app.state.settings
    result = await run_in_threadpool(
        recommend_mod.index,
        [document.model_dump() for document in body.documents],
        settings,
    )
    return schemas.IndexResponse(**result)


@router.post(
    "/internal/index/delete",
    response_model=schemas.IndexDeleteResponse,
    include_in_schema=False,
)
async def delete_index(body: schemas.IndexDeleteRequest, request: Request):
    """Xoá vector của tài liệu trong PostgreSQL pgvector (`ai.document_embeddings`)."""
    settings: Settings = request.app.state.settings
    result = await run_in_threadpool(
        recommend_mod.delete,
        [document.model_dump() for document in body.documents],
        settings,
    )
    return schemas.IndexDeleteResponse(**result)


@router.post(
    "/internal/recommend",
    response_model=schemas.RecommendResponse,
    include_in_schema=False,
)
async def recommend(
    body: schemas.RecommendRequest,
    request: Request,
    background_tasks: BackgroundTasks,
):
    """2-Stage Hybrid Ranking: pgvector HNSW + hard filters -> Hybrid Reranking."""
    settings: Settings = request.app.state.settings
    feature_key = "best_matches" if body.direction == "cv2jd" else "recommended_freelancers"
    _enforce_feature_flag(request, feature_key, background_tasks, user_id=body.requester_user_id)

    candidates = None if body.candidates is None else [c.model_dump() for c in body.candidates]
    results = await run_in_threadpool(
        recommend_mod.recommend,
        body.query,
        candidates,
        body.direction,
        body.top_k,
        body.keyword_scores,
        body.keyword_alpha,
        settings,
        pool_size=body.pool_size,
        owner_id=body.owner_id,
        visibilities=body.visibility,
        requester_user_id=body.requester_user_id,
        exclude_entity_ids=body.exclude_entity_ids,
        job_id_for_proposal_filter=body.job_id,
        require_kyc=body.require_kyc,
        exclude_busy_freelancers=body.exclude_busy,
        apply_cold_start_boost=body.apply_cold_start_boost,
        llm_client=request.app.state.llm,
        explain=body.explain,
        explain_top_n=body.explain_top_n,
    )
    return schemas.RecommendResponse(direction=body.direction, results=results)


# --------------------------------------------------------------------------- #
# Hàng đợi xử lý file (docs/DESIGN_processing_queue.md §4; plan §9.3, §10.1)
# --------------------------------------------------------------------------- #


def _status_response(record: store_mod.JobRecord, settings: Settings) -> schemas.JobStatusResponse:
    warnings: list[str] = []
    if record.warnings:
        try:
            warnings = json.loads(record.warnings) if isinstance(record.warnings, str) else list(record.warnings)
        except (TypeError, ValueError):
            warnings = []
    return schemas.JobStatusResponse(
        job_id=record.id,
        status=record.status,
        step=record.step,
        progress=store_mod.progress_for(record.status, record.step),
        attempt_count=record.attempt_count,
        max_attempts=settings.job_max_attempts,
        last_error=record.last_error,
        warnings=[str(w) for w in warnings],
        document_type=record.document_type,
        document_id=record.document_id,
        version=record.version,
        created_at=record.created_at,
        updated_at=record.updated_at,
        finished_at=record.finished_at,
        duration_ms=record.duration_ms,
        meta=getattr(record, "meta", None) or None,
    )


@router.post("/internal/jobs", response_model=schemas.JobCreateResponse, status_code=202)
async def create_processing_job(
    request: Request,
    background_tasks: BackgroundTasks,
    document_type: str = Form(...),
    document_id: str = Form(...),
    version: int = Form(1),
    owner_id: str | None = Form(default=None),
    visibility: str | None = Form(default=None),
    title: str | None = Form(default=None),
    text: str | None = Form(default=None),
    job_type: str = Form("index_doc"),
    file: UploadFile | None = File(default=None),
):
    """Nộp job xử lý nền: CV (file upload hoặc text đã trích) / JD (text).

    Idempotency (design §5.2): job đã có cho cùng (document_type, document_id,
    version) hoặc đang PENDING/PROCESSING cho cùng entity được dùng lại — không tạo bản trùng.
    """
    settings: Settings = request.app.state.settings
    store: store_mod.SqliteProcessingStore = request.app.state.processing_store
    worker = request.app.state.processing_worker

    normalized_job_type = (job_type or "index_doc").strip().lower()
    if normalized_job_type == "parse_cv":
        uid = int(owner_id) if (owner_id and owner_id.isdigit()) else None
        _enforce_feature_flag(request, "parse_cv", background_tasks, user_id=uid)

    doc_type = (document_type or "").strip().lower()
    if doc_type not in store_mod.DOC_TYPES:
        raise errors.invalid_document_type()
    doc_id = (document_id or "").strip()
    if not doc_id or len(doc_id) > 100:
        raise errors.bad_request("DOCUMENT_ID_INVALID", "`document_id` phải 1–100 ký tự")
    max_ver = 1_000_000 if normalized_job_type == "parse_cv" else 1000
    if not (0 < version <= max_ver):
        raise errors.bad_request("VERSION_INVALID", f"`version` phải trong khoảng 1–{max_ver}")
    if visibility is not None and visibility.strip().lower() not in store_mod.VISIBILITIES:
        raise errors.bad_request(
            "VISIBILITY_INVALID", "`visibility` phải là public | private | unlisted"
        )
    visibility = visibility.strip().lower() if visibility else None
    title = (title or "").strip()[:150] or None

    source_kind, source_ref, raw_text = "text", None, None
    if doc_type == "jd":
        if file is not None:
            raise errors.bad_request(
                "JD_FILE_NOT_ALLOWED", "JD gửi dạng text (form field `text`), không nhận file"
            )
        if not text or len(text.strip()) < 10:
            raise errors.job_source_required("JD_TEXT_REQUIRED", "JD cần `text` >= 10 ký tự")
        raw_text = text[:100_000]
    elif file is not None:
        raw, kind = await text_mod.read_upload(file, settings)  # magic bytes + giới hạn size
        files_dir = Path(settings.processing_files_dir or "data/processing_files")
        files_dir.mkdir(parents=True, exist_ok=True)
        path = files_dir / f"{uuid.uuid4().hex}.{kind or 'bin'}"
        path.write_bytes(raw)
        source_kind, source_ref = "file", str(path)
    elif text and len(text.strip()) >= 10:
        raw_text = text[:100_000]  # CV đã trích xuất sẵn (bỏ bước EXTRACTING)
    else:
        raise errors.job_source_required(
            "CV_SOURCE_REQUIRED", "CV cần `file` (upload) hoặc `text` (đã trích xuất)"
        )

    existing = store.get_by_doc(doc_type, doc_id, version)
    try:
        create_kwargs: dict = dict(
            document_type=doc_type,
            document_id=doc_id,
            version=version,
            owner_id=(owner_id or "").strip()[:100] or None,
            visibility=visibility,
            source_kind=source_kind,
            source_ref=source_ref,
            text=raw_text,
            title=title,
        )
        if hasattr(store, "database_url"):
            create_kwargs["job_type"] = normalized_job_type
        record, deduplicated = store.create(**create_kwargs)
    except ValueError as exc:
        if source_ref:
            Path(source_ref).unlink(missing_ok=True)  # không để file mồ côi khi lỗi
        raise errors.bad_request("JOB_INVALID", str(exc)) from exc

    # file tạm không thuộc job dùng lại (dedup) hoặc của job bị thay nguồn (requeue)
    if source_ref and record.source_ref != source_ref:
        Path(source_ref).unlink(missing_ok=True)
    if existing and existing.source_ref and existing.source_ref != record.source_ref:
        Path(existing.source_ref).unlink(missing_ok=True)
    if record.status == store_mod.PENDING:
        worker.submit(record.id)  # đánh thức worker (vẫn PENDING trong DB nếu chưa chạy)

    return schemas.JobCreateResponse(
        job_id=record.id,
        status=record.status,
        document_type=record.document_type,
        document_id=record.document_id,
        version=record.version,
        deduplicated=deduplicated,
        created_at=record.created_at,
    )


@router.get("/internal/jobs/stats", response_model=schemas.JobStatsResponse)
def processing_job_stats(request: Request):
    """Số liệu queue cho vận hành/báo cáo (design §8, plan §12.3).

    Khai báo TRƯỚC `/internal/jobs/{job_id}` để không bị route động "nuốt".
    """
    store: store_mod.SqliteProcessingStore = request.app.state.processing_store
    return schemas.JobStatsResponse(**store.stats())


@router.post("/internal/jobs/reconcile", response_model=schemas.JobReconcileResponse)
def reconcile_processing_jobs(request: Request):
    """Đưa job `PROCESSING` kẹt quá hạn về `PENDING` (design P6) — idempotent.

    Dùng khi worker bị tắt hoặc vừa restart sau sự cố: quét job kẹt, đánh thức
    worker cho các job `PENDING` còn lại.
    """
    settings: Settings = request.app.state.settings
    store: store_mod.SqliteProcessingStore = request.app.state.processing_store
    worker = request.app.state.processing_worker

    failed_before = store.stats()["counts"][store_mod.FAILED]
    requeued = store.requeue_stale(settings.job_stale_seconds, settings.job_max_attempts)
    failed = store.stats()["counts"][store_mod.FAILED] - failed_before
    depth = store.queue_depth()
    if worker.is_alive():  # worker chưa chạy thì DB vẫn giữ job, start() sẽ tự claim
        for record in store.list_active():
            if record.status == store_mod.PENDING:
                worker.submit(record.id)
    return schemas.JobReconcileResponse(
        requeued=requeued,
        failed=failed,
        pending=depth[store_mod.PENDING],
        processing=depth[store_mod.PROCESSING],
        stale_after_s=settings.job_stale_seconds,
    )


@router.get("/internal/jobs/active", response_model=schemas.JobStatusResponse)
def get_active_processing_job(
    document_type: str,
    document_id: str,
    request: Request,
):
    """Look up any currently active (PENDING/PROCESSING) job for an entity.

    Declared BEFORE `/internal/jobs/{job_id}` so the dynamic route does not shadow it.
    """
    settings: Settings = request.app.state.settings
    store = request.app.state.processing_store
    doc_type = (document_type or "").strip().lower()
    doc_id = (document_id or "").strip()
    if not doc_type or not doc_id:
        raise errors.job_not_found()
    record = (
        store.get_active_by_doc(doc_type, doc_id)
        if hasattr(store, "get_active_by_doc")
        else None
    )
    if record is None:
        raise errors.job_not_found()
    return _status_response(record, settings)


@router.get("/internal/jobs/{job_id}", response_model=schemas.JobStatusResponse)
def get_processing_job(job_id: str, request: Request):
    """Trạng thái xử lý để NestJS poll `/api/cvs/:id/processing-status`."""
    settings: Settings = request.app.state.settings
    store: store_mod.SqliteProcessingStore = request.app.state.processing_store
    record = store.get(job_id)
    if record is None:
        raise errors.job_not_found()
    return _status_response(record, settings)


@router.delete("/internal/jobs/{job_id}", response_model=schemas.JobStatusResponse)
def cancel_processing_job(job_id: str, request: Request):
    """Hủy job còn chờ (PENDING). Job đang xử lý không dừng giữa chừng."""
    settings: Settings = request.app.state.settings
    store: store_mod.SqliteProcessingStore = request.app.state.processing_store
    record = store.get(job_id)
    if record is None:
        raise errors.job_not_found()
    try:
        record = store.cancel(job_id)
    except store_mod.TransitionError as exc:
        raise errors.job_conflict("JOB_NOT_CANCELLABLE", str(exc)) from exc
    store_mod.remove_source_file(record)
    return _status_response(record, settings)


@router.post("/internal/jobs/{job_id}/retry", response_model=schemas.JobStatusResponse)
def retry_processing_job(job_id: str, request: Request):
    """Retry thủ công job FAILED (attempt reset, design §2.2)."""
    settings: Settings = request.app.state.settings
    store: store_mod.SqliteProcessingStore = request.app.state.processing_store
    worker = request.app.state.processing_worker
    record = store.get(job_id)
    if record is None:
        raise errors.job_not_found()
    try:
        record = store.retry(job_id)
    except store_mod.TransitionError as exc:
        raise errors.job_conflict("JOB_NOT_RETRYABLE", str(exc)) from exc
    worker.submit(record.id)
    return _status_response(record, settings)


@router.post("/internal/jobs/payload", response_model=schemas.JobCreateResponse, status_code=202)
def enqueue_payload_job(
    body: schemas.PayloadJobRequest,
    request: Request,
    background_tasks: BackgroundTasks,
):
    """Enqueue structured CV/JD payload directly into PostgreSQL queue (UC-44.02, UC-44.04, UC-51.04)."""
    store = request.app.state.processing_store
    worker = request.app.state.processing_worker
    settings: Settings = request.app.state.settings

    # Pre-flight checks for interactive user refresh: verify Admin kill switch & worker availability
    if body.job_type == "refresh_match":
        feature_key = (
            "best_matches" if body.document_type == "cv" else "recommended_freelancers"
        )
        _enforce_feature_flag(request, feature_key, background_tasks)
        if worker.is_paused():
            raise errors.ApiError(
                503,
                "AI_WORKER_PAUSED",
                "AI processing queue is currently paused by administrator.",
            )
        if settings.processing_worker_enabled and not worker.is_alive():
            raise errors.ApiError(
                503,
                "AI_SERVICE_UNAVAILABLE",
                "AI processing worker is not running.",
            )

    raw_json = json.dumps(body.payload, ensure_ascii=False, default=str)
    create_kwargs = dict(
        document_type=body.document_type,
        document_id=body.document_id,
        version=body.version,
        owner_id=body.owner_id,
        visibility=body.visibility,
        source_kind="payload",
        text=raw_json,
        title=body.title,
    )
    try:
        record, deduplicated = store.create(**create_kwargs, job_type=body.job_type)
    except TypeError:
        record, deduplicated = store.create(**create_kwargs)
    if record.status == store_mod.PENDING:
        worker.submit(record.id)
    return schemas.JobCreateResponse(
        job_id=record.id,
        status=record.status,
        document_type=record.document_type,
        document_id=record.document_id,
        version=record.version,
        deduplicated=deduplicated,
        created_at=record.created_at,
    )


@router.get("/internal/jobs/{job_id}/stream")
async def stream_job_progress(job_id: str, request: Request):
    """Real-time SSE stage-by-stage progress stream (UC-44.06)."""
    settings: Settings = request.app.state.settings
    store = request.app.state.processing_store

    if store.get(job_id) is None:
        raise errors.job_not_found()

    async def event_gen():
        last_signature: tuple | None = None
        last_emit = time.monotonic()
        deadline = time.monotonic() + 300.0
        while time.monotonic() < deadline:
            if await request.is_disconnected():
                break
            rec = await run_in_threadpool(store.get, job_id)
            if rec is None:
                yield f"event: error\ndata: {json.dumps({'detail': 'JOB_NOT_FOUND'})}\n\n"
                break
            payload = _status_response(rec, settings).model_dump()
            sig = (
                payload["status"],
                payload["step"],
                payload["progress"],
                payload["attempt_count"],
                payload["last_error"],
            )
            now_mono = time.monotonic()
            if sig != last_signature:
                yield f"event: progress\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                last_signature = sig
                last_emit = now_mono
            elif now_mono - last_emit >= 10.0:
                # Periodic SSE comment keeps BFF/proxy/browser connections alive during long LLM calls
                yield ": keep-alive\n\n"
                last_emit = now_mono
            if rec.status in store_mod.TERMINAL_STATUSES:
                yield f"event: done\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                break
            await asyncio.sleep(0.5)
        else:
            yield f"event: timeout\ndata: {json.dumps({'job_id': job_id, 'detail': 'PROGRESS_TIMEOUT'})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# --------------------------------------------------------------------------- #
# Dismissals (UC-44.07)
# --------------------------------------------------------------------------- #


@router.post("/internal/dismiss", include_in_schema=False)
async def dismiss_recommendation(body: schemas.DismissRequest, request: Request):
    settings: Settings = request.app.state.settings
    pg_store = recommend_mod.get_pg_store(settings)
    if pg_store is None:
        return {"dismissed": True, "user_id": body.user_id, "target_type": body.target_type, "target_id": body.target_id}
    row = await run_in_threadpool(
        pg_store.upsert_dismissal,
        user_id=body.user_id,
        target_type=body.target_type,
        target_id=body.target_id,
        reason=body.reason,
    )
    if hasattr(row.get("created_at"), "isoformat"):
        row["created_at"] = row["created_at"].isoformat()
    return {"dismissed": True, **row}


@router.get("/internal/dismiss/{user_id}", include_in_schema=False)
async def list_user_dismissals(user_id: int, request: Request, target_type: str | None = None):
    settings: Settings = request.app.state.settings
    pg_store = recommend_mod.get_pg_store(settings)
    if pg_store is None:
        return {"items": []}
    rows = await run_in_threadpool(pg_store.list_dismissals, user_id, target_type)
    for r in rows:
        if hasattr(r.get("created_at"), "isoformat"):
            r["created_at"] = r["created_at"].isoformat()
    return {"items": rows}


# --------------------------------------------------------------------------- #
# Admin AI Matching Management (UC-51.01, UC-51.02, UC-51.03)
# --------------------------------------------------------------------------- #


@router.get("/internal/admin/feature-flags", include_in_schema=False)
async def admin_list_feature_flags(request: Request):
    flags = request.app.state.feature_flags
    items = await run_in_threadpool(flags.list_flags, force_refresh=True)
    return {"flags": items}


@router.patch("/internal/admin/feature-flags/{feature_key}", include_in_schema=False)
async def admin_update_feature_flag(
    feature_key: str,
    body: schemas.FeatureFlagUpdateRequest,
    request: Request,
):
    flags = request.app.state.feature_flags
    updated = await run_in_threadpool(
        flags.set_flag,
        feature_key,
        is_enabled=body.is_enabled,
        reason=body.reason,
        updated_by=body.updated_by,
    )
    return {"flag": updated}


_BULK_REINDEX_LOCK = threading.Lock()
_ACTIVE_BULK_BATCH_ID: str | None = None


@router.get("/internal/admin/queue", include_in_schema=False)
async def admin_queue_overview(request: Request, status: str | None = None, limit: int = 50):
    settings: Settings = request.app.state.settings
    store = request.app.state.processing_store
    worker = request.app.state.processing_worker
    stats = await run_in_threadpool(store.stats)
    jobs = (
        await run_in_threadpool(store.list_jobs, status=status, limit=limit)
        if hasattr(store, "list_jobs")
        else [r.to_dict() for r in store.list_active()]
    )
    active_bulk = (
        await run_in_threadpool(store.active_bulk_reindex_count)
        if hasattr(store, "active_bulk_reindex_count")
        else 0
    )
    pg_store = recommend_mod.get_pg_store(settings)
    embeddings = await run_in_threadpool(pg_store.count_embeddings) if pg_store else {"cv": 0, "jd": 0, "total": 0}
    return {
        "worker_alive": worker.is_alive(),
        "worker_paused": worker.is_paused() if hasattr(worker, "is_paused") else False,
        "active_bulk_reindex": active_bulk,
        "embeddings": embeddings,
        "stats": stats,
        "jobs": jobs,
    }


@router.post("/internal/admin/queue/pause", include_in_schema=False)
def admin_queue_pause(request: Request):
    """BR-10: Idempotent pause — repeated calls produce no state change."""
    worker = request.app.state.processing_worker
    changed = bool(worker.pause())
    return {"worker_paused": worker.is_paused(), "changed": changed}


@router.post("/internal/admin/queue/resume", include_in_schema=False)
def admin_queue_resume(request: Request):
    worker = request.app.state.processing_worker
    changed = bool(worker.resume())
    return {"worker_paused": worker.is_paused(), "changed": changed}


@router.post("/internal/admin/queue/retry-failed", include_in_schema=False)
async def admin_queue_retry_failed(request: Request):
    """BR-04 / BR-05 / BR-07 / BR-08: Retry failed tasks without duplicating active entities
    and WITHOUT resuming a paused worker."""
    store = request.app.state.processing_store
    worker = request.app.state.processing_worker
    retried = await run_in_threadpool(store.retry_all_failed) if hasattr(store, "retry_all_failed") else 0
    paused = worker.is_paused() if hasattr(worker, "is_paused") else False
    if retried and not paused:
        worker.submit("retry")
    return {"retried": retried, "worker_paused": paused}


@router.post("/internal/admin/queue/cancel-pending", include_in_schema=False)
async def admin_queue_cancel_pending(request: Request):
    """BR-03 / BR-06 / BR-07 / BR-09: Cancel only PENDING tasks (never PROCESSING or CANCELLED)."""
    store = request.app.state.processing_store
    cancelled = await run_in_threadpool(store.cancel_all_pending) if hasattr(store, "cancel_all_pending") else 0
    return {"cancelled": cancelled}


@router.post("/internal/admin/reindex", status_code=202, include_in_schema=False)
async def admin_bulk_reindex(body: schemas.BulkReindexRequest, request: Request):
    """BR-01 / BR-02: Enqueue bulk vector re-indexing jobs into ai.processing_jobs.
    Blocks concurrent bulk re-index runs while a previous run still has PENDING/PROCESSING tasks,
    while allowing multi-chunk continuations that carry the same `batch_id` (batch_index > 0).
    Allows enqueuing while worker is paused (tasks stay PENDING until resumed)."""
    store = request.app.state.processing_store
    worker = request.app.state.processing_worker

    def _enqueue_batch():
        global _ACTIVE_BULK_BATCH_ID
        with _BULK_REINDEX_LOCK:
            active_count = (
                store.active_bulk_reindex_count()
                if hasattr(store, "active_bulk_reindex_count")
                else 0
            )
            is_continuation = (
                body.batch_index > 0
                and body.batch_id is not None
                and body.batch_id == _ACTIVE_BULK_BATCH_ID
            )
            if not is_continuation:
                if active_count > 0:
                    raise HTTPException(
                        status_code=409,
                        detail="BULK_REINDEX_ALREADY_RUNNING",
                    )
                _ACTIVE_BULK_BATCH_ID = body.batch_id

            paused = worker.is_paused() if hasattr(worker, "is_paused") else False
            items: list[dict] = []
            for doc in body.documents:
                dumped = doc.model_dump()
                doc_id = str(dumped.pop("id"))
                doc_type = str(dumped.pop("type"))
                owner_id = dumped.pop("owner_id", None)
                visibility = dumped.pop("visibility", "public")
                raw_json = json.dumps(dumped, ensure_ascii=False, default=str)
                items.append(
                    dict(
                        document_type=doc_type,
                        document_id=doc_id,
                        version=body.version,
                        owner_id=str(owner_id) if owner_id is not None else None,
                        visibility=str(visibility) if visibility else "public",
                        source_kind="payload",
                        text=raw_json,
                        title=str(dumped.get("title") or "")[:150] or None,
                    )
                )

            if hasattr(store, "create_bulk"):
                created = store.create_bulk(items, job_type="bulk_reindex")
            else:
                created = []
                for create_kwargs in items:
                    try:
                        created.append(store.create(**create_kwargs, job_type="bulk_reindex"))
                    except TypeError:
                        created.append(store.create(**create_kwargs))

            enqueued = 0
            deduplicated = 0
            job_ids: list[str] = []
            has_pending = False
            for rec, dedup in created:
                job_ids.append(rec.id)
                if dedup:
                    deduplicated += 1
                else:
                    enqueued += 1
                if rec.status == store_mod.PENDING:
                    has_pending = True

            if has_pending and not paused:
                worker.submit("bulk_reindex")

            return {
                "enqueued": enqueued,
                "deduplicated": deduplicated,
                "total": len(job_ids),
                "job_ids": job_ids[:20],
            }

    return await run_in_threadpool(_enqueue_batch)


@router.post("/internal/admin/prune-orphans", include_in_schema=False)
async def admin_prune_orphans(body: schemas.PruneOrphansRequest, request: Request):
    """Remove stale vectors from ai.document_embeddings for closed/deleted jobs or banned users."""
    settings: Settings = request.app.state.settings
    pg_store = recommend_mod.get_pg_store(settings)
    if pg_store is None:
        return {"deleted": 0}
    deleted = await run_in_threadpool(
        pg_store.prune_orphans,
        active_cv_ids=body.active_cv_ids,
        active_jd_ids=body.active_jd_ids,
    )
    return {"deleted": deleted}


@router.post("/internal/admin/debug-score", include_in_schema=False)
async def admin_debug_score(body: schemas.DebugScoreRequest, request: Request):
    """Inspect detailed hybrid match score breakdown between any CV & JD (UC-51.01)."""
    settings: Settings = request.app.state.settings
    cand = dict(body.candidate)
    cand.setdefault("id", "debug_candidate")
    results = await run_in_threadpool(
        recommend_mod.recommend,
        body.query,
        [cand],
        body.direction,
        1,
        None,
        None,
        settings,
    )
    return {"direction": body.direction, "result": results[0] if results else None}