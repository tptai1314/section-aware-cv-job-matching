import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    ollama_model: str
    ollama_timeout_s: int
    max_upload_mb: int
    max_pages: int
    max_llm_chars: int
    ocr_enabled: bool
    ocr_langs: str
    strict_evidence: bool
    allow_legacy_doc: bool
    embed_model: str
    embed_device: str
    log_level: str
    port: int = 8003
    embed_dim: int = 1024
    database_url: str | None = None
    feature_flag_cache_ttl_s: float = 5.0
    chroma_path: str | None = None
    recommend_pool_size: int = 100
    recommend_top_k: int = 10
    recommend_min_score: float = 0.25
    internal_api_key: str | None = None
    # Fail-closed cho production: nếu bật mà chưa có INTERNAL_API_KEY -> chặn mọi
    # request tới /internal/* (design §8). Mặc định tắt để dev/test chạy được.
    internal_api_key_required: bool = False
    # Hàng đợi xử lý file (docs/DESIGN_processing_queue.md §5)
    # worker_enabled mặc định False khi dựng Settings trực tiếp (test không muốn
    # thread nền); load_settings() đặt True theo env (prod bật).
    processing_db_path: str | None = None
    processing_files_dir: str | None = None
    processing_worker_enabled: bool = False
    job_max_attempts: int = 3
    job_stale_seconds: int = 150
    job_poll_interval_s: float = 1.0
    job_retry_base_delay_s: float = 1.0
    # OQ6: khi lần chạy trước đã index xong (doc, version) và text không đổi thì bỏ
    # qua gọi lại LLM + nhúng lại — retry không tốn thêm token/thời gian (§5.2).
    skip_reembed: bool = True
    # UC-44.05: Giới hạn số lượt gọi LLM đồng thời cho AI Match Explanation.
    explain_max_concurrency: int = 2
    # UC-07.07: Chuẩn hóa skill trích từ CV về bảng `public."Skill"` trong DB (Tier 2 BGE-M3).
    # Mặc định False khi dựng Settings trực tiếp (tránh load model nặng trong unit test);
    # load_settings() đặt True cho dev/prod.
    skill_semantic_canonicalize: bool = False
    skill_semantic_threshold: float = 0.82
    # Nhà cung cấp LLM: "ollama" (local) hoặc "gemini" (Google Gemini REST API).
    llm_provider: str = "ollama"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_models: tuple[str, ...] = (
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    )
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"


REQUIRED_ENV = ("OLLAMA_URL", "OLLAMA_MODEL")
SUPPORTED_LLM_PROVIDERS = ("ollama", "gemini")


def _env_int(env: dict, name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(env: dict, name: str, default: bool) -> bool:
    raw = env.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_float(env: dict, name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def load_settings(env: dict | None = None) -> Settings:
    if env is None:
        try:
            from dotenv import load_dotenv
            _env_file = Path(__file__).resolve().parent.parent / ".env"
            if _env_file.is_file():
                load_dotenv(_env_file)
            else:
                load_dotenv()
        except ImportError:
            pass
    env = env if env is not None else os.environ
    llm_provider = (env.get("LLM_PROVIDER", "ollama").strip().lower() or "ollama")
    if llm_provider not in SUPPORTED_LLM_PROVIDERS:
        raise RuntimeError(
            f"unsupported LLM_PROVIDER={llm_provider!r}; expected one of: {', '.join(SUPPORTED_LLM_PROVIDERS)}"
        )

    gemini_api_key = env.get("GEMINI_API_KEY", "").strip() or None
    gemini_model = (
        env.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    )
    raw_fallbacks = env.get(
        "GEMINI_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3-flash-preview"
    )
    gemini_fallback_models = tuple(
        m.strip() for m in raw_fallbacks.split(",") if m.strip()
    )
    gemini_base_url = (
        env.get(
            "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
        )
        .strip()
        .rstrip("/")
        or "https://generativelanguage.googleapis.com/v1beta"
    )

    if llm_provider == "gemini":
        if not gemini_api_key:
            raise RuntimeError("missing required env vars: GEMINI_API_KEY")
        ollama_url = (
            env.get("OLLAMA_URL", "http://127.0.0.1:11434").strip().rstrip("/")
            or "http://127.0.0.1:11434"
        )
        # Keep settings.ollama_model aligned with the active Gemini model so
        # explanation/CV metadata & cache keys record the actual model used.
        ollama_model = gemini_model
    else:
        missing = sorted(
            name for name in REQUIRED_ENV if not env.get(name, "").strip()
        )
        if missing:
            raise RuntimeError(f"missing required env vars: {', '.join(missing)}")
        ollama_url = env["OLLAMA_URL"].strip().rstrip("/")
        ollama_model = env["OLLAMA_MODEL"].strip()

    return Settings(
        ollama_url=ollama_url,
        ollama_model=ollama_model,
        ollama_timeout_s=_env_int(env, "OLLAMA_TIMEOUT_S", 180),
        max_upload_mb=_env_int(env, "MAX_UPLOAD_MB", 10),
        max_pages=_env_int(env, "MAX_PAGES", 20),
        max_llm_chars=_env_int(env, "MAX_LLM_CHARS", 24000),
        ocr_enabled=_env_bool(env, "OCR_ENABLED", False),
        ocr_langs=env.get("OCR_LANGS", "vie+eng").strip() or "vie+eng",
        strict_evidence=_env_bool(env, "STRICT_EVIDENCE", True),
        allow_legacy_doc=_env_bool(env, "ALLOW_LEGACY_DOC", False),
        embed_model=env.get("EMBED_MODEL", "BAAI/bge-m3").strip() or "BAAI/bge-m3",
        embed_device=env.get("EMBED_DEVICE", "cpu").strip() or "cpu",
        log_level=env.get("LOG_LEVEL", "INFO").strip() or "INFO",
        port=_env_int(env, "PORT", 8003),
        embed_dim=max(1, _env_int(env, "EMBED_DIM", 1024)),
        database_url=(
            env.get("DATABASE_URL", "").strip()
            or env.get("DIRECT_URL", "").strip()
            or None
        ),
        feature_flag_cache_ttl_s=max(
            0.0, _env_float(env, "FEATURE_FLAG_CACHE_TTL_S", 5.0)
        ),
        chroma_path=env.get("CHROMA_PATH", "").strip() or None,
        recommend_pool_size=_env_int(env, "RECOMMEND_POOL_SIZE", 100),
        recommend_top_k=_env_int(env, "RECOMMEND_TOP_K", 10),
        recommend_min_score=max(
            0.0, min(1.0, _env_float(env, "RECOMMEND_MIN_SCORE", 0.25))
        ),
        internal_api_key=env.get("INTERNAL_API_KEY", "").strip() or None,
        internal_api_key_required=_env_bool(env, "INTERNAL_API_KEY_REQUIRED", False),
        processing_db_path=env.get("PROCESSING_DB_PATH", "").strip() or None,
        processing_files_dir=env.get("PROCESSING_FILES_DIR", "").strip() or None,
        processing_worker_enabled=_env_bool(env, "PROCESSING_WORKER_ENABLED", True),
        job_max_attempts=max(1, _env_int(env, "JOB_MAX_ATTEMPTS", 3)),
        job_stale_seconds=max(1, _env_int(env, "JOB_STALE_SECONDS", 150)),
        job_poll_interval_s=max(0.01, _env_float(env, "JOB_POLL_INTERVAL_S", 1.0)),
        job_retry_base_delay_s=max(0.0, _env_float(env, "JOB_RETRY_BASE_DELAY_S", 1.0)),
        skip_reembed=_env_bool(env, "PROCESSING_SKIP_REEMBED", True),
        explain_max_concurrency=max(1, _env_int(env, "EXPLAIN_MAX_CONCURRENCY", 2)),
        skill_semantic_canonicalize=_env_bool(env, "SKILL_SEMANTIC_CANONICALIZE", True),
        skill_semantic_threshold=max(
            0.5, min(0.99, _env_float(env, "SKILL_SEMANTIC_THRESHOLD", 0.82))
        ),
        llm_provider=llm_provider,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        gemini_fallback_models=gemini_fallback_models,
        gemini_base_url=gemini_base_url,
    )