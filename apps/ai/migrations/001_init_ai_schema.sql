-- 001_init_ai_schema.sql
-- Unified PostgreSQL + pgvector schema for Frevia AI Matching (BAAI/bge-m3, 1024-dim)
-- Covers UC-44.01..UC-44.07 and UC-51.01..UC-51.04

CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS ai;

-- ============================================================
-- 1. Vector & Structured Payload Store (replaces Chroma + JSONL)
--    UC-44.01, UC-44.03, UC-51.04
-- ============================================================
CREATE TABLE IF NOT EXISTS ai.document_embeddings (
    doc_type           TEXT NOT NULL CHECK (doc_type IN ('cv', 'jd')),
    doc_id             TEXT NOT NULL,
    entity_id          INTEGER,
    owner_id           TEXT,
    visibility         TEXT NOT NULL DEFAULT 'public',
    title              TEXT,
    content_hash       TEXT NOT NULL DEFAULT '',
    version            INTEGER NOT NULL DEFAULT 1,
    embed_model        TEXT NOT NULL DEFAULT 'BAAI/bge-m3',
    embedding          vector(1024),
    section_embeddings JSONB NOT NULL DEFAULT '{}'::jsonb,
    payload            JSONB NOT NULL DEFAULT '{}'::jsonb,
    status             TEXT NOT NULL DEFAULT 'READY',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (doc_type, doc_id)
);

CREATE INDEX IF NOT EXISTS idx_ai_doc_emb_entity
    ON ai.document_embeddings (doc_type, entity_id);

CREATE INDEX IF NOT EXISTS idx_ai_doc_emb_status
    ON ai.document_embeddings (doc_type, status);

CREATE INDEX IF NOT EXISTS idx_ai_doc_emb_hnsw
    ON ai.document_embeddings
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- ============================================================
-- 2. Async Processing Queue (replaces SQLite processing.db)
--    UC-44.02, UC-44.04, UC-44.06, UC-51.01, UC-51.04
-- ============================================================
CREATE TABLE IF NOT EXISTS ai.processing_jobs (
    id              TEXT PRIMARY KEY,
    job_type        TEXT NOT NULL DEFAULT 'index_doc', -- index_doc | parse_cv | refresh_match | bulk_reindex
    document_type   TEXT NOT NULL CHECK (document_type IN ('cv', 'jd', 'system')),
    document_id     TEXT NOT NULL,
    version         INTEGER NOT NULL DEFAULT 1,
    status          TEXT NOT NULL DEFAULT 'PENDING'
                    CHECK (status IN ('PENDING', 'PROCESSING', 'READY', 'FAILED', 'CANCELLED')),
    step            TEXT NOT NULL DEFAULT 'RECEIVED',
    progress        INTEGER NOT NULL DEFAULT 5 CHECK (progress >= 0 AND progress <= 100),
    attempt_count   INTEGER NOT NULL DEFAULT 0,
    next_attempt_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    last_error      TEXT,
    content_hash    TEXT,
    source_kind     TEXT NOT NULL DEFAULT 'text',
    source_ref      TEXT,
    text            TEXT,
    title           TEXT,
    owner_id        TEXT,
    visibility      TEXT,
    warnings        JSONB NOT NULL DEFAULT '[]'::jsonb,
    meta            JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      DOUBLE PRECISION NOT NULL,
    updated_at      DOUBLE PRECISION NOT NULL,
    started_at      DOUBLE PRECISION,
    finished_at     DOUBLE PRECISION,
    duration_ms     INTEGER
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_ai_processing_jobs_doc
    ON ai.processing_jobs (document_type, document_id, version);

CREATE INDEX IF NOT EXISTS idx_ai_processing_jobs_poll
    ON ai.processing_jobs (status, next_attempt_at, created_at);

CREATE INDEX IF NOT EXISTS idx_ai_processing_jobs_doc_latest
    ON ai.processing_jobs (document_type, document_id, version DESC);

-- ============================================================
-- 3. Versioned AI Match Explanations Cache (UC-44.05)
-- ============================================================
CREATE TABLE IF NOT EXISTS ai.match_explanations (
    id                BIGSERIAL PRIMARY KEY,
    source_type       TEXT NOT NULL CHECK (source_type IN ('cv', 'jd')),
    source_id         TEXT NOT NULL,
    source_version    TEXT NOT NULL DEFAULT '1',
    target_type       TEXT NOT NULL CHECK (target_type IN ('cv', 'jd')),
    target_id         TEXT NOT NULL,
    target_version    TEXT NOT NULL DEFAULT '1',
    ready             BOOLEAN NOT NULL DEFAULT TRUE,
    summary           TEXT,
    claims            JSONB NOT NULL DEFAULT '[]'::jsonb,
    fallback_reason   TEXT,
    model_name        TEXT NOT NULL DEFAULT 'qwen3:4b',
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    duration_ms       INTEGER NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (source_type, source_id, source_version, target_type, target_id, target_version)
);

CREATE INDEX IF NOT EXISTS idx_ai_match_explanations_lookup
    ON ai.match_explanations (source_type, source_id, target_type, target_id);

-- ============================================================
-- 4. User Dismissed Recommendations (UC-44.07)
-- ============================================================
CREATE TABLE IF NOT EXISTS ai.match_dismissals (
    id          BIGSERIAL PRIMARY KEY,
    user_id     INTEGER NOT NULL,
    target_type TEXT NOT NULL CHECK (target_type IN ('cv', 'jd')),
    target_id   INTEGER NOT NULL,
    reason      TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, target_type, target_id)
);

CREATE INDEX IF NOT EXISTS idx_ai_match_dismissals_user
    ON ai.match_dismissals (user_id, target_type);

-- ============================================================
-- 5. AI Feature Kill Switches (UC-51.02)
-- ============================================================
CREATE TABLE IF NOT EXISTS ai.feature_flags (
    feature_key  TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    is_enabled   BOOLEAN NOT NULL DEFAULT TRUE,
    reason       TEXT,
    updated_by   INTEGER,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO ai.feature_flags (feature_key, display_name, is_enabled) VALUES
    ('parse_cv',                'Parse & Apply CV',         TRUE),
    ('best_matches',            'View Best Matches',        TRUE),
    ('recommended_freelancers', 'Recommended Freelancers',  TRUE),
    ('match_explanation',       'AI Match Explanation',     TRUE)
ON CONFLICT (feature_key) DO NOTHING;

-- ============================================================
-- 6. AI Usage & Error Logs (UC-51.03)
-- ============================================================
CREATE TABLE IF NOT EXISTS ai.usage_logs (
    id                BIGSERIAL PRIMARY KEY,
    feature_key       TEXT NOT NULL,
    source            TEXT NOT NULL DEFAULT 'api' CHECK (source IN ('api', 'worker')),
    model_name        TEXT,
    status            TEXT NOT NULL DEFAULT 'SUCCESS'
                      CHECK (status IN ('SUCCESS', 'ERROR', 'TIMEOUT', 'BLOCKED_KILL_SWITCH')),
    cache_hit         BOOLEAN NOT NULL DEFAULT FALSE,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    latency_ms        INTEGER NOT NULL DEFAULT 0,
    error_code        TEXT,
    error_message     TEXT,
    user_id           INTEGER,
    entity_ref        TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ai_usage_logs_created_at
    ON ai.usage_logs (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_ai_usage_logs_feature_status
    ON ai.usage_logs (feature_key, status, created_at DESC);
