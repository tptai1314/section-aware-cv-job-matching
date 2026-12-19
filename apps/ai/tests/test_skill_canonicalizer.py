"""Unit tests for DB-backed skill canonicalization (PostgreSQL `public."Skill"` + BGE-M3)."""

from contextlib import contextmanager

from app import normalize as norm_mod
from app import routes as routes_mod
from app import skill_canonicalizer as canon_mod
from app.config import Settings

SAMPLE_DB_SKILLS = [
    {"id": 1, "name": "React", "slug": "react", "description": "[frontend] React - Aliases: reactjs, react.js"},
    {"id": 2, "name": "Node.js", "slug": "nodejs", "description": "[backend] Node.js - Aliases: node, node js"},
    {"id": 3, "name": "Graphic Design", "slug": "graphic_design", "description": "[design_creative] Graphic Design"},
    {"id": 4, "name": "Financial Accounting", "slug": "financial_accounting", "description": None},
    {"id": 5, "name": "Tax Accounting & Vietnamese Tax Laws", "slug": "tax_accounting", "description": None},
    {"id": 6, "name": "Project Management (PMP / Prince2)", "slug": "project_management_general", "description": None},
    {"id": 7, "name": "JavaScript", "slug": "javascript", "description": "[language] JavaScript - Aliases: js"},
]


def _make_settings(**overrides) -> Settings:
    base = dict(
        ollama_url="http://ollama:11434",
        ollama_model="qwen3:4b",
        ollama_timeout_s=5,
        max_upload_mb=1,
        max_pages=20,
        max_llm_chars=24000,
        ocr_enabled=False,
        ocr_langs="vie+eng",
        strict_evidence=True,
        allow_legacy_doc=False,
        embed_model="BAAI/bge-m3",
        embed_device="cpu",
        log_level="INFO",
    )
    base.update(overrides)
    return Settings(**base)


def _mock_db_connect(rows):
    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql):
            assert 'FROM public."Skill"' in sql
            assert '"deletedAt" IS NULL' in sql

        def fetchall(self):
            return list(rows)

    class _FakeConn:
        def cursor(self):
            return _FakeCursor()

    @contextmanager
    def _connect(_url: str):
        yield _FakeConn()

    return _connect


def test_tier1_maps_against_live_db_skills_and_vietnamese_aliases():
    skills = [
        {"name": "ReactJS", "proficiency_level": 7, "confidence": 0.9, "evidence": "ReactJS"},
        {"name": "Node JS", "proficiency_level": 6, "confidence": 0.8, "evidence": "Node JS"},
        {"name": "Thiết kế đồ họa", "proficiency_level": 8, "confidence": 0.85, "evidence": "Thiết kế đồ họa"},
        {"name": "ke toan tong hop", "proficiency_level": 7, "confidence": 0.8, "evidence": "kế toán tổng hợp"},
        {"name": "Kế toán thuế", "proficiency_level": 8, "confidence": 0.9, "evidence": "Kế toán thuế"},
        {"name": "Quản lý dự án", "proficiency_level": 6, "confidence": 0.75, "evidence": "Quản lý dự án"},
        # Not present in SAMPLE_DB_SKILLS -> must NOT invent a skill from static JSON
        {"name": "Quảng cáo Facebook", "proficiency_level": 5, "confidence": 0.7, "evidence": "Quảng cáo Facebook"},
    ]
    out = canon_mod.canonicalize_skills(
        skills,
        settings=_make_settings(),
        catalog_skills=SAMPLE_DB_SKILLS,
    )
    names = [s["name"] for s in out]
    assert names[0] == "React"
    assert names[1] == "Node.js"
    assert names[2] == "Graphic Design"
    assert names[3] == "Financial Accounting"
    assert names[4] == "Tax Accounting & Vietnamese Tax Laws"
    assert names[5] == "Project Management (PMP / Prince2)"
    # Facebook Ads is absent from SAMPLE_DB_SKILLS so it remains untouched
    assert names[6] == "Quảng cáo Facebook"
    # Original Vietnamese evidence must be preserved verbatim
    assert out[2]["evidence"] == "Thiết kế đồ họa"


def test_normalize_cv_queries_postgres_skill_table_and_dedupes(monkeypatch):
    canon_mod.reset_cache()
    monkeypatch.setattr(canon_mod, "connect", _mock_db_connect(SAMPLE_DB_SKILLS))

    cv_text = "Kinh nghiệm 3 năm Thiết kế đồ họa, sử dụng React và ReactJS từ Tháng 5 2023 đến nay."
    data = {
        "is_valid_cv": True,
        "skills": [
            {"name": "Thiết kế đồ họa", "proficiency_level": 8, "confidence": 0.9, "evidence": "Thiết kế đồ họa"},
            {"name": "React", "proficiency_level": 6, "confidence": 0.7, "evidence": "React"},
            {"name": "ReactJS", "proficiency_level": 9, "confidence": 0.95, "evidence": "ReactJS"},
        ],
        "experience": [
            {
                "title": "Lập trình viên",
                "company": "ABC",
                "start_date": "Tháng 5 2023",
                "end_date": "đến nay",
                "description": "Phát triển web",
            }
        ],
        "education": [],
        "projects": [],
        "summary": "Lập trình viên Frontend",
    }
    warnings = []
    out = routes_mod.normalize_cv(
        data,
        cv_text,
        _make_settings(database_url="postgresql://mock/db"),
        warnings,
    )
    by_name = {s["name"]: s for s in out["skills"]}
    assert "Graphic Design" in by_name
    assert by_name["Graphic Design"]["evidence"] == "Thiết kế đồ họa"
    assert "React" in by_name
    assert len(out["skills"]) == 2
    assert by_name["React"]["proficiency_level"] == 9
    assert by_name["React"]["confidence"] == 0.95
    assert out["experience"][0]["start_date"] == "2023-05"
    assert out["experience"][0]["is_current"] is True
    canon_mod.reset_cache()


def test_tier2_semantic_fallback_and_conflict_guard():
    def fake_embed(texts: list[str]) -> list[list[float]]:
        vecs = []
        for t in texts:
            low = t.lower()
            if "graphic design" in low or "mỹ thuật ứng dụng" in low:
                vecs.append([1.0, 0.0, 0.0])
            elif "javascript" in low or "java spring boot custom" in low:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return vecs

    skills = [
        {"name": "Mỹ thuật ứng dụng", "proficiency_level": 7, "confidence": 0.8, "evidence": "Mỹ thuật ứng dụng"},
        {"name": "Java Spring Boot Custom", "proficiency_level": 8, "confidence": 0.9, "evidence": "Java"},
    ]
    out = canon_mod.canonicalize_skills(
        skills,
        settings=_make_settings(skill_semantic_canonicalize=True, skill_semantic_threshold=0.82),
        catalog_skills=SAMPLE_DB_SKILLS,
        embed_fn=fake_embed,
    )
    assert out[0]["name"] == "Graphic Design"
    # Conflict guard must prevent Java* from being mapped to JavaScript
    assert out[1]["name"] != "JavaScript"


def test_canonicalize_is_noop_without_database_url():
    skills = [{"name": "ReactJS", "proficiency_level": 7, "confidence": 0.9, "evidence": "ReactJS"}]
    out = canon_mod.canonicalize_skills(skills, settings=_make_settings(database_url=None))
    assert out[0]["name"] == "ReactJS"


def test_normalize_date_vietnamese_without_slash():
    assert norm_mod.normalize_date("Tháng 5 2023") == "2023-05"
    assert norm_mod.normalize_date("Tháng 12, 2024") == "2024-12"
    assert norm_mod.normalize_date("Tháng 3 năm 2022") == "2022-03"
