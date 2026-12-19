from app import normalize


def test_normalize_date_full():
    assert normalize.normalize_date("2022-03") == "2022-03"
    assert normalize.normalize_date("03/2022") == "2022-03"
    assert normalize.normalize_date("03-2022") == "2022-03"
    assert normalize.normalize_date("05.2023") == "2023-05"
    assert normalize.normalize_date("Mar 2022") == "2022-03"
    assert normalize.normalize_date("Tháng 3/2022") == "2022-03"
    assert normalize.normalize_date("Tháng 5 2023") == "2023-05"
    assert normalize.normalize_date("Tháng 3 năm 2022") == "2022-03"
    assert normalize.normalize_date("T5/2023") == "2023-05"
    assert normalize.normalize_date("T05-2023") == "2023-05"
    assert normalize.normalize_date("2022") == "2022"


def test_normalize_date_invalid():
    assert normalize.normalize_date("không rõ") is None
    assert normalize.normalize_date("") is None
    assert normalize.normalize_date(None) is None
    assert normalize.normalize_date("13/2022") is None  # tháng 13 -> không suy diễn
    assert normalize.normalize_date("13-2022") is None


def test_is_current_marker():
    assert normalize.is_current_marker("Present")
    assert normalize.is_current_marker("Currently")
    assert normalize.is_current_marker("ongoing")
    assert normalize.is_current_marker("Hiện tại")
    assert normalize.is_current_marker("hien tai")
    assert normalize.is_current_marker("Hiện nay")
    assert normalize.is_current_marker("nay")
    assert normalize.is_current_marker("đến nay")
    assert normalize.is_current_marker("den nay")
    assert normalize.is_current_marker("dang lam")
    assert normalize.is_current_marker("2022-03") is False


def test_dedupe_skills_case_insensitive():
    rows = [{"name": "React"}, {"name": "  react "}, {"name": "Vue"}]
    out = normalize.dedupe_skills(rows)
    assert [r["name"] for r in out] == ["React", "Vue"]


def test_dedupe_technologies():
    assert normalize.dedupe_technologies(["React", " React ", "React Native"]) == ["React", "React Native"]


def test_check_evidence_verbatim():
    skills = [{"name": "React", "confidence": 0.9, "evidence": "3 years building React apps"}]
    cv = "Worked 3 years building React apps and 1 in Vue."
    assert normalize.check_evidence(skills, cv, False) == []
    assert skills[0]["confidence"] == 0.9


def test_check_evidence_missing_lowers_confidence():
    skills = [{"name": "GraphQL", "confidence": 0.9, "evidence": "used GraphQL at Acme"}]
    cv = "Built frontend with Vue."
    assert normalize.check_evidence(skills, cv, False) == []
    assert skills[0]["confidence"] <= 0.3


def test_check_evidence_missing_strict_drops():
    skills = [{"name": "GraphQL", "confidence": 0.9, "evidence": "used GraphQL at Acme"}]
    assert normalize.check_evidence(skills, "Built frontend with Vue.", True) == ["GraphQL"]
    assert skills == []


def test_check_evidence_punctuation_and_unicode_tolerant_bilingual():
    # NFD vs NFC Vietnamese accents + minor punctuation diffs must NOT drop real skills
    import unicodedata

    cv_nfc = "Kỹ năng: Thiết kế đồ họa, React, Node.js. Kinh nghiệm 3 năm xây dựng hệ thống web."
    ev_nfd = unicodedata.normalize("NFD", "Thiết kế đồ họa.")
    skills = [
        {"name": "Graphic Design", "confidence": 0.9, "evidence": ev_nfd},
        {"name": "React", "confidence": 0.85, "evidence": "React - Node.js"},
        # Empty evidence but literal skill name appears in CV -> kept & backfilled
        {"name": "Node.js", "confidence": 0.8, "evidence": None},
        # Hallucinated skill with empty evidence -> MUST be dropped in strict mode
        {"name": "Kubernetes", "confidence": 0.9, "evidence": None},
    ]
    dropped = normalize.check_evidence(skills, cv_nfc, True)
    assert dropped == ["Kubernetes"]
    assert [s["name"] for s in skills] == ["Graphic Design", "React", "Node.js"]
    assert skills[2]["evidence"] == "Node.js"


def test_clamp_warns():
    warnings = []
    items = [{"n": i} for i in range(5)]
    out = normalize.clamp(items, 3, warnings, "skills")
    assert len(out) == 3
    assert warnings == ["LIMIT_SKILLS_TRIMMED"]