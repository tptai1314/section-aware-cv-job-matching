from app.llm import OllamaClient


def test_parse_json_plain():
    assert OllamaClient._parse_json('{"a": 1}') == {"a": 1}


def test_parse_json_code_fence():
    assert OllamaClient._parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_with_prose():
    done = OllamaClient._parse_json('Đây là kết quả:\n{"skills": [], "summary": null}')
    assert done == {"skills": [], "summary": None}


def test_parse_json_invalid():
    assert OllamaClient._parse_json("just text, no json") is None
    assert OllamaClient._parse_json("") is None


def test_ping_unreachable():
    from app.config import Settings

    settings = Settings(
        ollama_url="http://127.0.0.1:59999",
        ollama_model="qwen3:4b",
        ollama_timeout_s=2,
        max_upload_mb=10,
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
    client = OllamaClient(settings)
    assert client.ping() is False
    client.close()


def test_load_settings_gemini_provider():
    import pytest
    from app.config import load_settings

    # Missing GEMINI_API_KEY fails fast
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        load_settings({"LLM_PROVIDER": "gemini"})

    # Valid Gemini config does not require OLLAMA_URL / OLLAMA_MODEL
    s = load_settings(
        {
            "LLM_PROVIDER": "gemini",
            "GEMINI_API_KEY": "test-key-123",
            "GEMINI_MODEL": "gemini-2.5-flash",
        }
    )
    assert s.llm_provider == "gemini"
    assert s.gemini_api_key == "test-key-123"
    assert s.gemini_model == "gemini-2.5-flash"
    assert s.ollama_model == "gemini-2.5-flash"


def test_gemini_chat_and_ping_with_mock_transport():
    import json
    import httpx
    from app.config import Settings

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["api_key"] = request.headers.get("x-goog-api-key")
        if request.method == "GET":
            return httpx.Response(200, json={"name": "models/gemini-2.5-flash"})
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": '{"summary": "Strong match", "skills": ["React"]}'}]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 35},
            },
        )

    settings = Settings(
        ollama_url="http://127.0.0.1:11434",
        ollama_model="gemini-2.5-flash",
        ollama_timeout_s=10,
        max_upload_mb=10,
        max_pages=20,
        max_llm_chars=24000,
        ocr_enabled=False,
        ocr_langs="vie+eng",
        strict_evidence=True,
        allow_legacy_doc=False,
        embed_model="BAAI/bge-m3",
        embed_device="cpu",
        log_level="INFO",
        llm_provider="gemini",
        gemini_api_key="AIza-fake-test",
        gemini_model="gemini-2.5-flash",
        gemini_base_url="https://generativelanguage.googleapis.com/v1beta",
    )
    client = OllamaClient(settings)
    client._client = httpx.Client(
        base_url=settings.gemini_base_url,
        transport=httpx.MockTransport(handler),
    )

    assert client.ping() is True
    assert captured["path"].endswith("/models/gemini-2.5-flash")
    assert captured["api_key"] == "AIza-fake-test"

    result = client.chat("system prompt", "user prompt")
    assert result == {"summary": "Strong match", "skills": ["React"]}
    assert captured["path"].endswith("/models/gemini-2.5-flash:generateContent")
    assert captured["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert captured["body"]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert client.last_usage == {"prompt_tokens": 120, "completion_tokens": 35}
    client.close()


def test_gemini_35_flash_uses_minimal_thinking_level():
    import httpx
    import json
    from app.config import Settings

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": '{"skills": ["NestJS"]}'}]}}
                ],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 12},
            },
        )

    settings = Settings(
        ollama_url="http://127.0.0.1:11434",
        ollama_model="gemini-3.5-flash",
        ollama_timeout_s=10,
        max_upload_mb=1,
        max_pages=10,
        max_llm_chars=8000,
        ocr_enabled=False,
        ocr_langs="eng",
        strict_evidence=True,
        allow_legacy_doc=False,
        embed_model="BAAI/bge-m3",
        embed_device="cpu",
        log_level="INFO",
        llm_provider="gemini",
        gemini_api_key="AIza-fake-test",
        gemini_model="gemini-3.5-flash",
    )
    client = OllamaClient(settings)
    client._client = httpx.Client(
        base_url=settings.gemini_base_url,
        transport=httpx.MockTransport(handler),
    )

    result = client.chat("system prompt", "user prompt")
    assert result == {"skills": ["NestJS"]}
    assert captured["body"]["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "MINIMAL"
    }
    client.close()


def test_gemini_falls_back_on_429_quota_error():
    import httpx
    from app.config import Settings

    called_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_paths.append(request.url.path)
        if "gemini-3.5-flash:" in request.url.path:
            return httpx.Response(429, json={"error": {"code": 429, "message": "Quota exceeded"}})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": '{"skills": ["TypeScript"]}'}]}}
                ],
                "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 10},
            },
        )

    settings = Settings(
        ollama_url="http://127.0.0.1:11434",
        ollama_model="gemini-3.5-flash",
        ollama_timeout_s=10,
        max_upload_mb=1,
        max_pages=10,
        max_llm_chars=8000,
        ocr_enabled=False,
        ocr_langs="eng",
        strict_evidence=True,
        allow_legacy_doc=False,
        embed_model="BAAI/bge-m3",
        embed_device="cpu",
        log_level="INFO",
        llm_provider="gemini",
        gemini_api_key="AIza-fake-test",
        gemini_model="gemini-3.5-flash",
        gemini_fallback_models=("gemini-3.1-flash-lite",),
    )
    client = OllamaClient(settings)
    client._client = httpx.Client(
        base_url=settings.gemini_base_url,
        transport=httpx.MockTransport(handler),
    )

    result = client.chat("system prompt", "user prompt")
    assert result == {"skills": ["TypeScript"]}
    assert client.last_model == "gemini-3.1-flash-lite"
    assert len(called_paths) == 2
    assert called_paths[0].endswith("/models/gemini-3.5-flash:generateContent")
    assert called_paths[1].endswith("/models/gemini-3.1-flash-lite:generateContent")
    client.close()