
from pydantic import SecretStr

from backend.app.core.config import Settings
from backend.app.llm import GeminiProvider, OllamaProvider
from backend.app.llm import llm_factory
from unittest.mock import patch

from backend.app.llm.fallback_provider import FallbackLLMProvider


def test_hybrid_factory_creates_fallback_provider():
    config = make_settings(provider="hybrid")

    with (
        patch.object(llm_factory, "GeminiProvider") as gemini_mock,
        patch.object(llm_factory, "OllamaProvider") as ollama_mock,
    ):
        provider = llm_factory.create_llm_provider(config)

    assert isinstance(provider, FallbackLLMProvider)
    gemini_mock.assert_called_once()
    ollama_mock.assert_called_once()


def test_hybrid_factory_does_not_create_ollama_when_fallback_disabled():
    config = make_settings(provider="hybrid")
    config.LLM_FALLBACK_ENABLED = False

    with (
        patch.object(llm_factory, "GeminiProvider") as gemini_mock,
        patch.object(llm_factory, "OllamaProvider") as ollama_mock,
    ):
        provider = llm_factory.create_llm_provider(config)

    gemini_mock.assert_called_once()
    ollama_mock.assert_not_called()
    assert provider is gemini_mock.return_value


def make_settings(
    provider: str = "gemini",
    api_key: str | None = "test-gemini-key",
) -> Settings:
    """Create isolated settings without reading the real .env file."""

    return Settings(
        _env_file=None,
        DATABASE_PASSWORD=SecretStr("test-database-password"),
        JWT_SECRET_KEY=SecretStr("test-jwt-secret"),
        LLM_PROVIDER=provider,
        LLM_MODEL="test-model",
        LLM_TIMEOUT_SECONDS=30,
        GEMINI_API_KEY=SecretStr(api_key) if api_key is not None else None,
        OLLAMA_HOST="http://localhost:11434",
        GEMINI_MODEL="test-model",
        OLLAMA_MODEL="test-model",
    )


def test_factory_creates_gemini_provider():
    config = make_settings(provider="gemini")

    provider = llm_factory.create_llm_provider(config)

    assert isinstance(provider, GeminiProvider)
    assert provider.model == "test-model"


def test_factory_creates_ollama_provider():
    config = make_settings(provider="ollama")

    provider = llm_factory.create_llm_provider(config)

    assert isinstance(provider, OllamaProvider)
    assert provider.model == "test-model"


def test_factory_rejects_missing_gemini_api_key():
    config = make_settings(
        provider="gemini",
        api_key=None,
    )

    try:
        llm_factory.create_llm_provider(config)
        assert False, "Expected ValueError for missing Gemini API key"
    except ValueError as exc:
        assert "GEMINI_API_KEY is required" in str(exc)


def test_factory_passes_configured_ollama_host():
    config = make_settings(provider="ollama")
    config.OLLAMA_HOST = "http://127.0.0.1:11434"

    provider = llm_factory.create_llm_provider(config)

    assert isinstance(provider, OllamaProvider)
    assert provider.client is not None
