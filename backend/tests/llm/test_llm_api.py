
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

from backend.app import main
from backend.app.core.exceptions import (
    LLMProviderRateLimitError,
    LLMProviderUnavailableError,
)

def create_mock_provider():
    provider = MagicMock()
    provider.generate = AsyncMock(
        return_value="RAG retrieves relevant information."
    )
    provider.close = AsyncMock()
    provider.model = "test-model"
    return provider


def test_llm_generate_endpoint(monkeypatch):
    provider = create_mock_provider()

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/llm/generate",
            json={
                "prompt": "Explain RAG",
                "temperature": 0.2,
                "max_output_tokens": 100,
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["response"] == (
        "RAG retrieves relevant information."
    )
    assert data["provider"] == "MagicMock"
    assert data["model"] == "test-model"

    provider.generate.assert_awaited_once()
    provider.close.assert_awaited_once()


def test_llm_generate_rejects_empty_prompt(monkeypatch):
    provider = create_mock_provider()

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/llm/generate",
            json={"prompt": ""},
        )

    assert response.status_code == 422
    provider.generate.assert_not_awaited()
    provider.close.assert_awaited_once()


def test_llm_generate_returns_503_when_provider_unavailable(
    monkeypatch,
):
    provider = create_mock_provider()
    provider.generate.side_effect = LLMProviderUnavailableError()

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/llm/generate",
            json={"prompt": "Explain RAG"},
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == (
        "LLM_PROVIDER_UNAVAILABLE"
    )
    provider.close.assert_awaited_once()


def test_llm_generate_returns_429_when_provider_rate_limited(
    monkeypatch,
):
    provider = create_mock_provider()
    provider.generate.side_effect = LLMProviderRateLimitError()

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/llm/generate",
            json={"prompt": "Explain RAG"},
        )

    assert response.status_code == 429
    assert response.json()["error"]["code"] == (
        "LLM_PROVIDER_RATE_LIMITED"
    )
    provider.close.assert_awaited_once()