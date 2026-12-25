
from unittest.mock import AsyncMock, MagicMock

import pytest

from fastapi.testclient import TestClient

from backend.app import main
from backend.app.core.exceptions import (
    LLMProviderUnavailableError,
)
from backend.app.rag.generation import answer_service
from backend.app.rag.schemas.retrieval import RetrievedChunk


def create_mock_provider():
    provider = MagicMock()

    provider.generate = AsyncMock(
        return_value=(
            "Verify your internet connection and restart "
            "the VPN client. [S1]"
        )
    )

    provider.close = AsyncMock()
    provider.model = "test-model"
    provider.last_provider = "TestProvider"

    return provider


def create_retrieved_chunk():
    return RetrievedChunk(
        document_id="test-document-id",
        chunk_id=101,
        source_filename="vpn_troubleshooting.md",
        chunk_index=0,
        content=(
            "Verify that your internet connection works. "
            "Restart the VPN client if the connection fails."
        ),
        page_number=None,
        cosine_distance=0.25,
        similarity_score=0.75,
        metadata={},
    )


def test_answer_endpoint_returns_grounded_answer(monkeypatch):
    provider = create_mock_provider()
    chunk = create_retrieved_chunk()

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    monkeypatch.setattr(
        answer_service,
        "retrieve_similar_chunks",
        lambda **kwargs: [chunk],
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/answers/ask",
            json={
                "question": "How do I troubleshoot my VPN?",
                "top_k": 5,
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["evidence_found"] is True
    assert data["answer"] == (
        "Verify your internet connection and restart "
        "the VPN client. [S1]"
    )

    assert data["provider"] == "TestProvider"
    assert data["model"] == "test-model"

    assert len(data["sources"]) == 1
    assert data["sources"][0]["source_id"] == "S1"
    assert data["sources"][0]["filename"] == (
        "vpn_troubleshooting.md"
    )

    provider.generate.assert_awaited_once()
    provider.close.assert_awaited_once()


def test_answer_endpoint_abstains_without_evidence(monkeypatch):
    provider = create_mock_provider()

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    monkeypatch.setattr(
        answer_service,
        "retrieve_similar_chunks",
        lambda **kwargs: [],
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/answers/ask",
            json={
                "question": "How do I troubleshoot my VPN?",
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["evidence_found"] is False
    assert data["sources"] == []
    assert "could not find relevant information" in (
        data["answer"].lower()
    )

    provider.generate.assert_not_awaited()
    provider.close.assert_awaited_once()


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "Explain VPN", "top_k": 0},
        {"question": "Explain VPN", "top_k": 21},
    ],
)
def test_answer_endpoint_rejects_invalid_requests(
    monkeypatch,
    payload,
):
    provider = create_mock_provider()

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/answers/ask",
            json=payload,
        )

    assert response.status_code == 422
    provider.generate.assert_not_awaited()
    provider.close.assert_awaited_once()


def test_answer_endpoint_returns_503_when_llm_unavailable(
    monkeypatch,
):
    provider = create_mock_provider()

    provider.generate.side_effect = (
        LLMProviderUnavailableError()
    )

    chunk = create_retrieved_chunk()

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    monkeypatch.setattr(
        answer_service,
        "retrieve_similar_chunks",
        lambda **kwargs: [chunk],
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/answers/ask",
            json={
                "question": "How do I troubleshoot my VPN?",
            },
        )

    assert response.status_code == 503

    data = response.json()

    assert data["error"]["code"] == (
        "LLM_PROVIDER_UNAVAILABLE"
    )

    provider.generate.assert_awaited_once()
    provider.close.assert_awaited_once()
