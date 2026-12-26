from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.core.exceptions import LLMProviderUnavailableError


def create_mock_provider():
    provider = MagicMock()
    provider.close = AsyncMock()
    provider.model = "test-model"
    return provider


def create_agent_result(
    status="answered",
    evidence_found=True,
):
    sources = []

    if evidence_found:
        sources = [
            {
                "source_id": "S1",
                "document_id": "document-123",
                "chunk_id": 41,
                "filename": "vpn_troubleshooting.md",
                "chunk_index": 0,
                "page_number": None,
                "similarity_score": 0.62,
            }
        ]

    return {
        "request_category": "network",
        "answer": (
            "Restart the approved VPN client. [S1]"
            if evidence_found
            else "Insufficient evidence was found."
        ),
        "sources": sources,
        "evidence_found": evidence_found,
        "status": status,
        "escalation_reason": (
            None
            if status == "answered"
            else "No usable evidence was found."
        ),
        "provider": "TestProvider" if evidence_found else None,
        "model": "test-model" if evidence_found else None,
    }


def configure_test_agent(monkeypatch, result=None, error=None):
    provider = create_mock_provider()

    graph = SimpleNamespace(
        ainvoke=AsyncMock(return_value=result)
    )

    if error is not None:
        graph.ainvoke.side_effect = error

    # Mock LLM provider initialization.
    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    # Mock MCP manager initialization.
    mcp_manager = MagicMock()
    mcp_manager.close = AsyncMock()

    monkeypatch.setattr(
        main,
        "MCPClientManager",
        lambda: mcp_manager,
    )

    # Mock PostgreSQL checkpoint resources.
    checkpoint_pool = MagicMock()
    checkpoint_pool.close = AsyncMock()

    checkpointer = MagicMock()

    async def fake_create_checkpoint_resources():
        return checkpoint_pool, checkpointer

    monkeypatch.setattr(
        main,
        "create_checkpoint_resources",
        fake_create_checkpoint_resources,
    )

    # Mock graph compilation.
    monkeypatch.setattr(
        main,
        "build_support_agent",
        lambda checkpointer: graph,
    )

    return provider, graph

def test_agent_api_returns_successful_answer(monkeypatch):
    result = create_agent_result()

    provider, graph = configure_test_agent(
        monkeypatch,
        result=result,
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/agent/run",
            json={
                "question": "How do I troubleshoot my VPN?",
                "top_k": 5,
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["request_category"] == "network"
    assert data["status"] == "answered"
    assert data["evidence_found"] is True
    assert data["sources"][0]["source_id"] == "S1"
    assert data["provider"] == "TestProvider"

    graph.ainvoke.assert_awaited_once()
    provider.close.assert_awaited_once()


def test_agent_api_returns_escalation(monkeypatch):
    result = create_agent_result(
        status="escalated",
        evidence_found=False,
    )

    provider, graph = configure_test_agent(
        monkeypatch,
        result=result,
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/agent/run",
            json={
                "question": "How do I configure an undocumented system?"
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "escalated"
    assert data["evidence_found"] is False
    assert data["sources"] == []
    assert data["escalation_reason"] is not None

    graph.ainvoke.assert_awaited_once()
    provider.close.assert_awaited_once()


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "How do I troubleshoot VPN?", "top_k": 0},
        {"question": "How do I troubleshoot VPN?", "top_k": 21},
    ],
)
def test_agent_api_rejects_invalid_requests(
    monkeypatch,
    payload,
):
    provider, graph = configure_test_agent(
        monkeypatch,
        result=create_agent_result(),
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/agent/run",
            json=payload,
        )

    assert response.status_code == 422
    graph.ainvoke.assert_not_awaited()
    provider.close.assert_awaited_once()


def test_agent_api_returns_503_when_llm_unavailable(
    monkeypatch,
):
    provider, graph = configure_test_agent(
        monkeypatch,
        error=LLMProviderUnavailableError(),
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/agent/run",
            json={
                "question": "How do I troubleshoot my VPN?"
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == (
        "LLM_PROVIDER_UNAVAILABLE"
    )

    graph.ainvoke.assert_awaited_once()
    provider.close.assert_awaited_once()