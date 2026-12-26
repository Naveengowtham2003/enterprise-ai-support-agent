
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.app import main
from backend.app.db.dependencies import get_db


@pytest.fixture
def mcp_integration_client(
    monkeypatch,
    test_engine,
):
    """
    Start FastAPI with:
    - A real MCP client manager.
    - A real MCP stdio subprocess.
    - A SQLite test database.
    - A mocked LLM provider.
    """

    provider = MagicMock()
    provider.close = AsyncMock()

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
    )

    def override_get_db():
        session = TestingSessionLocal()

        try:
            yield session
        finally:
            session.close()

    main.app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(main.app) as test_client:
            yield test_client
    finally:
        main.app.dependency_overrides.clear()


def test_real_mcp_ticket_investigation_through_api(
    mcp_integration_client,
):
    """
    Verify the complete execution path:

    FastAPI -> LangGraph -> MCP Client Manager
    -> stdio subprocess -> MCP Server -> Ticket Tool
    """

    client = mcp_integration_client

    # 1. Retrieve a complete ticket.
    response = client.post(
        "/api/v1/agent/run",
        json={
            "question": "Show me ticket INC-1001",
        },
    )

    assert response.status_code == 200

    ticket_data = response.json()

    assert ticket_data["status"] == "answered"
    assert ticket_data["evidence_found"] is True
    assert "INC-1001" in ticket_data["answer"]
    assert "VPN connection failure" in ticket_data["answer"]
    assert ticket_data["sources"] == []

    # 2. Retrieve ticket status.
    response = client.post(
        "/api/v1/agent/run",
        json={
            "question": "What is the status of INC-1002?",
        },
    )

    assert response.status_code == 200

    status_data = response.json()

    assert status_data["status"] == "answered"
    assert "INC-1002" in status_data["answer"]
    assert "in_progress" in status_data["answer"]

    # 3. Search tickets using a text query.
    response = client.post(
        "/api/v1/agent/run",
        json={
            "question": "Find tickets about VPN",
        },
    )

    assert response.status_code == 200

    search_data = response.json()

    assert search_data["status"] == "answered"
    assert "INC-1001" in search_data["answer"]
    assert "VPN connection failure" in search_data["answer"]

    # 4. Handle a ticket that does not exist.
    response = client.post(
        "/api/v1/agent/run",
        json={
            "question": "Show me ticket INC-9999",
        },
    )

    assert response.status_code == 200

    missing_data = response.json()

    assert missing_data["status"] == "escalated"
    assert missing_data["evidence_found"] is False
    assert "not found" in missing_data["answer"].lower()
    assert missing_data["escalation_reason"] is not None
