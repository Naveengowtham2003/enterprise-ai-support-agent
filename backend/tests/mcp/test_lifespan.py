
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

from backend.app import main


def create_mock_provider():
    provider = MagicMock()
    provider.close = AsyncMock()
    provider.model = "test-model"
    return provider


def test_fastapi_lifespan_initializes_mcp_manager(monkeypatch):
    provider = create_mock_provider()

    manager = MagicMock()
    manager.close = AsyncMock()

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    monkeypatch.setattr(
        main,
        "MCPClientManager",
        lambda: manager,
    )

    with TestClient(main.app) as client:
        assert (
            main.app.state.mcp_client_manager
            is manager
        )

        assert (
            main.app.state.llm_provider
            is provider
        )

        response = client.get("/health")

        assert response.status_code == 200

    manager.close.assert_awaited_once()
    provider.close.assert_awaited_once()


def test_fastapi_lifespan_closes_provider_if_mcp_cleanup_fails(
    monkeypatch,
):
    provider = create_mock_provider()

    manager = MagicMock()
    manager.close = AsyncMock(
        side_effect=RuntimeError(
            "Simulated MCP cleanup failure"
        )
    )

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    monkeypatch.setattr(
        main,
        "MCPClientManager",
        lambda: manager,
    )

    try:
        with TestClient(main.app) as client:
            assert client.get("/health").status_code == 200

    except RuntimeError as exc:
        assert "MCP cleanup failure" in str(exc)

    manager.close.assert_awaited_once()
    provider.close.assert_awaited_once()
