from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

from backend.app import main


def test_lifespan_initializes_and_closes_provider(monkeypatch):
    provider = MagicMock()
    provider.close = AsyncMock()

    factory = MagicMock(return_value=provider)

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        factory,
    )

    with TestClient(main.app) as client:
        assert main.app.state.llm_provider is provider
        assert client.get("/health").status_code == 200

    factory.assert_called_once()
    provider.close.assert_awaited_once()


def test_lifespan_closes_provider_after_exception(monkeypatch):
    provider = MagicMock()
    provider.close = AsyncMock()

    monkeypatch.setattr(
        main,
        "create_llm_provider",
        lambda: provider,
    )

    try:
        with TestClient(main.app):
            raise RuntimeError("Simulated application error")
    except RuntimeError:
        pass

    provider.close.assert_awaited_once()