from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.app.llm import GeminiProvider, OllamaProvider

from backend.app.llm import LLMProviderError
import backend.app.llm.gemini_provider as gemini_module

@pytest.mark.anyio
async def test_gemini_wraps_sdk_errors(monkeypatch):
    provider = GeminiProvider(
        api_key="test-api-key",
        model="test-model",
    )

    mock_generate = AsyncMock(
        side_effect=RuntimeError("Simulated SDK failure")
    )

    monkeypatch.setattr(
        provider.client.aio.models,
        "generate_content",
        mock_generate,
    )

    with pytest.raises(
        LLMProviderError,
        match="Gemini generation failed: RuntimeError",
    ):
        await provider.generate("Test prompt")

@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status_code", "expected_exception"),
    [
        (429, "LLMProviderRateLimitError"),
        (503, "LLMProviderUnavailableError"),
    ],
)
async def test_gemini_maps_provider_status_errors(
    monkeypatch,
    status_code,
    expected_exception,
):
    provider = GeminiProvider(
        api_key="test-api-key",
        model="test-model",
    )

    class FakeAPIError(Exception):
        def __init__(self, code):
            self.code = code
            super().__init__(f"Simulated API error: {code}")

    monkeypatch.setattr(
        gemini_module,
        "APIError",
        FakeAPIError,
    )

    monkeypatch.setattr(
        provider.client.aio.models,
        "generate_content",
        AsyncMock(
            side_effect=FakeAPIError(status_code)
        ),
    )

    if expected_exception == "LLMProviderRateLimitError":
        from backend.app.core.exceptions import (
            LLMProviderRateLimitError,
        )

        expected = LLMProviderRateLimitError
    else:
        from backend.app.core.exceptions import (
            LLMProviderUnavailableError,
        )

        expected = LLMProviderUnavailableError

    with pytest.raises(expected):
        await provider.generate("Test prompt")


@pytest.mark.anyio
async def test_ollama_wraps_sdk_errors(monkeypatch):
    provider = OllamaProvider(model="test-model")

    mock_chat = AsyncMock(
        side_effect=RuntimeError("Simulated SDK failure")
    )

    monkeypatch.setattr(
        provider.client,
        "chat",
        mock_chat,
    )

    with pytest.raises(
        LLMProviderError,
        match="Ollama generation failed: RuntimeError",
    ):
        await provider.generate("Test prompt")
      
@pytest.mark.anyio
async def test_gemini_generate_returns_response(monkeypatch):
    provider = GeminiProvider(
        api_key="test-api-key",
        model="gemini-3.8-flash",
    )

    mock_generate = AsyncMock(
        return_value=SimpleNamespace(text=" Gemini response ")
    )

    monkeypatch.setattr(
        provider.client.aio.models,
        "generate_content",
        mock_generate,
    )

    result = await provider.generate(
        prompt="Explain RAG",
        system_instruction="You are an AI assistant.",
        temperature=0.2,
        max_output_tokens=100,
    )

    assert result == "Gemini response"

    mock_generate.assert_awaited_once()

    call_kwargs = mock_generate.await_args.kwargs

    assert call_kwargs["model"] == "gemini-3.8-flash"
    assert call_kwargs["contents"] == "Explain RAG"
    assert call_kwargs["config"].system_instruction == (
        "You are an AI assistant."
    )


@pytest.mark.anyio
async def test_ollama_generate_returns_response(monkeypatch):
    provider = OllamaProvider(
        model="test-model",
        host="http://localhost:11434",
    )

    mock_chat = AsyncMock(
        return_value=SimpleNamespace(
            message=SimpleNamespace(content=" Ollama response ")
        )
    )

    monkeypatch.setattr(
        provider.client,
        "chat",
        mock_chat,
    )

    result = await provider.generate(
        prompt="Explain RAG",
        system_instruction="You are an AI assistant.",
        temperature=0.2,
        max_output_tokens=100,
    )

    assert result == "Ollama response"

    mock_chat.assert_awaited_once()

    call_kwargs = mock_chat.await_args.kwargs

    assert call_kwargs["model"] == "test-model"
    assert call_kwargs["messages"] == [
        {
            "role": "system",
            "content": "You are an AI assistant.",
        },
        {
            "role": "user",
            "content": "Explain RAG",
        },
    ]

    assert call_kwargs["options"]["temperature"] == 0.2
    assert call_kwargs["options"]["num_predict"] == 100