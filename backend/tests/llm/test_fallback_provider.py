
import asyncio
from unittest.mock import AsyncMock

import pytest

from backend.app.core.exceptions import (
    LLMProviderRateLimitError,
    LLMProviderUnavailableError,
)
from backend.app.llm.fallback_provider import FallbackLLMProvider


class FakeProvider:
    def __init__(self, name: str, model: str):
        self.name = name
        self.model = model
        self.generate = AsyncMock()
        self.close = AsyncMock()


class GeminiFakeProvider(FakeProvider):
    pass


class OllamaFakeProvider(FakeProvider):
    pass

@pytest.mark.anyio
async def test_primary_success_does_not_call_fallback():
    primary = GeminiFakeProvider("GeminiProvider", "gemini-test")
    fallback = OllamaFakeProvider("OllamaProvider", "ollama-test")
    primary.generate.return_value = "Primary response"

    provider = FallbackLLMProvider(primary, fallback)

    result = await provider.generate("Hello")

    assert result == "Primary response"
    assert provider.last_provider == "GeminiFakeProvider"
    assert provider.model == "gemini-test"
    fallback.generate.assert_not_called()


@pytest.mark.anyio
async def test_primary_503_uses_fallback():
    primary = GeminiFakeProvider("GeminiProvider", "gemini-test")
    fallback = OllamaFakeProvider("OllamaProvider", "ollama-test")

    primary.generate.side_effect = LLMProviderUnavailableError()
    fallback.generate.return_value = "Fallback response"

    provider = FallbackLLMProvider(primary, fallback)

    result = await provider.generate("Hello")

    assert result == "Fallback response"
    assert provider.last_provider == "OllamaFakeProvider"
    assert provider.model == "ollama-test"
    fallback.generate.assert_awaited_once()


@pytest.mark.anyio
async def test_primary_429_does_not_use_fallback():
    primary = GeminiFakeProvider("GeminiProvider", "gemini-test")
    fallback = OllamaFakeProvider("OllamaProvider", "ollama-test")

    primary.generate.side_effect = LLMProviderRateLimitError()

    provider = FallbackLLMProvider(primary, fallback)

    with pytest.raises(LLMProviderRateLimitError):
        await provider.generate("Hello")

    fallback.generate.assert_not_called()


@pytest.mark.anyio
async def test_both_providers_failing_returns_503():
    primary = GeminiFakeProvider("GeminiProvider", "gemini-test")
    fallback = OllamaFakeProvider("OllamaProvider", "ollama-test")

    primary.generate.side_effect = LLMProviderUnavailableError()
    fallback.generate.side_effect = RuntimeError("Ollama unavailable")

    provider = FallbackLLMProvider(primary, fallback)

    with pytest.raises(LLMProviderUnavailableError):
        await provider.generate("Hello")


@pytest.mark.anyio
async def test_concurrent_requests_keep_provider_metadata_isolated():
    primary = GeminiFakeProvider("GeminiProvider", "gemini-test")
    fallback = OllamaFakeProvider("OllamaProvider", "ollama-test")

    async def primary_generate(prompt, **kwargs):
        if prompt == "use-fallback":
            await asyncio.sleep(0.02)
            raise LLMProviderUnavailableError()

        await asyncio.sleep(0.05)
        return "Gemini response"

    async def fallback_generate(prompt, **kwargs):
        await asyncio.sleep(0.01)
        return "Ollama response"

    primary.generate.side_effect = primary_generate
    fallback.generate.side_effect = fallback_generate

    provider = FallbackLLMProvider(primary, fallback)

    async def request(prompt):
        response = await provider.generate(prompt)
        return response, provider.last_provider, provider.model

    results = await asyncio.gather(
        request("use-fallback"),
        request("use-gemini"),
    )

    assert results == [
        ("Ollama response", "OllamaFakeProvider", "ollama-test"),
        ("Gemini response", "GeminiFakeProvider", "gemini-test"),
    ]


@pytest.mark.anyio
async def test_close_attempts_both_providers():
    primary = FakeProvider("GeminiProvider", "gemini-test")
    fallback = OllamaFakeProvider("OllamaProvider", "ollama-test")

    primary.close.side_effect = RuntimeError("Gemini close failed")

    provider = FallbackLLMProvider(primary, fallback)

    await provider.close()

    primary.close.assert_awaited_once()
    fallback.close.assert_awaited_once()
