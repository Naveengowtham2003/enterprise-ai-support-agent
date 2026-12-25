import pytest

from backend.app.llm import GeminiProvider, OllamaProvider


@pytest.fixture
def gemini_provider():
    return GeminiProvider(
        api_key="test-api-key",
        model="test-model",
    )


@pytest.fixture
def ollama_provider():
    return OllamaProvider(
        model="test-model",
        host="http://localhost:11434",
    )


@pytest.mark.parametrize(
    "provider_name",
    ["gemini", "ollama"],
)
@pytest.mark.anyio
async def test_provider_rejects_empty_prompt(
    provider_name,
    gemini_provider,
    ollama_provider,
):
    provider = (
        gemini_provider
        if provider_name == "gemini"
        else ollama_provider
    )

    with pytest.raises(ValueError, match="Prompt must not be empty"):
        await provider.generate("   ")


@pytest.mark.parametrize(
    "provider_name",
    ["gemini", "ollama"],
)
@pytest.mark.anyio
async def test_provider_rejects_invalid_temperature(
    provider_name,
    gemini_provider,
    ollama_provider,
):
    provider = (
        gemini_provider
        if provider_name == "gemini"
        else ollama_provider
    )

    with pytest.raises(ValueError, match="Temperature"):
        await provider.generate(
            prompt="Test prompt",
            temperature=3.0,
        )


@pytest.mark.parametrize(
    "provider_name",
    ["gemini", "ollama"],
)
@pytest.mark.anyio
async def test_provider_rejects_invalid_output_tokens(
    provider_name,
    gemini_provider,
    ollama_provider,
):
    provider = (
        gemini_provider
        if provider_name == "gemini"
        else ollama_provider
    )

    with pytest.raises(
        ValueError,
        match="max_output_tokens",
    ):
        await provider.generate(
            prompt="Test prompt",
            max_output_tokens=0,
        )