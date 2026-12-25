from backend.app.core.config import Settings, settings
from backend.app.llm.base import LLMProvider
from backend.app.llm.fallback_provider import FallbackLLMProvider
from backend.app.llm.gemini_provider import GeminiProvider
from backend.app.llm.ollama_provider import OllamaProvider


def create_llm_provider(
    config: Settings = settings,
) -> LLMProvider:
    """Create the configured LLM provider."""

    if config.LLM_PROVIDER == "gemini":
        if config.GEMINI_API_KEY is None:
            raise ValueError(
                "GEMINI_API_KEY is required when LLM_PROVIDER is 'gemini'."
            )

        api_key = config.GEMINI_API_KEY.get_secret_value().strip()

        if not api_key:
            raise ValueError("GEMINI_API_KEY must not be empty.")

        return GeminiProvider(
            api_key=api_key,
            model=config.GEMINI_MODEL,
            timeout_seconds=config.LLM_TIMEOUT_SECONDS,
        )

    if config.LLM_PROVIDER == "ollama":
        return OllamaProvider(
            model=config.OLLAMA_MODEL,
            host=config.OLLAMA_HOST,
            timeout_seconds=config.LLM_TIMEOUT_SECONDS,
        )

    

    if config.LLM_PROVIDER == "hybrid":
        if config.GEMINI_API_KEY is None:
            raise ValueError(
                "GEMINI_API_KEY is required when LLM_PROVIDER is 'hybrid'."
            )

        api_key = config.GEMINI_API_KEY.get_secret_value().strip()

        if not api_key:
            raise ValueError("GEMINI_API_KEY must not be empty.")

        gemini = GeminiProvider(
            api_key=api_key,
            model=config.GEMINI_MODEL,
            timeout_seconds=config.LLM_TIMEOUT_SECONDS,
        )

        if not config.LLM_FALLBACK_ENABLED:
            return gemini

        ollama = OllamaProvider(
            model=config.OLLAMA_MODEL,
            host=config.OLLAMA_HOST,
            timeout_seconds=config.LLM_TIMEOUT_SECONDS,
        )

        return FallbackLLMProvider(
            primary=gemini,
            fallback=ollama,
        )


        ollama = OllamaProvider(
            model=config.OLLAMA_MODEL,
            host=config.OLLAMA_HOST,
            timeout_seconds=config.LLM_TIMEOUT_SECONDS,
        )

        return FallbackLLMProvider(
            primary=gemini,
            fallback=ollama,
        )

    raise ValueError(
        f"Unsupported LLM provider: {config.LLM_PROVIDER}"
    )