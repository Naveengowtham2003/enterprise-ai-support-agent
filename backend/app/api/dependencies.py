from fastapi import Request

from backend.app.llm import LLMProvider


def get_llm_provider(request: Request) -> LLMProvider:
    """Return the application-wide LLM provider."""

    provider = getattr(
        request.app.state,
        "llm_provider",
        None,
    )

    if provider is None:
        raise RuntimeError("LLM provider is not initialized.")

    return provider