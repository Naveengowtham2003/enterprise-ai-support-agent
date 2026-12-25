from abc import ABC, abstractmethod


class LLMProviderError(Exception):
    """Raised when an LLM provider cannot complete a generation request."""


class LLMProvider(ABC):
    """Common asynchronous interface for all LLM providers."""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> str:
        """Generate a text response from the configured LLM."""
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        """Release resources owned by the provider."""
        raise NotImplementedError