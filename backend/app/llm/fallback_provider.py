
import asyncio
import logging
from contextvars import ContextVar

from backend.app.core.exceptions import LLMProviderUnavailableError
from backend.app.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class FallbackLLMProvider(LLMProvider):
    """Use a primary provider and fall back on temporary unavailability."""

    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider,
    ) -> None:
        self.primary = primary
        self.fallback = fallback

        self._last_provider: ContextVar[str] = ContextVar(
            f"llm_provider_{id(self)}",
            default=primary.__class__.__name__,
        )
        self._last_model: ContextVar[str] = ContextVar(
            f"llm_model_{id(self)}",
            default=primary.model,
        )

    @property
    def last_provider(self) -> str:
        return self._last_provider.get()

    @property
    def last_model(self) -> str:
        return self._last_model.get()

    @property
    def model(self) -> str:
        return self.last_model

    async def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> str:
        self._last_provider.set(self.primary.__class__.__name__)
        self._last_model.set(self.primary.model)

        try:
            return await self.primary.generate(
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        except LLMProviderUnavailableError:
            logger.warning(
                "Primary LLM provider unavailable; attempting fallback."
            )

        try:
            result = await self.fallback.generate(
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )

            self._last_provider.set(self.fallback.__class__.__name__)
            self._last_model.set(self.fallback.model)

            logger.info(
                "Fallback generation succeeded | provider=%s | model=%s",
                self.last_provider,
                self.last_model,
            )
            return result

        except Exception as exc:
            logger.exception("Fallback LLM generation failed")
            raise LLMProviderUnavailableError() from exc

    async def close(self) -> None:
        """Attempt to close both providers, even if one cleanup fails."""

        results = await asyncio.gather(
            self.primary.close(),
            self.fallback.close(),
            return_exceptions=True,
        )

        for provider_name, result in zip(
            ("primary", "fallback"),
            results,
        ):
            if isinstance(result, BaseException):
                logger.error(
                    "Failed to close %s provider: %s",
                    provider_name,
                    type(result).__name__,
                )
