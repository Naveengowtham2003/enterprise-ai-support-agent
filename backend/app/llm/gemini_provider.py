
import logging

from google import genai
from google.genai import types
from google.genai.errors import APIError

from backend.app.core.exceptions import (
    LLMProviderRateLimitError,
    LLMProviderUnavailableError,
)
from backend.app.llm.base import LLMProvider, LLMProviderError

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    """Gemini implementation of the common LLM provider interface."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: int = 60,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("Gemini API key must not be empty.")

        if not model or not model.strip():
            raise ValueError("Gemini model name must not be empty.")

        if timeout_seconds <= 0:
            raise ValueError("Timeout must be greater than zero.")

        self.model = model
        self.timeout_seconds = timeout_seconds

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=timeout_seconds * 1000,
            ),
        )

    async def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        if not 0.0 <= temperature <= 2.0:
            raise ValueError("Temperature must be between 0 and 2.")

        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be greater than zero.")

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        try:
            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )

            response_text = response.text

            if not response_text or not response_text.strip():
                raise LLMProviderError(
                    "Gemini returned an empty text response."
                )

            return response_text.strip()

        except LLMProviderError:
            raise

        except APIError as exc:
            status_code = getattr(exc, "code", None)

            if status_code == 503:
                logger.exception(
                    "Gemini service unavailable | status_code=%s",
                    status_code,
                )
                raise LLMProviderUnavailableError() from exc

            if status_code == 429:
                logger.exception(
                    "Gemini rate limit exceeded | status_code=%s",
                    status_code,
                )
                raise LLMProviderRateLimitError() from exc

            logger.exception(
                "Gemini API request failed | status_code=%s",
                status_code,
            )
            raise LLMProviderError(
                f"Gemini API request failed: {type(exc).__name__}"
            ) from exc

        except Exception as exc:
            logger.exception("Unexpected Gemini generation failure")
            raise LLMProviderError(
                f"Gemini generation failed: {type(exc).__name__}"
            ) from exc

    async def close(self) -> None:
        """Close the asynchronous Gemini HTTP client."""
        await self.client.aio.aclose()
