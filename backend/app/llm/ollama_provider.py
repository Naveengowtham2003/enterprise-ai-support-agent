
import ollama

from backend.app.llm.base import LLMProvider, LLMProviderError


class OllamaProvider(LLMProvider):
    """Ollama implementation of the common LLM provider interface."""

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        timeout_seconds: int = 60,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("Ollama model name must not be empty.")

        if not host or not host.strip():
            raise ValueError("Ollama host must not be empty.")

        if timeout_seconds <= 0:
            raise ValueError("Timeout must be greater than zero.")

        self.model = model
        self.client = ollama.AsyncClient(
            host=host,
            timeout=timeout_seconds,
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

        messages = []

        if system_instruction and system_instruction.strip():
            messages.append(
                {
                    "role": "system",
                    "content": system_instruction.strip(),
                }
            )

        messages.append(
            {
                "role": "user",
                "content": prompt.strip(),
            }
        )

        try:
            response = await self.client.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": temperature,
                    "num_predict": max_output_tokens,
                },
                stream=False,
            )

            response_text = response.message.content

            if not response_text or not response_text.strip():
                raise LLMProviderError(
                    "Ollama returned an empty text response."
                )

            return response_text.strip()

        except LLMProviderError:
            raise

        except Exception as exc:
            raise LLMProviderError(
                f"Ollama generation failed: {type(exc).__name__}"
            ) from exc

    async def close(self) -> None:
        """Close the asynchronous Ollama HTTP client."""
        await self.client.close()
