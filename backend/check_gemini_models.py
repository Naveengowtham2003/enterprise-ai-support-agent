import asyncio

from google import genai

from backend.app.core.config import settings


async def main():
    api_key = settings.GEMINI_API_KEY.get_secret_value()

    client = genai.Client(api_key=api_key)

    try:
        print("\nAvailable Gemini models:\n")

        async for model in await client.aio.models.list():
            if "generateContent" in (model.supported_actions or []):
                print(model.name)

    finally:
        await client.aio.aclose()


if __name__ == "__main__":
    asyncio.run(main())