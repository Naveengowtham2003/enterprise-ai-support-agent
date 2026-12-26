
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "Enterprise AI Support & Operations Agent"
    APP_VERSION: str = "0.1.0"
    APP_ENV: str = "development"
    DEBUG: bool = True

    # LLM Configuration
    LLM_PROVIDER: str = "gemini"
    LLM_MODEL: str = "gemini-3.5-flash"

    LLM_TIMEOUT_SECONDS: int = Field(
        default=60,
        gt=0,
        le=300,
    )

    # Gemini
    GEMINI_API_KEY: SecretStr | None = None
    GEMINI_MODEL: str = "gemini-3.5-flash"

    # Ollama
    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2:latest"

    # Hybrid fallback
    LLM_FALLBACK_ENABLED: bool = True

        # Database
    DATABASE_HOST: str = "localhost"
    DATABASE_PORT: int = 5432
    DATABASE_NAME: str = "enterprise_ai_support"
    DATABASE_USER: str = "app_user"
    DATABASE_PASSWORD: SecretStr
    # JWT Authentication
    JWT_SECRET_KEY: SecretStr
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(
        default=30,
        gt=0,
        le=1440,
    )
    # MCP Configuration
    MCP_SERVER_URL: str = "http://127.0.0.1:8001/mcp"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("JWT_ALGORITHM")
    @classmethod
    def validate_jwt_algorithm(cls, value: str) -> str:
        if value != "HS256":
            raise ValueError("Only HS256 is supported by this application.")
        return value

    @field_validator("LLM_PROVIDER")
    @classmethod
    def validate_llm_provider(cls, value: str) -> str:
        value = value.strip().lower()

        if value not in {"gemini", "ollama", "hybrid"}:
            raise ValueError(
                "LLM_PROVIDER must be 'gemini', 'ollama', or 'hybrid'."
            )

        return value

settings = Settings()
