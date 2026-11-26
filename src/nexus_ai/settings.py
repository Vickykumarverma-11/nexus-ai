"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, PostgresDsn, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for Nexus AI."""

    model_config = SettingsConfigDict(
        env_prefix="NEXUS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Nexus AI"
    environment: Literal[
        "development",
        "test",
        "staging",
        "production",
    ] = "development"
    debug: bool = False
    storage_dir: Path = Field(default=Path("./data/documents"))
    database_url: PostgresDsn = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/nexus_ai",
    )
    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"
    api_prefix: str = Field(default="/api/v1")
    openai_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=768, ge=1)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0)
    embedding_max_retries: int = Field(default=3, ge=0, le=10)
    embedding_batch_size: int = Field(default=100, ge=1, le=1000)
    document_deletion_recovery_enabled: bool = False
    document_deletion_recovery_interval_seconds: int = Field(default=60, ge=5)
    document_deletion_recovery_batch_size: int = Field(default=100, ge=1, le=1000)
    embedding_provider: Literal["openai", "ollama"] = "ollama"

    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_embedding_model: str = "nomic-embed-text"

    # LLM generation configuration
    ollama_generation_model: str = "qwen2.5:3b"
    generation_timeout_seconds: float = Field(default=120.0, gt=0)
    generation_temperature: float = Field(default=0.2, ge=0, le=2)
    generation_max_tokens: int = Field(default=1024, ge=1)
    # JWT authentication configuration
    jwt_algorithm: Literal["RS256"] = "RS256"
    jwt_issuer: str = "http://localhost:8080/realms/nexus-ai"
    jwt_audience: str = "nexus-ai-api"
    jwt_jwks_url: str = (
        "http://localhost:8080/realms/nexus-ai/protocol/openid-connect/certs"
    )
    jwt_access_token_expire_minutes: int = Field(default=30, ge=1, le=1440)
    jwt_jwks_cache_ttl_seconds: int = Field(default=300, ge=30, le=3600)

    @field_validator("app_name", "api_prefix")
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        """Reject empty or whitespace-only configuration values."""
        if not value.strip():
            raise ValueError("Configuration value must not be empty")
        return value

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_base_url(cls, value: str) -> str:
        """Validate the Ollama server URL."""
        normalized = value.strip().rstrip("/")

        if not normalized.startswith(("http://", "https://")):
            raise ValueError("Ollama base URL must use HTTP or HTTPS.")

        return normalized

    @field_validator("api_prefix")
    @classmethod
    def validate_api_prefix(cls, value: str) -> str:
        """Require API prefixes to start with '/'."""
        if not value.startswith("/"):
            raise ValueError("API prefix must start with '/'")
        if value != "/" and value.endswith("/"):
            raise ValueError("API prefix must not end with '/'")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()
