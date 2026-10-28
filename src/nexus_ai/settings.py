"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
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
    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"
    api_prefix: str = Field(default="/api/v1")

    @field_validator("app_name", "api_prefix")
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        """Reject empty or whitespace-only configuration values."""
        if not value.strip():
            raise ValueError("Configuration value must not be empty")
        return value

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
