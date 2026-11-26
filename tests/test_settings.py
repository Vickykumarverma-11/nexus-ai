"""Tests for application configuration."""

import pytest
from pydantic import ValidationError

from nexus_ai.settings import Settings


def test_default_settings() -> None:
    settings = Settings(_env_file=None)

    assert settings.app_name == "Nexus AI"
    assert settings.environment == "development"
    assert settings.debug is False
    assert settings.log_level == "INFO"
    assert settings.api_prefix == "/api/v1"
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.embedding_dimensions == 768


def test_settings_load_from_environment(
    monkeypatch,
) -> None:
    monkeypatch.setenv("NEXUS_APP_NAME", "Nexus AI Test")
    monkeypatch.setenv("NEXUS_ENVIRONMENT", "test")
    monkeypatch.setenv("NEXUS_DEBUG", "true")

    settings = Settings(_env_file=None)

    assert settings.app_name == "Nexus AI Test"
    assert settings.environment == "test"
    assert settings.debug is True


@pytest.mark.parametrize(
    "environment",
    ["local", "Production", "", "invalid"],
)
def test_settings_reject_invalid_environment(
    environment: str,
) -> None:
    with pytest.raises(ValidationError):
        Settings(environment=environment, _env_file=None)


@pytest.mark.parametrize(
    "log_level",
    ["TRACE", "INVALID", "", "debug"],
)
def test_settings_reject_invalid_log_level(
    log_level: str,
) -> None:
    with pytest.raises(ValidationError):
        Settings(log_level=log_level, _env_file=None)


@pytest.mark.parametrize(
    "app_name",
    ["", "   "],
)
def test_settings_reject_empty_app_name(app_name: str) -> None:
    with pytest.raises(ValidationError):
        Settings(app_name=app_name, _env_file=None)


@pytest.mark.parametrize(
    "api_prefix",
    ["", "   ", "api/v1", "/api/v1/"],
)
def test_settings_reject_invalid_api_prefix(api_prefix: str) -> None:
    with pytest.raises(ValidationError):
        Settings(api_prefix=api_prefix, _env_file=None)


def test_settings_load_embedding_configuration_from_environment(
    monkeypatch,
) -> None:
    monkeypatch.setenv("NEXUS_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("NEXUS_EMBEDDING_DIMENSIONS", "512")

    settings = Settings(_env_file=None)

    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.embedding_dimensions == 512


@pytest.mark.parametrize("dimensions", [0, -1, -1536])
def test_settings_reject_invalid_embedding_dimensions(
    dimensions: int,
) -> None:
    with pytest.raises(ValidationError):
        Settings(embedding_dimensions=dimensions, _env_file=None)


def test_default_database_url() -> None:
    settings = Settings(_env_file=None)

    assert str(settings.database_url) == (
        "postgresql+psycopg://postgres:postgres@localhost:5432/nexus_ai"
    )


def test_database_url_loads_from_environment(monkeypatch) -> None:
    database_url = "postgresql+psycopg://test_user:test_pass@localhost:5432/test_db"
    monkeypatch.setenv("NEXUS_DATABASE_URL", database_url)

    settings = Settings(_env_file=None)

    assert str(settings.database_url) == database_url
