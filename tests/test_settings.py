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
