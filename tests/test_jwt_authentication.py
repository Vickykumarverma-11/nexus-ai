from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from nexus_ai.services.jwt_authentication import (
    AuthenticationError,
    JWTAuthenticationService,
)
from nexus_ai.settings import Settings

USER_ID = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
ISSUER = "http://localhost:8080/realms/nexus-ai"
AUDIENCE = "nexus-ai-api"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        jwt_algorithm="RS256",
        jwt_issuer=ISSUER,
        jwt_audience=AUDIENCE,
        jwt_jwks_url=(
            "http://localhost:8080/realms/nexus-ai/protocol/openid-connect/certs"
        ),
    )


@pytest.fixture
def auth_service(settings: Settings) -> JWTAuthenticationService:
    return JWTAuthenticationService(settings)


def create_token(
    private_key,
    *,
    user_id: str = str(USER_ID),
    issuer: str = ISSUER,
    audience: str = AUDIENCE,
    expires_at: datetime | None = None,
    algorithm: str = "RS256",
) -> str:
    now = datetime.now(UTC)

    payload = {
        "sub": user_id,
        "iss": issuer,
        "aud": audience,
        "iat": now,
        "exp": expires_at or now + timedelta(minutes=30),
        "email": "test@example.com",
        "preferred_username": "test-user",
    }

    return jwt.encode(payload, private_key, algorithm=algorithm)


def test_authenticates_valid_token(
    auth_service: JWTAuthenticationService,
    rsa_key_pair,
) -> None:
    token = create_token(rsa_key_pair["private"])

    user = auth_service.authenticate(token)

    assert user.user_id == USER_ID
    assert user.email == "test@example.com"
    assert user.display_name == "test-user"
    assert not hasattr(user, "organization_id")


def test_rejects_invalid_signature(
    auth_service: JWTAuthenticationService,
    rsa_key_pair,
) -> None:
    another_private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )

    token = create_token(another_private_key)

    with pytest.raises(AuthenticationError, match="Invalid access token"):
        auth_service.authenticate(token)


def test_rejects_expired_token(
    auth_service: JWTAuthenticationService,
    rsa_key_pair,
) -> None:
    token = create_token(
        rsa_key_pair["private"],
        expires_at=datetime.now(UTC) - timedelta(minutes=5),
    )

    with pytest.raises(AuthenticationError, match="Invalid access token"):
        auth_service.authenticate(token)


def test_rejects_wrong_issuer(
    auth_service: JWTAuthenticationService,
    rsa_key_pair,
) -> None:
    token = create_token(
        rsa_key_pair["private"],
        issuer="untrusted-issuer",
    )

    with pytest.raises(AuthenticationError, match="Invalid access token"):
        auth_service.authenticate(token)


def test_rejects_wrong_audience(
    auth_service: JWTAuthenticationService,
    rsa_key_pair,
) -> None:
    token = create_token(
        rsa_key_pair["private"],
        audience="another-api",
    )

    with pytest.raises(AuthenticationError, match="Invalid access token"):
        auth_service.authenticate(token)


def test_rejects_missing_token(
    auth_service: JWTAuthenticationService,
) -> None:
    with pytest.raises(AuthenticationError, match="Missing access token"):
        auth_service.authenticate("")


def test_rejects_invalid_user_id(
    auth_service: JWTAuthenticationService,
    rsa_key_pair,
) -> None:
    token = create_token(
        rsa_key_pair["private"],
        user_id="not-a-valid-uuid",
    )

    with pytest.raises(AuthenticationError, match="Invalid access token"):
        auth_service.authenticate(token)


def test_rejects_zero_user_id(
    auth_service: JWTAuthenticationService,
    rsa_key_pair,
) -> None:
    token = create_token(
        rsa_key_pair["private"],
        user_id=str(UUID(int=0)),
    )

    with pytest.raises(AuthenticationError, match="Invalid token identity"):
        auth_service.authenticate(token)


def test_rejects_unsupported_algorithm(
    auth_service: JWTAuthenticationService,
    rsa_key_pair,
) -> None:
    token = create_token(
        rsa_key_pair["private"],
        algorithm="RS512",
    )

    with pytest.raises(AuthenticationError, match="Invalid access token"):
        auth_service.authenticate(token)


def test_settings_require_rs256() -> None:
    with pytest.raises(ValueError):
        Settings(jwt_algorithm="HS256")


def test_settings_use_keycloak_defaults() -> None:
    configuration = Settings()

    assert configuration.jwt_algorithm == "RS256"
    assert configuration.jwt_issuer == ISSUER
    assert configuration.jwt_audience == AUDIENCE
    assert configuration.jwt_jwks_url.endswith("/protocol/openid-connect/certs")
