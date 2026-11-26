"""JWT authentication and Keycloak access-token verification."""

from dataclasses import dataclass
from uuid import UUID

import jwt
from jwt.exceptions import InvalidTokenError, PyJWKClientError

from nexus_ai.settings import Settings


class AuthenticationError(Exception):
    """Raised when an access token cannot be authenticated."""


class AuthenticationServiceUnavailableError(Exception):
    """Raised when the identity provider's JWKS cannot be reached."""


@dataclass(frozen=True, slots=True)
class AuthenticatedUser:
    """Identity extracted from a verified access token."""

    user_id: UUID
    email: str | None = None
    display_name: str | None = None


class JWTAuthenticationService:
    """Verify Keycloak RS256 access tokens using its JWKS endpoint."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._jwks_client = jwt.PyJWKClient(
            settings.jwt_jwks_url,
            cache_jwk_set=True,
            lifespan=settings.jwt_jwks_cache_ttl_seconds,
        )

    def authenticate(self, token: str) -> AuthenticatedUser:
        """Verify a JWT and return its authenticated identity."""

        if not token or not token.strip():
            raise AuthenticationError("Missing access token.")

        try:
            signing_key = self._jwks_client.get_signing_key_from_jwt(token)

            payload = jwt.decode(
                token,
                key=signing_key.key,
                algorithms=["RS256"],
                issuer=self._settings.jwt_issuer,
                audience=self._settings.jwt_audience,
                options={
                    "require": ["exp", "iat", "sub", "iss", "aud"],
                },
            )

            user_id = UUID(payload["sub"])

        except PyJWKClientError as exc:
            raise AuthenticationServiceUnavailableError(
                "Unable to retrieve signing keys."
            ) from exc
        except (InvalidTokenError, ValueError, KeyError, TypeError) as exc:
            raise AuthenticationError("Invalid access token.") from exc

        if user_id.int == 0:
            raise AuthenticationError("Invalid token identity.")

        return AuthenticatedUser(
            user_id=user_id,
            email=payload.get("email"),
            display_name=payload.get("name") or payload.get("preferred_username"),
        )
