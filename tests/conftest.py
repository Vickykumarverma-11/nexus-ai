"""Shared fixtures for API tests."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from nexus_ai.api.app import create_app
from nexus_ai.models import OrganizationMembership, UserIdentity
from nexus_ai.services.identity_synchronization import (
    IdentitySynchronizationService,
)
from nexus_ai.settings import Settings

JWT_USER_ID = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
JWT_ORGANIZATION_ID = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")


class FakeMembershipRepository:
    """In-memory user and organization membership repository."""

    def __init__(self) -> None:
        self.users: dict[UUID, UserIdentity] = {}
        self.memberships: dict[tuple[UUID, UUID], OrganizationMembership] = {}

    def get_user(self, user_id: UUID) -> UserIdentity | None:
        user = self.users.get(user_id)
        return user if user and user.is_active else None

    def get_user_by_id(self, user_id: UUID) -> UserIdentity | None:
        return self.users.get(user_id)

    def create_user(self, user: UserIdentity) -> UserIdentity:
        self.users[user.user_id] = user
        return user

    def update_user(self, user: UserIdentity) -> UserIdentity | None:
        existing = self.users.get(user.user_id)

        if existing is None or not existing.is_active:
            return None

        self.users[user.user_id] = user
        return user

    def add_membership(
        self,
        user_id: UUID,
        organization_id: UUID,
        *,
        is_active: bool = True,
        role: str = "member",
    ) -> OrganizationMembership:
        membership = OrganizationMembership(
            membership_id=UUID(int=len(self.memberships) + 1),
            user_id=user_id,
            organization_id=organization_id,
            is_active=is_active,
            role=role,
        )

        self.memberships[(user_id, organization_id)] = membership
        return membership

    def get_active_memberships(
        self,
        user_id: UUID,
    ) -> list[OrganizationMembership]:
        user = self.get_user(user_id)

        if user is None:
            return []

        return [
            membership
            for membership in self.memberships.values()
            if membership.user_id == user_id and membership.is_active
        ]

    def get_active_membership(
        self,
        user_id: UUID,
        organization_id: UUID,
    ) -> OrganizationMembership | None:
        user = self.get_user(user_id)

        if user is None:
            return None

        membership = self.memberships.get((user_id, organization_id))

        if membership is None or not membership.is_active:
            return None

        return membership


@pytest.fixture
def test_settings() -> Settings:
    """Provide application settings for Keycloak JWT tests."""
    return Settings(
        _env_file=None,
        environment="test",
        jwt_algorithm="RS256",
        jwt_issuer="http://localhost:8080/realms/nexus-ai",
        jwt_audience="nexus-ai-api",
        jwt_jwks_url=(
            "http://localhost:8080/realms/nexus-ai/protocol/openid-connect/certs"
        ),
    )


@pytest.fixture(scope="session")
def rsa_key_pair():
    """Generate local RSA keys for JWT tests."""
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )

    return {
        "private": private_key,
        "public": private_key.public_key(),
    }


@pytest.fixture(autouse=True)
def mock_jwks_client(monkeypatch, rsa_key_pair):
    """Mock Keycloak JWKS lookup using the local public key."""

    def get_signing_key_from_jwt(self, token):
        return SimpleNamespace(key=rsa_key_pair["public"])

    monkeypatch.setattr(
        jwt.PyJWKClient,
        "get_signing_key_from_jwt",
        get_signing_key_from_jwt,
    )


@pytest.fixture
def make_access_token(rsa_key_pair):
    """Create locally signed RS256 access tokens."""

    def _make_access_token(
        organization_id: UUID = JWT_ORGANIZATION_ID,
        user_id: UUID = JWT_USER_ID,
        expires_at: datetime | None = None,
    ) -> str:
        now = datetime.now(UTC)

        payload = {
            "sub": str(user_id),
            "iss": "http://localhost:8080/realms/nexus-ai",
            "aud": "nexus-ai-api",
            "iat": now,
            "exp": expires_at or now + timedelta(minutes=30),
            "email": "test@example.com",
            "preferred_username": "test-user",
        }

        return jwt.encode(
            payload,
            rsa_key_pair["private"],
            algorithm="RS256",
        )

    return _make_access_token


@pytest.fixture
def auth_headers(make_access_token):
    """Provide Authorization and organization headers."""

    return {
        "Authorization": f"Bearer {make_access_token()}",
        "X-Organization-ID": str(JWT_ORGANIZATION_ID),
    }


@pytest.fixture
def fake_membership_repository() -> FakeMembershipRepository:
    """Provide an isolated fake membership repository."""
    return FakeMembershipRepository()


@pytest.fixture
def make_auth_headers(
    make_access_token,
    fake_membership_repository,
):
    """Create authenticated headers and provision test membership."""

    def _make_auth_headers(
        organization_id=JWT_ORGANIZATION_ID,
        user_id=JWT_USER_ID,
    ):
        fake_membership_repository.add_membership(
            user_id=user_id,
            organization_id=organization_id,
        )

        token = make_access_token(
            organization_id=organization_id,
            user_id=user_id,
        )

        return {
            "Authorization": f"Bearer {token}",
            "X-Organization-ID": str(organization_id),
        }

    return _make_auth_headers


@pytest.fixture
def create_test_client(
    test_settings,
    fake_membership_repository,
):
    """Create an API test client with injected authentication services."""

    def _create_test_client(**kwargs) -> TestClient:
        kwargs.setdefault("document_repository", object())

        kwargs.setdefault(
            "membership_repository",
            fake_membership_repository,
        )

        kwargs.setdefault(
            "identity_synchronization_service",
            IdentitySynchronizationService(fake_membership_repository),
        )

        application = create_app(settings=test_settings, **kwargs)
        return TestClient(application)

    return _create_test_client
