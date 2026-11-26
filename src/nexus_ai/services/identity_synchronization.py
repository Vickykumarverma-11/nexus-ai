"""Synchronize verified external identities with application users."""

from dataclasses import dataclass
from uuid import UUID

from nexus_ai.models import UserIdentity
from nexus_ai.services.interfaces import MembershipRepository


class InactiveUserError(Exception):
    """Raised when an inactive application user attempts authentication."""


@dataclass(frozen=True, slots=True)
class VerifiedIdentity:
    """Identity claims extracted from a verified identity-provider token."""

    user_id: UUID
    email: str | None = None
    display_name: str | None = None


class IdentitySynchronizationService:
    """Synchronize verified identity-provider profiles with local users."""

    def __init__(self, repository: MembershipRepository) -> None:
        self._repository = repository

    def synchronize(self, identity: VerifiedIdentity) -> UserIdentity:
        """Create or update an active application user."""
        existing_user = self._repository.get_user_by_id(identity.user_id)

        if existing_user is None:
            return self._repository.create_user(
                UserIdentity(
                    user_id=identity.user_id,
                    email=identity.email,
                    display_name=identity.display_name,
                )
            )

        if not existing_user.is_active:
            raise InactiveUserError("User account is inactive.")

        updated_user = self._repository.update_user(
            UserIdentity(
                user_id=identity.user_id,
                email=identity.email,
                display_name=identity.display_name,
                is_active=True,
            )
        )

        if updated_user is None:
            raise InactiveUserError("User account is inactive.")

        return updated_user
