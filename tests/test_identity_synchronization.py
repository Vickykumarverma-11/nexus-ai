"""Tests for identity synchronization service."""

from unittest.mock import create_autospec
from uuid import uuid4

import pytest

from nexus_ai.models import UserIdentity
from nexus_ai.services.identity_synchronization import (
    IdentitySynchronizationService,
    InactiveUserError,
    VerifiedIdentity,
)
from nexus_ai.services.interfaces import MembershipRepository


@pytest.fixture
def repository():
    return create_autospec(MembershipRepository, instance=True)


@pytest.fixture
def service(repository):
    return IdentitySynchronizationService(repository)


def test_synchronize_creates_new_user(repository, service):
    identity = VerifiedIdentity(
        user_id=uuid4(),
        email="new@example.com",
        display_name="New User",
    )
    repository.get_user_by_id.return_value = None
    repository.create_user.side_effect = lambda user: user

    result = service.synchronize(identity)

    assert result.user_id == identity.user_id
    assert result.email == identity.email
    repository.create_user.assert_called_once()


def test_synchronize_updates_existing_user(repository, service):
    user_id = uuid4()
    identity = VerifiedIdentity(
        user_id=user_id,
        email="updated@example.com",
        display_name="Updated User",
    )
    repository.get_user_by_id.return_value = UserIdentity(
        user_id=user_id,
        email="old@example.com",
        display_name="Old User",
    )
    repository.update_user.side_effect = lambda user: user

    result = service.synchronize(identity)

    assert result.email == identity.email
    assert result.display_name == identity.display_name
    repository.update_user.assert_called_once()
    repository.create_user.assert_not_called()


def test_synchronize_rejects_inactive_user(repository, service):
    user_id = uuid4()
    repository.get_user_by_id.return_value = UserIdentity(
        user_id=user_id,
        is_active=False,
    )

    with pytest.raises(InactiveUserError):
        service.synchronize(VerifiedIdentity(user_id=user_id))

    repository.update_user.assert_not_called()
    repository.create_user.assert_not_called()


def test_synchronize_rejects_user_deactivated_during_update(
    repository,
    service,
):
    user_id = uuid4()
    repository.get_user_by_id.return_value = UserIdentity(user_id=user_id)
    repository.update_user.return_value = None

    with pytest.raises(InactiveUserError):
        service.synchronize(VerifiedIdentity(user_id=user_id))

    repository.create_user.assert_not_called()
