"""Tests for the SQLAlchemy membership repository."""

from collections.abc import Generator
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from nexus_ai.db.base import Base
from nexus_ai.db.models.membership import MembershipModel
from nexus_ai.db.models.organization import OrganizationModel
from nexus_ai.db.models.user import UserModel
from nexus_ai.db.repositories.membership_repository import (
    SQLAlchemyMembershipRepository,
)
from nexus_ai.models import UserIdentity


@pytest.fixture
def repository() -> Generator[
    tuple[SQLAlchemyMembershipRepository, sessionmaker[Session]]
]:
    """Create a repository backed by an isolated in-memory database."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    session_factory = sessionmaker(
        bind=engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )

    try:
        yield SQLAlchemyMembershipRepository(session_factory), session_factory
    finally:
        engine.dispose()


def create_user(
    session: Session,
    *,
    user_id=None,
    is_active: bool = True,
) -> UserModel:
    """Create a database user for testing."""
    user = UserModel(
        user_id=user_id or uuid4(),
        email="test@example.com",
        display_name="Test User",
        is_active=is_active,
    )
    session.add(user)
    session.flush()
    return user


def create_organization(
    session: Session,
    *,
    is_active: bool = True,
) -> OrganizationModel:
    """Create an organization for testing."""
    organization = OrganizationModel(
        name="Test Organization",
        slug=f"test-{uuid4().hex}",
        is_active=is_active,
    )
    session.add(organization)
    session.flush()
    return organization


def create_membership(
    session: Session,
    user_id,
    organization_id,
    *,
    role: str = "member",
    is_active: bool = True,
) -> MembershipModel:
    """Create an organization membership for testing."""
    membership = MembershipModel(
        user_id=user_id,
        organization_id=organization_id,
        role=role,
        is_active=is_active,
    )
    session.add(membership)
    session.flush()
    return membership


def test_create_and_get_user(repository) -> None:
    repository_instance, _ = repository
    user = UserIdentity(
        user_id=uuid4(),
        email="vicky@example.com",
        display_name="Vicky",
    )

    created = repository_instance.create_user(user)
    retrieved = repository_instance.get_user(user.user_id)

    assert created.user_id == user.user_id
    assert retrieved is not None
    assert retrieved.email == "vicky@example.com"
    assert retrieved.display_name == "Vicky"
    assert retrieved.is_active is True


def test_get_user_returns_none_for_missing_user(repository) -> None:
    repository_instance, _ = repository

    assert repository_instance.get_user(uuid4()) is None


def test_get_user_returns_none_for_inactive_user(repository) -> None:
    repository_instance, session_factory = repository
    user_id = uuid4()

    with session_factory() as session, session.begin():
        create_user(session, user_id=user_id, is_active=False)

    assert repository_instance.get_user(user_id) is None


def test_get_user_by_id_returns_inactive_user(repository) -> None:
    repository_instance, session_factory = repository
    user_id = uuid4()

    with session_factory() as session, session.begin():
        create_user(session, user_id=user_id, is_active=False)

    retrieved = repository_instance.get_user_by_id(user_id)

    assert retrieved is not None
    assert retrieved.user_id == user_id
    assert retrieved.is_active is False


def test_get_user_by_id_returns_none_for_missing_user(repository) -> None:
    repository_instance, _ = repository

    assert repository_instance.get_user_by_id(uuid4()) is None


def test_update_user_updates_profile_without_reactivating_inactive_user(
    repository,
) -> None:
    repository_instance, session_factory = repository
    user_id = uuid4()

    with session_factory() as session, session.begin():
        create_user(session, user_id=user_id, is_active=False)

    updated = repository_instance.update_user(
        UserIdentity(
            user_id=user_id,
            email="updated@example.com",
            display_name="Updated User",
            is_active=True,
        )
    )

    assert updated is None

    stored = repository_instance.get_user_by_id(user_id)

    assert stored is not None
    assert stored.email == "test@example.com"
    assert stored.display_name == "Test User"
    assert stored.is_active is False


def test_update_user_updates_active_user_profile(repository) -> None:
    repository_instance, session_factory = repository
    user_id = uuid4()

    with session_factory() as session, session.begin():
        create_user(session, user_id=user_id)

    updated = repository_instance.update_user(
        UserIdentity(
            user_id=user_id,
            email="updated@example.com",
            display_name="Updated User",
        )
    )

    assert updated is not None
    assert updated.email == "updated@example.com"
    assert updated.display_name == "Updated User"
    assert updated.is_active is True


def test_get_active_memberships_returns_only_active_memberships(
    repository,
) -> None:
    repository_instance, session_factory = repository
    user_id = uuid4()

    with session_factory() as session, session.begin():
        user = create_user(session, user_id=user_id)
        active_org = create_organization(session)
        inactive_membership_org = create_organization(session)

        active_membership = create_membership(
            session,
            user.user_id,
            active_org.organization_id,
            role="admin",
        )
        create_membership(
            session,
            user.user_id,
            inactive_membership_org.organization_id,
            is_active=False,
        )

    memberships = repository_instance.get_active_memberships(user_id)

    assert len(memberships) == 1
    assert memberships[0].membership_id == active_membership.membership_id
    assert memberships[0].role == "admin"


def test_get_active_memberships_excludes_inactive_user(repository) -> None:
    repository_instance, session_factory = repository
    user_id = uuid4()

    with session_factory() as session, session.begin():
        user = create_user(session, user_id=user_id, is_active=False)
        organization = create_organization(session)
        create_membership(
            session,
            user.user_id,
            organization.organization_id,
        )

    assert repository_instance.get_active_memberships(user_id) == []


def test_get_active_memberships_excludes_inactive_organization(
    repository,
) -> None:
    repository_instance, session_factory = repository
    user_id = uuid4()

    with session_factory() as session, session.begin():
        user = create_user(session, user_id=user_id)
        organization = create_organization(session, is_active=False)
        create_membership(
            session,
            user.user_id,
            organization.organization_id,
        )

    assert repository_instance.get_active_memberships(user_id) == []


def test_get_active_memberships_does_not_cross_users(repository) -> None:
    repository_instance, session_factory = repository
    first_user_id = uuid4()
    second_user_id = uuid4()

    with session_factory() as session, session.begin():
        create_user(session, user_id=first_user_id)
        second_user = create_user(session, user_id=second_user_id)
        organization = create_organization(session)

        create_membership(
            session,
            second_user.user_id,
            organization.organization_id,
        )

    assert repository_instance.get_active_memberships(first_user_id) == []
    assert len(repository_instance.get_active_memberships(second_user_id)) == 1


def test_get_active_membership_for_specific_organization(repository) -> None:
    repository_instance, session_factory = repository
    user_id = uuid4()

    with session_factory() as session, session.begin():
        user = create_user(session, user_id=user_id)
        first_org = create_organization(session)
        second_org = create_organization(session)

        first_membership = create_membership(
            session,
            user.user_id,
            first_org.organization_id,
        )
        create_membership(
            session,
            user.user_id,
            second_org.organization_id,
        )

    result = repository_instance.get_active_membership(
        user_id,
        first_org.organization_id,
    )

    assert result is not None
    assert result.membership_id == first_membership.membership_id
    assert result.organization_id == first_org.organization_id


def test_get_active_membership_returns_none_for_missing_membership(
    repository,
) -> None:
    repository_instance, _ = repository

    assert repository_instance.get_active_membership(uuid4(), uuid4()) is None
