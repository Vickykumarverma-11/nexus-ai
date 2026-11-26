"""SQLAlchemy implementation of membership repository."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from nexus_ai.db.models.membership import MembershipModel
from nexus_ai.db.models.organization import OrganizationModel
from nexus_ai.db.models.user import UserModel
from nexus_ai.models import OrganizationMembership, UserIdentity


class SQLAlchemyMembershipRepository:
    """Manage application users and organization memberships."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def get_user(self, user_id: UUID) -> UserIdentity | None:
        """Find an active application user."""
        statement = select(UserModel).where(
            UserModel.user_id == user_id,
            UserModel.is_active.is_(True),
        )

        with self._session_factory() as session:
            record = session.scalar(statement)
            if record is None:
                return None

            return UserIdentity(
                user_id=record.user_id,
                email=record.email,
                display_name=record.display_name,
                is_active=record.is_active,
            )

    def get_user_by_id(self, user_id: UUID) -> UserIdentity | None:
        """Find a user, including inactive users."""
        statement = select(UserModel).where(UserModel.user_id == user_id)

        with self._session_factory() as session:
            record = session.scalar(statement)

            if record is None:
                return None

            return UserIdentity(
                user_id=record.user_id,
                email=record.email,
                display_name=record.display_name,
                is_active=record.is_active,
            )

    def update_user(self, user: UserIdentity) -> UserIdentity | None:
        """Update profile fields for an existing active user."""
        with self._session_factory() as session, session.begin():
            record = session.scalar(
                select(UserModel).where(
                    UserModel.user_id == user.user_id,
                    UserModel.is_active.is_(True),
                )
            )

            if record is None:
                return None

            record.email = user.email
            record.display_name = user.display_name
            session.flush()

            return UserIdentity(
                user_id=record.user_id,
                email=record.email,
                display_name=record.display_name,
                is_active=record.is_active,
            )

    def create_user(self, user: UserIdentity) -> UserIdentity:
        """Create an application user."""
        with self._session_factory() as session, session.begin():
            record = UserModel(
                user_id=user.user_id,
                email=user.email,
                display_name=user.display_name,
                is_active=user.is_active,
            )
            session.add(record)
            session.flush()

            return UserIdentity(
                user_id=record.user_id,
                email=record.email,
                display_name=record.display_name,
                is_active=record.is_active,
            )

    def get_active_memberships(
        self,
        user_id: UUID,
    ) -> list[OrganizationMembership]:
        """Return memberships for active users and organizations."""
        statement = (
            select(MembershipModel)
            .join(UserModel, UserModel.user_id == MembershipModel.user_id)
            .join(
                OrganizationModel,
                OrganizationModel.organization_id == MembershipModel.organization_id,
            )
            .where(
                MembershipModel.user_id == user_id,
                MembershipModel.is_active.is_(True),
                UserModel.is_active.is_(True),
                OrganizationModel.is_active.is_(True),
            )
            .order_by(MembershipModel.created_at.asc())
        )

        with self._session_factory() as session:
            records = session.scalars(statement).all()

            return [
                OrganizationMembership(
                    membership_id=record.membership_id,
                    user_id=record.user_id,
                    organization_id=record.organization_id,
                    role=record.role,
                    is_active=record.is_active,
                    created_at=record.created_at,
                )
                for record in records
            ]

    def get_active_membership(
        self,
        user_id: UUID,
        organization_id: UUID,
    ) -> OrganizationMembership | None:
        """Find an active membership for a specific organization."""
        statement = (
            select(MembershipModel)
            .join(UserModel, UserModel.user_id == MembershipModel.user_id)
            .join(
                OrganizationModel,
                OrganizationModel.organization_id == MembershipModel.organization_id,
            )
            .where(
                MembershipModel.user_id == user_id,
                MembershipModel.organization_id == organization_id,
                MembershipModel.is_active.is_(True),
                UserModel.is_active.is_(True),
                OrganizationModel.is_active.is_(True),
            )
        )

        with self._session_factory() as session:
            record = session.scalar(statement)
            if record is None:
                return None

            return OrganizationMembership(
                membership_id=record.membership_id,
                user_id=record.user_id,
                organization_id=record.organization_id,
                role=record.role,
                is_active=record.is_active,
                created_at=record.created_at,
            )
