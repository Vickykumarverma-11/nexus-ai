"""add document deletion claims

Revision ID: 79f0e07fceb0
Revises: 0a399e64e7d2
Create Date: 2026-11-17 16:37:22.688044
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "79f0e07fceb0"
down_revision: str | Sequence[str] | None = "0a399e64e7d2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add distributed deletion claim fields."""
    op.add_column(
        "documents",
        sa.Column(
            "deletion_claim_token",
            sa.Uuid(as_uuid=True),
            nullable=True,
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "deletion_claim_expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )

    op.create_index(
        "ix_documents_deletion_claim_expiry",
        "documents",
        ["deletion_status", "deletion_claim_expires_at"],
    )


def downgrade() -> None:
    """Remove distributed deletion claim fields."""
    op.drop_index(
        "ix_documents_deletion_claim_expiry",
        table_name="documents",
    )
    op.drop_column("documents", "deletion_claim_expires_at")
    op.drop_column("documents", "deletion_claim_token")
