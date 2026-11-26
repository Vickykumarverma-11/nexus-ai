"""ensure pgvector extension

Revision ID: efe81808d69d
Revises: 241cda342d5f
Create Date: 2026-11-20 14:15:56.824813
"""

from collections.abc import Sequence

from alembic import op

revision: str = "efe81808d69d"
down_revision: str | Sequence[str] | None = "241cda342d5f"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Ensure the PostgreSQL pgvector extension exists."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    """Keep pgvector installed; other database objects may depend on it."""
    pass
