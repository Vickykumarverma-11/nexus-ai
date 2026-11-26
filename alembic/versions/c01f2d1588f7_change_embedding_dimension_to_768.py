"""change embedding dimension to 768

Revision ID: c01f2d1588f7
Revises: efe81808d69d
Create Date: 2026-11-20 14:19:51.542301
"""

from collections.abc import Sequence

from alembic import op
from pgvector.sqlalchemy import Vector

revision: str = "c01f2d1588f7"
down_revision: str | Sequence[str] | None = "efe81808d69d"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _ensure_no_chunks() -> None:
    """Prevent changing dimensions when embeddings already exist."""
    connection = op.get_bind()

    chunk_count = connection.exec_driver_sql(
        "SELECT COUNT(*) FROM document_chunks"
    ).scalar_one()

    if chunk_count:
        raise RuntimeError(
            "Cannot change embedding dimensions while document_chunks "
            f"contains {chunk_count} rows. Re-embed existing documents "
            "before changing the vector dimension."
        )


def upgrade() -> None:
    """Change embedding dimension from 1536 to 768."""
    _ensure_no_chunks()

    op.drop_index(
        "ix_document_chunks_embedding",
        table_name="document_chunks",
    )

    op.alter_column(
        "document_chunks",
        "embedding",
        existing_type=Vector(1536),
        type_=Vector(768),
        existing_nullable=False,
        postgresql_using="embedding::vector(768)",
    )

    op.create_index(
        "ix_document_chunks_embedding",
        "document_chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    """Restore 1536 dimensions only when no chunks exist."""
    _ensure_no_chunks()

    op.drop_index(
        "ix_document_chunks_embedding",
        table_name="document_chunks",
    )

    op.alter_column(
        "document_chunks",
        "embedding",
        existing_type=Vector(768),
        type_=Vector(1536),
        existing_nullable=False,
        postgresql_using="embedding::vector(1536)",
    )

    op.create_index(
        "ix_document_chunks_embedding",
        "document_chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
