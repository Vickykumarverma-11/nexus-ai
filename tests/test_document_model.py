"""Tests for document database models."""

from sqlalchemy import UniqueConstraint

from nexus_ai.db.base import Base
from nexus_ai.db.models import DocumentModel


def test_document_model_uses_documents_table() -> None:
    assert DocumentModel.__tablename__ == "documents"


def test_document_model_has_uuid_primary_key() -> None:
    primary_key = DocumentModel.__table__.primary_key

    assert len(primary_key.columns) == 1
    assert primary_key.columns.keys() == ["document_id"]


def test_document_model_enforces_organization_checksum_uniqueness() -> None:
    constraints = DocumentModel.__table__.constraints

    constraint = next(
        item for item in constraints if isinstance(item, UniqueConstraint)
    )

    assert constraint.name == "uq_documents_organization_checksum"
    assert [column.name for column in constraint.columns] == [
        "organization_id",
        "checksum_sha256",
    ]


def test_document_model_has_required_metadata_columns() -> None:
    expected_columns = {
        "organization_id",
        "filename",
        "extension",
        "mime_type",
        "size_bytes",
        "status",
        "checksum_sha256",
        "metadata",
        "processed_at",
        "created_at",
        "updated_at",
    }

    assert expected_columns.issubset(set(DocumentModel.__table__.columns.keys()))


def test_document_model_generates_uuid_default() -> None:
    default = DocumentModel.__table__.c.document_id.default

    assert default is not None
    assert default.is_callable


def test_document_model_is_registered_with_base() -> None:
    assert "documents" in Base.metadata.tables
