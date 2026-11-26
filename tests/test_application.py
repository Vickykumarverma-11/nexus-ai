"""Tests for application dependency composition."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy.engine import Engine

from nexus_ai.application import ApplicationContainer
from nexus_ai.db.repositories import (
    SQLAlchemyDocumentRepository,
    SQLAlchemyMembershipRepository,
)
from nexus_ai.exceptions import DocumentStorageError
from nexus_ai.services.filesystem_storage import FileSystemDocumentStorage
from nexus_ai.services.identity_synchronization import (
    IdentitySynchronizationService,
)
from nexus_ai.settings import Settings


def test_application_container_initializes_document_storage(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "documents"
    settings = Settings(storage_dir=storage_dir, _env_file=None)

    application = ApplicationContainer(settings)

    assert application.settings is settings
    assert isinstance(
        application.document_storage,
        FileSystemDocumentStorage,
    )
    assert application.document_storage._base_dir == storage_dir.resolve()


def test_application_container_creates_storage_directory(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "nested" / "documents"
    settings = Settings(storage_dir=storage_dir, _env_file=None)

    assert not storage_dir.exists()

    ApplicationContainer(settings)

    assert storage_dir.is_dir()


def test_application_container_fails_when_storage_path_is_file(
    tmp_path: Path,
) -> None:
    storage_file = tmp_path / "documents"
    storage_file.write_text("not a directory", encoding="utf-8")

    settings = Settings(storage_dir=storage_file, _env_file=None)

    with pytest.raises(
        DocumentStorageError,
        match="Document storage is unavailable",
    ):
        ApplicationContainer(settings)


def test_application_container_initializes_database_dependencies(
    tmp_path: Path,
) -> None:
    settings = Settings(
        storage_dir=tmp_path / "documents",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    try:
        assert application.database_engine is not None
        assert application.session_factory is not None
        assert isinstance(
            application.document_repository,
            SQLAlchemyDocumentRepository,
        )
        assert isinstance(
            application.membership_repository,
            SQLAlchemyMembershipRepository,
        )
        assert isinstance(
            application.identity_synchronization_service,
            IdentitySynchronizationService,
        )
        assert (
            application.identity_synchronization_service._repository
            is application.membership_repository
        )
    finally:
        application.close()


def test_application_container_checks_database_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = MagicMock(spec=Engine)
    connection = engine.connect.return_value.__enter__.return_value

    monkeypatch.setattr(
        "nexus_ai.application.create_database_engine",
        lambda settings: engine,
    )
    monkeypatch.setattr(
        "nexus_ai.application.create_session_factory",
        lambda database_engine: MagicMock(),
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    try:
        application.start()
    finally:
        application.close()

    engine.connect.assert_called_once()
    connection.execute.assert_called_once()
    engine.dispose.assert_called_once()


def test_application_container_initializes_embedding_provider_lazily(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = MagicMock()
    monkeypatch.setattr(
        "nexus_ai.application.get_embedding_provider",
        factory,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    factory.assert_not_called()
    assert application._embedding_provider is None
    assert application._document_ingestion_service is None

    application.close()


def test_application_container_creates_embedding_provider_on_demand(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MagicMock()
    factory = MagicMock(return_value=provider)

    monkeypatch.setattr(
        "nexus_ai.application.get_embedding_provider",
        factory,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    try:
        first_service = application.get_document_ingestion_service()
        second_service = application.get_document_ingestion_service()

        assert first_service is second_service
        assert application._embedding_provider is provider
        factory.assert_called_once_with(settings)
    finally:
        application.close()


def test_application_container_closes_embedding_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MagicMock()
    monkeypatch.setattr(
        "nexus_ai.application.get_embedding_provider",
        lambda settings: provider,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    application.get_document_ingestion_service()
    application.close()

    provider.close.assert_called_once()
    assert application._embedding_provider is None
    application.database_engine.pool.dispose()


def test_application_container_closes_provider_without_close_method(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = object()

    monkeypatch.setattr(
        "nexus_ai.application.get_embedding_provider",
        lambda settings: provider,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    application.get_document_ingestion_service()
    application.close()

    assert application._embedding_provider is None


def test_application_container_creates_retrieval_service_on_demand(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MagicMock()
    factory = MagicMock(return_value=provider)

    monkeypatch.setattr(
        "nexus_ai.application.get_embedding_provider",
        factory,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    try:
        factory.assert_not_called()
        assert application._document_retrieval_service is None

        first_service = application.get_document_retrieval_service()
        second_service = application.get_document_retrieval_service()

        assert first_service is second_service
        assert application._embedding_provider is provider
        factory.assert_called_once_with(settings)
    finally:
        application.close()


def test_application_container_shares_embedding_provider_between_services(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MagicMock()
    factory = MagicMock(return_value=provider)

    monkeypatch.setattr(
        "nexus_ai.application.get_embedding_provider",
        factory,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    try:
        ingestion_service = application.get_document_ingestion_service()
        retrieval_service = application.get_document_retrieval_service()

        assert ingestion_service._embedding_provider is provider
        assert retrieval_service._embedding_provider is provider
        assert ingestion_service._vector_store is application.vector_store
        assert retrieval_service._vector_store is application.vector_store

        factory.assert_called_once_with(settings)
    finally:
        application.close()


def test_application_container_closes_shared_provider_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MagicMock()

    monkeypatch.setattr(
        "nexus_ai.application.get_embedding_provider",
        lambda settings: provider,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    application.get_document_ingestion_service()
    application.get_document_retrieval_service()
    application.close()

    provider.close.assert_called_once()
    assert application._embedding_provider is None


def test_application_container_initializes_llm_provider_lazily(
    tmp_path: Path,
) -> None:
    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    assert application._llm_provider is None

    application.close()


def test_application_container_creates_llm_provider_on_demand(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MagicMock()
    factory = MagicMock(return_value=provider)

    monkeypatch.setattr(
        "nexus_ai.application.OllamaGenerationProvider",
        factory,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    try:
        first_provider = application.get_llm_provider()
        second_provider = application.get_llm_provider()

        assert first_provider is provider
        assert second_provider is provider
        assert application._llm_provider is provider

        factory.assert_called_once_with(settings)
    finally:
        application.close()


def test_application_container_closes_llm_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MagicMock()

    monkeypatch.setattr(
        "nexus_ai.application.OllamaGenerationProvider",
        lambda settings: provider,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    application.get_llm_provider()
    application.close()

    provider.close.assert_called_once()
    assert application._llm_provider is None


def test_application_container_closes_embedding_and_llm_providers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_provider = MagicMock()
    llm_provider = MagicMock()

    monkeypatch.setattr(
        "nexus_ai.application.get_embedding_provider",
        lambda settings: embedding_provider,
    )
    monkeypatch.setattr(
        "nexus_ai.application.OllamaGenerationProvider",
        lambda settings: llm_provider,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    application.get_document_ingestion_service()
    application.get_llm_provider()
    application.close()

    embedding_provider.close.assert_called_once()
    llm_provider.close.assert_called_once()

    assert application._embedding_provider is None
    assert application._llm_provider is None


def test_application_container_creates_rag_service_on_demand(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rag_service_factory = MagicMock()
    rag_service = rag_service_factory.return_value

    monkeypatch.setattr(
        "nexus_ai.application.DocumentRAGService",
        rag_service_factory,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    try:
        assert application._document_rag_service is None

        first_service = application.get_document_rag_service()
        second_service = application.get_document_rag_service()

        assert first_service is second_service
        assert first_service is rag_service

        rag_service_factory.assert_called_once()
        assert application._document_rag_service is rag_service
    finally:
        application.close()


def test_application_container_shares_retrieval_and_llm_dependencies_with_rag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_provider = MagicMock()
    llm_provider = MagicMock()

    monkeypatch.setattr(
        "nexus_ai.application.get_embedding_provider",
        lambda settings: embedding_provider,
    )
    monkeypatch.setattr(
        "nexus_ai.application.OllamaGenerationProvider",
        lambda settings: llm_provider,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    try:
        rag_service = application.get_document_rag_service()

        assert (
            rag_service._retrieval_service
            is application.get_document_retrieval_service()
        )
        assert rag_service._llm_provider is llm_provider
        assert rag_service._retrieval_service._embedding_provider is (
            embedding_provider
        )
    finally:
        application.close()


def test_application_container_closes_llm_provider_after_rag_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_provider = MagicMock()
    llm_provider = MagicMock()

    monkeypatch.setattr(
        "nexus_ai.application.get_embedding_provider",
        lambda settings: embedding_provider,
    )
    monkeypatch.setattr(
        "nexus_ai.application.OllamaGenerationProvider",
        lambda settings: llm_provider,
    )

    settings = Settings(
        storage_dir=tmp_path / "documents",
        environment="test",
        _env_file=None,
    )

    application = ApplicationContainer(settings)

    application.get_document_rag_service()
    application.close()

    llm_provider.close.assert_called_once()
    embedding_provider.close.assert_called_once()

    assert application._llm_provider is None
    assert application._embedding_provider is None
