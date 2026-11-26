"""SQLAlchemy repository for document chunks and vector embeddings."""

from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from nexus_ai.db.models.document import DocumentModel
from nexus_ai.db.models.document_chunk import DocumentChunkModel
from nexus_ai.models import DocumentChunk
from nexus_ai.services.embedding_validation import validate_embeddings


class SQLAlchemyDocumentChunkRepository:
    """Persist document chunks and perform vector similarity search."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        embedding_dimensions: int = 768,
    ) -> None:
        """Initialize the repository."""
        self._session_factory = session_factory
        self._embedding_dimensions = embedding_dimensions

    def save_chunks(
        self,
        organization_id: UUID,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Atomically replace a document's chunks and embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError(
                "The number of chunks must match the number of embeddings."
            )

        if not chunks:
            return

        document_ids = {chunk.document_id for chunk in chunks}

        if len(document_ids) != 1:
            raise ValueError("All chunks must belong to the same document.")

        document_id = next(iter(document_ids))

        validated_embeddings = validate_embeddings(
            embeddings,
            expected_dimensions=self._embedding_dimensions,
        )

        with self._session_factory() as session, session.begin():
            self._validate_document_ownership(
                session=session,
                organization_id=organization_id,
                document_id=document_id,
            )

            self._delete_existing_chunks(
                session=session,
                organization_id=organization_id,
                document_id=document_id,
            )

            records = [
                DocumentChunkModel(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    organization_id=organization_id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    embedding=embedding,
                    metadata_json={
                        **chunk.metadata,
                        "start_char": chunk.start_char,
                        "end_char": chunk.end_char,
                    },
                )
                for chunk, embedding in zip(
                    chunks,
                    validated_embeddings,
                    strict=True,
                )
            ]

            session.add_all(records)

    def get_chunks_by_document(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> list[DocumentChunk]:
        """Retrieve chunks for a document within an organization."""

        statement = (
            select(DocumentChunkModel)
            .where(
                DocumentChunkModel.organization_id == organization_id,
                DocumentChunkModel.document_id == document_id,
            )
            .order_by(DocumentChunkModel.chunk_index.asc())
        )

        with self._session_factory() as session:
            records = session.scalars(statement).all()

            return [self._to_domain(record) for record in records]

    def search_similar(
        self,
        organization_id: UUID,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        document_id: UUID | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Search chunks using cosine similarity.

        Args:
            organization_id: Tenant whose documents may be searched.
            query_embedding: Embedding vector for the search query.
            top_k: Maximum number of results to return.
            document_id: Optional document filter.

        Returns:
            Chunks paired with cosine similarity scores.
        """

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        validated_embedding = validate_embeddings(
            [query_embedding],
            expected_dimensions=self._embedding_dimensions,
        )[0]

        distance = DocumentChunkModel.embedding.cosine_distance(validated_embedding)

        statement = (
            select(
                DocumentChunkModel,
                distance.label("distance"),
            )
            .where(
                DocumentChunkModel.organization_id == organization_id,
            )
            .order_by(distance.asc())
            .limit(top_k)
        )

        if document_id is not None:
            statement = statement.where(
                DocumentChunkModel.document_id == document_id,
            )

        with self._session_factory() as session:
            results = session.execute(statement).all()

            return [
                (
                    self._to_domain(record),
                    float(1.0 - distance_value),
                )
                for record, distance_value in results
            ]

    def delete_by_document_id(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> int:
        """Delete chunks belonging to an organization and document."""

        statement = delete(DocumentChunkModel).where(
            DocumentChunkModel.organization_id == organization_id,
            DocumentChunkModel.document_id == document_id,
        )

        with self._session_factory() as session, session.begin():
            result = session.execute(statement)

            return result.rowcount or 0

    @staticmethod
    def _validate_document_ownership(
        *,
        session: Session,
        organization_id: UUID,
        document_id: UUID,
    ) -> None:
        """Ensure the document belongs to the specified organization."""

        statement = select(DocumentModel.document_id).where(
            DocumentModel.document_id == document_id,
            DocumentModel.organization_id == organization_id,
        )

        if session.scalar(statement) is None:
            raise ValueError("Document does not exist in the specified organization.")

    @staticmethod
    def _delete_existing_chunks(
        *,
        session: Session,
        organization_id: UUID,
        document_id: UUID,
    ) -> None:
        """Delete existing chunks before inserting replacements."""

        statement = delete(DocumentChunkModel).where(
            DocumentChunkModel.organization_id == organization_id,
            DocumentChunkModel.document_id == document_id,
        )

        session.execute(statement)

    @staticmethod
    def _to_domain(
        record: DocumentChunkModel,
    ) -> DocumentChunk:
        """Convert a database record into a domain chunk."""

        metadata = dict(record.metadata_json)

        start_char = metadata.pop("start_char", 0)
        end_char = metadata.pop(
            "end_char",
            start_char + len(record.content),
        )

        return DocumentChunk(
            chunk_id=record.chunk_id,
            document_id=record.document_id,
            content=record.content,
            chunk_index=record.chunk_index,
            start_char=start_char,
            end_char=end_char,
            metadata=metadata,
        )
