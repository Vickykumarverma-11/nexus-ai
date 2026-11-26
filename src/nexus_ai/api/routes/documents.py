"""Document retrieval and deletion endpoints."""

import logging
import tempfile
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    status,
)

from nexus_ai.api.dependencies import (
    OrganizationDependency,
    get_document_ingestion_service,
    get_document_repository,
    get_document_storage,
)
from nexus_ai.api.schemas.documents import (
    DocumentRead,
    DocumentReadResponse,
)
from nexus_ai.exceptions import (
    DocumentConflictError,
    DocumentDeletionInProgressError,
    DocumentProcessingError,
)
from nexus_ai.file_utils import (
    FileValidationError,
    sanitize_filename,
    validate_file_extension,
)
from nexus_ai.models import (
    PaginatedResponse,
    PaginationMetadata,
    PaginationParams,
)
from nexus_ai.services.document_deletion import DocumentDeletionService
from nexus_ai.services.document_ingestion import DocumentIngestionService
from nexus_ai.services.interfaces import DocumentRepository, DocumentStorage

router = APIRouter(prefix="/documents", tags=["Documents"])
UPLOAD_FILE_REQUIRED = File(...)
UPLOAD_SOURCE_OPTIONAL = Form(default=None)
logger = logging.getLogger(__name__)

MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 1024 * 1024

IngestionDependency = Annotated[
    DocumentIngestionService,
    Depends(get_document_ingestion_service),
]
RepositoryDependency = Annotated[
    DocumentRepository,
    Depends(get_document_repository),
]

StorageDependency = Annotated[
    DocumentStorage,
    Depends(get_document_storage),
]


PaginationDependency = Annotated[
    PaginationParams,
    Depends(),
]


# noqa: B008
@router.post(
    "/upload",
    response_model=DocumentReadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a document",
)
def upload_document(
    organization_id: OrganizationDependency,
    ingestion_service: IngestionDependency,
    file: UploadFile = UPLOAD_FILE_REQUIRED,
    source: str | None = UPLOAD_SOURCE_OPTIONAL,
) -> DocumentReadResponse:
    """Upload a document and ingest it into the organization knowledge base."""

    filename = file.filename or ""

    try:
        validate_file_extension(filename)
        safe_filename = sanitize_filename(filename)
    except FileValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    temporary_directory: tempfile.TemporaryDirectory | None = None

    try:
        temporary_directory = tempfile.TemporaryDirectory(
            prefix="nexus-upload-",
        )

        temporary_path = Path(temporary_directory.name) / safe_filename

        total_bytes = 0

        with temporary_path.open("xb") as temporary_file:
            while chunk := file.file.read(UPLOAD_CHUNK_SIZE):
                total_bytes += len(chunk)

                if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail="Document exceeds the maximum upload size of 20 MB.",
                    )

                temporary_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded document is empty.",
            )

        try:
            document = ingestion_service.ingest(
                source_path=temporary_path,
                organization_id=organization_id,
                mime_type=file.content_type or "application/octet-stream",
                source=source,
            )
        except DocumentConflictError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        except DocumentProcessingError as exc:
            logger.exception("Document ingestion failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unable to process uploaded document.",
            ) from exc

        return DocumentReadResponse(
            data=DocumentRead.model_validate(document),
        )

    finally:
        if temporary_directory is not None:
            temporary_directory.cleanup()

        file.file.close()


@router.get(
    "",
    response_model=PaginatedResponse[DocumentRead],
    status_code=status.HTTP_200_OK,
    summary="List organization documents",
)
def list_documents(
    organization_id: OrganizationDependency,
    repository: RepositoryDependency,
    pagination: PaginationDependency,
) -> PaginatedResponse[DocumentRead]:
    """List documents belonging to the requesting organization."""
    offset = (pagination.page - 1) * pagination.page_size

    documents, total_items = repository.list_by_organization(
        organization_id,
        offset=offset,
        limit=pagination.page_size,
    )

    total_pages = (total_items + pagination.page_size - 1) // pagination.page_size

    return PaginatedResponse[DocumentRead](
        data=[DocumentRead.model_validate(document) for document in documents],
        pagination=PaginationMetadata(
            page=pagination.page,
            page_size=pagination.page_size,
            total_items=total_items,
            total_pages=total_pages,
        ),
    )


@router.get(
    "/{document_id}",
    response_model=DocumentReadResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve document metadata",
)
def get_document(
    document_id: UUID,
    organization_id: OrganizationDependency,
    repository: RepositoryDependency,
) -> DocumentReadResponse:
    """Retrieve a document belonging to the requesting organization."""
    document = repository.get_by_id(
        organization_id=organization_id,
        document_id=document_id,
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return DocumentReadResponse(
        data=DocumentRead.model_validate(document),
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
)
def delete_document(
    document_id: UUID,
    organization_id: OrganizationDependency,
    repository: RepositoryDependency,
    storage: StorageDependency,
) -> Response:
    """Delete a document and its stored file."""
    service = DocumentDeletionService(
        repository=repository,
        storage=storage,
    )

    try:
        deleted = service.delete(
            organization_id=organization_id,
            document_id=document_id,
        )
    except DocumentDeletionInProgressError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except DocumentProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to complete document deletion.",
        ) from exc

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return Response(status_code=status.HTTP_204_NO_CONTENT)
