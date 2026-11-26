"""Dependencies shared by API routes."""

from typing import Annotated
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from nexus_ai.services.document_ingestion import DocumentIngestionService
from nexus_ai.services.document_rag import DocumentRAGService
from nexus_ai.services.document_retrieval import DocumentRetrievalService
from nexus_ai.services.identity_synchronization import (
    IdentitySynchronizationService,
    InactiveUserError,
    VerifiedIdentity,
)
from nexus_ai.services.interfaces import (
    DocumentRepository,
    DocumentStorage,
    MembershipRepository,
)
from nexus_ai.services.jwt_authentication import (
    AuthenticatedUser,
    AuthenticationError,
    AuthenticationServiceUnavailableError,
    JWTAuthenticationService,
)


def get_document_repository(request: Request) -> DocumentRepository:
    """Return the application document repository."""
    repository = getattr(request.app.state, "document_repository", None)

    if repository is None:
        raise RuntimeError("Document repository is not initialized.")

    return repository


def get_document_storage(request: Request) -> DocumentStorage:
    """Return the application document storage."""
    storage = getattr(request.app.state, "document_storage", None)

    if storage is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document storage is not available.",
        )

    return storage


security = HTTPBearer(auto_error=False)


def get_jwt_authentication_service(
    request: Request,
) -> JWTAuthenticationService:
    """Return the JWT authentication service."""
    return JWTAuthenticationService(request.app.state.settings)


def get_identity_synchronization_service(
    request: Request,
) -> IdentitySynchronizationService:
    """Return the identity synchronization service."""

    service = getattr(
        request.app.state,
        "identity_synchronization_service",
        None,
    )

    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Identity synchronization is not available.",
        )

    return service


def get_current_user(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(security),
    ],
) -> AuthenticatedUser:
    """Authenticate and synchronize the current API user."""

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        authentication_service = get_jwt_authentication_service(request)
        identity = authentication_service.authenticate(credentials.credentials)

        synchronization_service = get_identity_synchronization_service(request)

        synchronization_service.synchronize(
            VerifiedIdentity(
                user_id=identity.user_id,
                email=identity.email,
                display_name=identity.display_name,
            )
        )

        return identity

    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    except InactiveUserError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        ) from exc

    except AuthenticationServiceUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Identity provider is unavailable.",
        ) from exc


CurrentUserDependency = Annotated[
    AuthenticatedUser,
    Depends(get_current_user),
]


def get_current_organization_id(
    request: Request,
    current_user: CurrentUserDependency,
    organization_id: Annotated[
        UUID | None,
        Header(alias="X-Organization-ID"),
    ] = None,
) -> UUID:
    """Resolve organization access through active membership."""

    if organization_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Organization ID is required.",
        )

    repository: MembershipRepository | None = getattr(
        request.app.state,
        "membership_repository",
        None,
    )

    if repository is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Membership service is not available.",
        )

    membership = repository.get_active_membership(
        user_id=current_user.user_id,
        organization_id=organization_id,
    )

    if membership is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this organization.",
        )

    return organization_id


OrganizationDependency = Annotated[
    UUID,
    Depends(get_current_organization_id),
]


def get_document_ingestion_service(request: Request) -> DocumentIngestionService:
    """Return the application document ingestion service."""
    service = getattr(
        request.app.state,
        "document_ingestion_service",
        None,
    )

    if callable(service):
        service = service()

    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document ingestion is not available.",
        )

    return service


def get_document_retrieval_service(
    request: Request,
) -> DocumentRetrievalService:
    """Return the application document retrieval service."""
    service = getattr(
        request.app.state,
        "document_retrieval_service",
        None,
    )

    if callable(service):
        service = service()

    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document retrieval is not available.",
        )

    return service


def get_document_rag_service(request: Request) -> DocumentRAGService:
    """Return the application document RAG service."""
    service = getattr(
        request.app.state,
        "document_rag_service",
        None,
    )

    if callable(service):
        service = service()

    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document RAG is not available.",
        )

    return service
