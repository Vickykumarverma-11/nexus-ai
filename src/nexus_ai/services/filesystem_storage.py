"""Filesystem-backed document storage."""

import shutil
import tempfile
from pathlib import Path
from uuid import UUID

from nexus_ai.exceptions import DocumentStorageError
from nexus_ai.file_utils import sanitize_filename
from nexus_ai.models import DocumentMetadata


class FileSystemDocumentStorage:
    """Store documents in organization-isolated filesystem directories."""

    def __init__(self, base_dir: Path) -> None:
        """Initialize storage with a configured base directory."""
        self._base_dir = base_dir.expanduser().resolve()

    def save(
        self,
        source: Path,
        document: DocumentMetadata,
    ) -> Path:
        """Atomically copy a document into its organization directory."""
        if not source.is_file():
            raise DocumentStorageError(
                "Source document does not exist or is not a regular file."
            )

        try:
            document_dir = self._document_directory(
                document.organization_id,
                document.document_id,
            )
            document_dir.mkdir(parents=True, exist_ok=True)

            filename = sanitize_filename(document.filename)
            destination = document_dir / filename

            self._ensure_inside_base(destination)

            if destination.exists():
                raise DocumentStorageError(
                    "A document with this identifier already exists."
                )

            temporary_path: Path | None = None

            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=document_dir,
                    prefix=".upload-",
                    suffix=".tmp",
                    delete=False,
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)

                    with source.open("rb") as source_file:
                        shutil.copyfileobj(
                            source_file,
                            temporary_file,
                            length=1024 * 1024,
                        )

                    temporary_file.flush()

                # Hard-link creation fails if the destination already exists.
                destination.hardlink_to(temporary_path)

            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
            return destination.resolve()

        except DocumentStorageError:
            raise
        except OSError as exc:
            raise DocumentStorageError("Unable to store the document.") from exc

    def get_path(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> Path | None:
        """Find a document using its organization and document identifiers."""
        try:
            document_dir = self._document_directory(
                organization_id,
                document_id,
            )

            if not document_dir.exists():
                return None

            self._ensure_inside_base(document_dir)

            if not document_dir.is_dir():
                return None

            files = [
                path
                for path in document_dir.iterdir()
                if path.is_file() and not path.is_symlink()
            ]

            if not files:
                return None

            if len(files) != 1:
                raise DocumentStorageError(
                    "Document storage directory contains unexpected files."
                )

            result = files[0].resolve()
            self._ensure_inside_base(result)

            return result

        except DocumentStorageError:
            raise
        except OSError as exc:
            raise DocumentStorageError(
                "Unable to retrieve the stored document."
            ) from exc

    def delete(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> bool:
        """Delete a document directory belonging to the specified organization."""
        try:
            document_dir = self._document_directory(
                organization_id,
                document_id,
            )

            if not document_dir.exists():
                return False

            self._ensure_inside_base(document_dir)

            if not document_dir.is_dir():
                return False

            shutil.rmtree(document_dir)
            return True

        except DocumentStorageError:
            raise
        except OSError as exc:
            raise DocumentStorageError("Unable to delete the stored document.") from exc

    def _document_directory(
        self,
        organization_id: UUID,
        document_id: UUID,
    ) -> Path:
        """Build and validate an organization-specific document directory."""
        candidate = self._base_dir / str(organization_id) / str(document_id)

        self._ensure_inside_base(candidate)
        return candidate

    def _ensure_inside_base(self, path: Path) -> None:
        """Reject paths that resolve outside the configured storage root."""
        resolved = path.resolve()

        if not resolved.is_relative_to(self._base_dir):
            raise DocumentStorageError(
                "Storage path must remain inside the configured directory."
            )
