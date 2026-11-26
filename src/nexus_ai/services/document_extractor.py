"""Extract normalized text from supported document formats."""

from pathlib import Path

from docx import Document
from pypdf import PdfReader

from nexus_ai.file_utils import FileValidationError, validate_file_extension
from nexus_ai.text_utils import normalize_text


class DocumentExtractionError(Exception):
    """Raised when document text extraction fails."""


def extract_text(file_path: Path) -> str:
    """Extract normalized text from a supported document."""
    if not file_path.is_file():
        raise DocumentExtractionError(
            "Document does not exist or is not a regular file."
        )

    try:
        extension = validate_file_extension(file_path.name)

        if extension in {".txt", ".md"}:
            text = file_path.read_text(encoding="utf-8")

        elif extension == ".pdf":
            reader = PdfReader(file_path)

            if reader.is_encrypted:
                raise DocumentExtractionError(
                    "Encrypted PDF documents are not supported."
                )

            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)

        elif extension == ".docx":
            document = Document(file_path)
            paragraphs = [
                paragraph.text
                for paragraph in document.paragraphs
                if paragraph.text.strip()
            ]
            text = "\n\n".join(paragraphs)

        else:
            raise DocumentExtractionError(f"Unsupported document format: {extension}")

    except DocumentExtractionError:
        raise

    except FileValidationError as exc:
        raise DocumentExtractionError(str(exc)) from exc

    except (OSError, UnicodeError, ValueError) as exc:
        raise DocumentExtractionError(
            "Unable to extract text from the document."
        ) from exc

    except Exception as exc:
        raise DocumentExtractionError("Document parsing failed.") from exc

    normalized_text = normalize_text(text)

    if not normalized_text:
        raise DocumentExtractionError("Document contains no extractable text.")

    return normalized_text
