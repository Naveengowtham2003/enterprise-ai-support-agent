
from pathlib import Path
from typing import BinaryIO

from docx import Document
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".markdown",
    ".docx",
}


class DocumentLoadError(Exception):
    """Raised when a document cannot be loaded or processed."""


def _validate_extension(filename: str) -> str:
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported file type: {extension or 'no extension'}"
        )

    return extension


def _read_text_file(file: BinaryIO) -> str:
    try:
        content = file.read()
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentLoadError(
            "Text document must use UTF-8 encoding."
        ) from exc


def _read_pdf_file(file: BinaryIO) -> str:
    try:
        reader = PdfReader(file)

        if reader.is_encrypted:
            raise DocumentLoadError(
                "Encrypted PDF documents are not supported."
            )

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""

                if page_text.strip():
                    pages.append(
                        f"[Page {page_number}]\n{page_text}"
                    )
            except Exception as exc:
                raise DocumentLoadError(
                    f"Failed to extract PDF page {page_number}."
                ) from exc

        return "\n\n".join(pages)

    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(
            "Unable to read the PDF document."
        ) from exc


def _read_docx_file(file: BinaryIO) -> str:
    try:
        document = Document(file)

        sections = []

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()

            if text:
                sections.append(text)

        # Extract table contents as well.
        for table in document.tables:
            for row in table.rows:
                cells = [
                    cell.text.strip()
                    for cell in row.cells
                    if cell.text.strip()
                ]

                if cells:
                    sections.append(" | ".join(cells))

        return "\n\n".join(sections)

    except Exception as exc:
        raise DocumentLoadError(
            "Unable to read the DOCX document."
        ) from exc


def load_document(
    filename: str,
    file: BinaryIO,
) -> dict:
    """
    Extract text and metadata from a supported document.

    Returns filename, file type, extracted content,
    and character count.
    """

    if not isinstance(filename, str) or not filename.strip():
        raise DocumentLoadError("Filename cannot be empty.")

    extension = _validate_extension(filename)

    if extension in {".txt", ".md", ".markdown"}:
        content = _read_text_file(file)

    elif extension == ".pdf":
        content = _read_pdf_file(file)

    elif extension == ".docx":
        content = _read_docx_file(file)

    if not content or not content.strip():
        raise DocumentLoadError(
            "The document contains no extractable text."
        )

    cleaned_content = content.strip()

    return {
        "filename": Path(filename).name,
        "file_type": extension.lstrip("."),
        "content": cleaned_content,
        "character_count": len(cleaned_content),
    }
