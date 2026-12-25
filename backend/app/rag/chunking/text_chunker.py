
from typing import List
import re
from uuid import uuid4

from backend.app.rag.schemas.document import DocumentChunk


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int | None = None,
) -> List[str]:

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap is None:
        overlap = min(150, chunk_size // 10)

    if not isinstance(overlap, int) or isinstance(overlap, bool):
        raise TypeError("overlap must be an integer.")

    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            boundary = text.rfind(
                " ",
                start + chunk_size // 2,
                end,
            )

            if boundary != -1:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        # Calculate the desired next starting position.
        candidate = max(start + 1, end - overlap)

        # Prefer the next whitespace boundary.
        next_boundary = next(
            (
                index
                for index in range(candidate, end + 1)
                if text[index].isspace()
            ),
            None,
        )

        if next_boundary is not None:
            next_start = next_boundary + 1
        else:
            # Otherwise, use the preceding whitespace boundary.
            previous_boundary = text.rfind(
                " ",
                start,
                candidate,
            )

            if previous_boundary != -1:
                next_start = previous_boundary + 1
            else:
                # A long unbroken token may require a hard split.
                next_start = candidate

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def chunk_document(
    document: dict,
    document_id: str | None = None,
    chunk_size: int = 1000,
    overlap: int | None = None,
) -> list[DocumentChunk]:
    """
    Convert an extracted document into metadata-aware chunks.

    PDF page markers are retained so each chunk can be
    associated with its original page.
    """

    if not isinstance(document, dict):
        raise TypeError("Document must be a dictionary.")

    required_fields = {
        "filename",
        "file_type",
        "content",
    }

    missing_fields = required_fields - document.keys()

    if missing_fields:
        raise ValueError(
            f"Missing document fields: {sorted(missing_fields)}"
        )

    filename = document["filename"]
    file_type = document["file_type"]
    content = document["content"]

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Document filename cannot be empty.")

    if not isinstance(file_type, str) or not file_type.strip():
        raise ValueError("Document file type cannot be empty.")

    if not isinstance(content, str):
        raise TypeError("Document content must be a string.")

    if not content.strip():
        return []

    if document_id is None:
        document_id = str(uuid4())

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    page_sections = []

    if file_type.lower() == "pdf":
        pattern = re.compile(r"(?m)^\[Page (\d+)\]\s*$")
        matches = list(pattern.finditer(content))

        if matches:
            for index, match in enumerate(matches):
                start = match.end()
                end = (
                    matches[index + 1].start()
                    if index + 1 < len(matches)
                    else len(content)
                )

                page_text = content[start:end].strip()
                page_number = int(match.group(1))

                if page_text:
                    page_sections.append(
                        (page_number, page_text)
                    )
        else:
            page_sections.append((None, content))

    else:
        page_sections.append((None, content))

    result = []
    chunk_index = 0

    for page_number, page_text in page_sections:
        chunks = chunk_text(
            page_text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for chunk in chunks:
            result.append(
                DocumentChunk(
                    document_id=document_id,
                    source_filename=filename,
                    file_type=file_type,
                    content=chunk,
                    chunk_index=chunk_index,
                    page_number=page_number,
                    metadata={},
                )
            )

            chunk_index += 1

    return result
