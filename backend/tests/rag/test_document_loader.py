
from io import BytesIO

import pytest

from backend.app.rag.ingestion.document_loader import (
    DocumentLoadError,
    load_document,
)


def test_load_txt_document():
    file = BytesIO(b"Password reset instructions.")

    result = load_document("guide.txt", file)

    assert result["filename"] == "guide.txt"
    assert result["file_type"] == "txt"
    assert result["content"] == "Password reset instructions."
    assert result["character_count"] == 28


def test_load_markdown_document():
    file = BytesIO(b"# Troubleshooting\nRestart the service.")

    result = load_document("guide.md", file)

    assert result["file_type"] == "md"
    assert "# Troubleshooting" in result["content"]


def test_reject_unsupported_file():
    file = BytesIO(b"some content")

    with pytest.raises(DocumentLoadError):
        load_document("guide.exe", file)


def test_reject_empty_filename():
    file = BytesIO(b"some content")

    with pytest.raises(DocumentLoadError):
        load_document("", file)


def test_reject_empty_document():
    file = BytesIO(b"   \n   ")

    with pytest.raises(DocumentLoadError):
        load_document("empty.txt", file)


def test_reject_invalid_utf8():
    file = BytesIO(b"\xff\xfe\xfa")

    with pytest.raises(DocumentLoadError):
        load_document("invalid.txt", file)


def test_pdf_without_extractable_text():
    # A valid empty PDF can be created in a later PDF-specific test.
    # This test currently verifies that malformed PDFs are rejected.
    file = BytesIO(b"not a valid PDF")

    with pytest.raises(DocumentLoadError):
        load_document("broken.pdf", file)
