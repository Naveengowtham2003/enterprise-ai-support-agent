
import pytest

from backend.app.rag.chunking.text_chunker import chunk_document
from backend.app.rag.schemas.document import DocumentChunk


def test_chunk_document_returns_document_chunks():
    document = {
        "filename": "vpn_guide.txt",
        "file_type": "txt",
        "content": "This is a VPN troubleshooting guide.",
    }

    chunks = chunk_document(document, document_id="doc-001")

    assert len(chunks) == 1
    assert isinstance(chunks[0], DocumentChunk)


def test_chunk_document_preserves_metadata():
    document = {
        "filename": "network_guide.md",
        "file_type": "md",
        "content": "Restart the network adapter.",
    }

    chunks = chunk_document(document, document_id="doc-002")

    chunk = chunks[0]

    assert chunk.document_id == "doc-002"
    assert chunk.source_filename == "network_guide.md"
    assert chunk.file_type == "md"
    assert chunk.chunk_index == 0
    assert chunk.page_number is None


def test_chunk_document_assigns_sequential_indexes():
    document = {
        "filename": "guide.txt",
        "file_type": "txt",
        "content": " ".join(["troubleshooting"] * 100),
    }

    chunks = chunk_document(
        document,
        document_id="doc-003",
        chunk_size=100,
        overlap=10,
    )

    assert len(chunks) > 1

    assert [
        chunk.chunk_index for chunk in chunks
    ] == list(range(len(chunks)))


def test_pdf_chunks_preserve_page_numbers():
    document = {
        "filename": "manual.pdf",
        "file_type": "pdf",
        "content": (
            "[Page 1]\nVPN setup instructions.\n\n"
            "[Page 2]\nVPN troubleshooting instructions."
        ),
    }

    chunks = chunk_document(document, document_id="doc-004")

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2


def test_chunk_document_rejects_missing_fields():
    with pytest.raises(ValueError, match="Missing document fields"):
        chunk_document({"filename": "guide.txt"})


def test_chunk_document_rejects_invalid_document():
    with pytest.raises(TypeError):
        chunk_document("not a document")


def test_chunk_document_returns_empty_for_empty_content():
    document = {
        "filename": "empty.txt",
        "file_type": "txt",
        "content": "   ",
    }

    assert chunk_document(document) == []


def test_chunk_document_rejects_empty_document_id():
    document = {
        "filename": "guide.txt",
        "file_type": "txt",
        "content": "Some content.",
    }

    with pytest.raises(ValueError, match="Document ID"):
        chunk_document(document, document_id=" ")
