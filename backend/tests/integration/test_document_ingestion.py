
from io import BytesIO

import pytest
from sqlalchemy import func, select

from backend.app.models.document import Document, DocumentChunk
from backend.app.rag.ingestion import ingestion_service
from backend.app.rag.ingestion.ingestion_service import ingest_document


class FakeEmbeddingService:
    """Generate deterministic 384-dimensional test embeddings."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        embeddings = []

        for index, _ in enumerate(texts):
            vector = [0.0] * 384
            vector[index % 384] = 1.0
            embeddings.append(vector)

        return embeddings


class FailingEmbeddingService:
    """Simulate an embedding provider failure."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("Simulated embedding failure.")


def count_documents(db) -> int:
    return db.scalar(
        select(func.count()).select_from(Document)
    )


def count_chunks(db) -> int:
    return db.scalar(
        select(func.count()).select_from(DocumentChunk)
    )


def test_ingest_text_document_successfully(pg_db):
    content = (
        "Password reset instructions for employees. "
        "Open the company portal and select forgot password. "
        "Follow the verification instructions to reset your password."
    )

    document = ingest_document(
        db=pg_db,
        filename="password-guide.txt",
        file=BytesIO(content.encode("utf-8")),
        embedding_service=FakeEmbeddingService(),
        chunk_size=60,
        overlap=10,
    )

    assert document.id is not None
    assert document.source_filename == "password-guide.txt"
    assert document.file_type == "txt"
    assert len(document.content_hash) == 64

    saved_document = pg_db.get(Document, document.id)

    assert saved_document is not None

    chunks = pg_db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document.id)
        .order_by(DocumentChunk.chunk_index)
    ).all()

    assert len(chunks) > 1
    assert [chunk.chunk_index for chunk in chunks] == list(
        range(len(chunks))
    )

    for chunk in chunks:
        assert len(chunk.embedding) == 384
        assert chunk.content.strip()
        assert chunk.page_number is None


def test_ingestion_preserves_document_hash(pg_db):
    content = "Internal IT support instructions."

    first = ingest_document(
        db=pg_db,
        filename="first.txt",
        file=BytesIO(content.encode("utf-8")),
        embedding_service=FakeEmbeddingService(),
    )

    second = ingest_document(
        db=pg_db,
        filename="second.txt",
        file=BytesIO(content.encode("utf-8")),
        embedding_service=FakeEmbeddingService(),
    )

    assert first.content_hash == second.content_hash
    assert first.id != second.id


def test_embedding_failure_does_not_persist_document(pg_db):
    with pytest.raises(
        RuntimeError,
        match="Simulated embedding failure",
    ):
        ingest_document(
            db=pg_db,
            filename="failure.txt",
            file=BytesIO(b"Some support documentation."),
            embedding_service=FailingEmbeddingService(),
        )

    assert count_documents(pg_db) == 0
    assert count_chunks(pg_db) == 0


def test_chunk_persistence_failure_rolls_back_document(
    pg_db,
    monkeypatch,
):
    def fail_adding_chunks(db, chunks):
        raise RuntimeError("Simulated chunk persistence failure.")

    monkeypatch.setattr(
        ingestion_service,
        "add_document_chunks",
        fail_adding_chunks,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated chunk persistence failure",
    ):
        ingest_document(
            db=pg_db,
            filename="rollback-test.txt",
            file=BytesIO(b"Support documentation for rollback testing."),
            embedding_service=FakeEmbeddingService(),
        )

    assert count_documents(pg_db) == 0
    assert count_chunks(pg_db) == 0
