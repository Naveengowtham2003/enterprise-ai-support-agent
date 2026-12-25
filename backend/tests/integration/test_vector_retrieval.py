
from uuid import uuid4

import pytest

from backend.app.models.document import Document, DocumentChunk
from backend.app.rag.retrieval.vector_search import retrieve_similar_chunks
from backend.app.repositories.document_repository import (
    add_document_chunks,
    create_document,
)


def make_embedding(position: int) -> list[float]:
    vector = [0.0] * 384
    vector[position] = 1.0
    return vector


class FakeEmbeddingService:
    def embed_text(self, text: str) -> list[float]:
        return make_embedding(0)


class FailingEmbeddingService:
    def embed_text(self, text: str) -> list[float]:
        raise RuntimeError("Embedding generation failed.")


def seed_documents(db):
    document = Document(
        id=str(uuid4()),
        source_filename="employee-support-guide.pdf",
        file_type="pdf",
    )

    create_document(db, document)

    chunks = [
        DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            content="Instructions for resetting an employee password.",
            page_number=1,
            embedding=make_embedding(0),
            chunk_metadata={"category": "account"},
        ),
        DocumentChunk(
            document_id=document.id,
            chunk_index=1,
            content="Instructions for troubleshooting network connectivity.",
            page_number=2,
            embedding=make_embedding(1),
            chunk_metadata={"category": "network"},
        ),
    ]

    add_document_chunks(db, chunks)

    return document


def test_retrieval_returns_most_similar_chunk_first(pg_db):
    seed_documents(pg_db)

    results = retrieve_similar_chunks(
        db=pg_db,
        query="How can I reset my password?",
        top_k=2,
        embedding_service=FakeEmbeddingService(),
    )

    assert len(results) == 2
    assert "password" in results[0].content.lower()
    assert results[0].cosine_distance == pytest.approx(0.0)
    assert results[0].similarity_score == pytest.approx(1.0)


def test_retrieval_returns_source_metadata(pg_db):
    seed_documents(pg_db)

    results = retrieve_similar_chunks(
        db=pg_db,
        query="Password help",
        embedding_service=FakeEmbeddingService(),
    )

    result = results[0]

    assert result.source_filename == "employee-support-guide.pdf"
    assert result.page_number == 1
    assert result.chunk_index == 0
    assert result.metadata == {"category": "account"}
    assert result.document_id
    assert result.chunk_id > 0


def test_retrieval_respects_top_k(pg_db):
    seed_documents(pg_db)

    results = retrieve_similar_chunks(
        db=pg_db,
        query="Password help",
        top_k=1,
        embedding_service=FakeEmbeddingService(),
    )

    assert len(results) == 1


def test_retrieval_returns_empty_list_when_no_matches(pg_db):
    results = retrieve_similar_chunks(
        db=pg_db,
        query="Password help",
        embedding_service=FakeEmbeddingService(),
    )

    assert results == []


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
    ],
)
def test_retrieval_rejects_empty_query(pg_db, query):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        retrieve_similar_chunks(
            db=pg_db,
            query=query,
            embedding_service=FakeEmbeddingService(),
        )


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_retrieval_rejects_invalid_top_k(pg_db, top_k):
    with pytest.raises(ValueError, match="top_k"):
        retrieve_similar_chunks(
            db=pg_db,
            query="Password help",
            top_k=top_k,
            embedding_service=FakeEmbeddingService(),
        )


def test_retrieval_propagates_embedding_failure(pg_db):
    with pytest.raises(
        RuntimeError,
        match="Embedding generation failed",
    ):
        retrieve_similar_chunks(
            db=pg_db,
            query="Password help",
            embedding_service=FailingEmbeddingService(),
        )
