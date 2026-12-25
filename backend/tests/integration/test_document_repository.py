
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from backend.app.models.document import Document, DocumentChunk
from backend.app.repositories.document_repository import (
    add_document_chunks,
    create_document,
    delete_document,
    get_document_by_id,
    list_documents,
    search_similar_chunks,
)


def make_embedding(position: int) -> list[float]:
    """Create a deterministic unit vector with 384 dimensions."""

    vector = [0.0] * 384
    vector[position] = 1.0
    return vector


def make_document(filename: str = "support-guide.pdf") -> Document:
    return Document(
        id=str(uuid4()),
        source_filename=filename,
        file_type="pdf",
        content_hash=None,
    )


def test_create_and_get_document(pg_db):
    document = make_document()

    create_document(pg_db, document)

    result = get_document_by_id(pg_db, document.id)

    assert result is not None
    assert result.id == document.id
    assert result.source_filename == "support-guide.pdf"


def test_add_document_chunks(pg_db):
    document = make_document()
    create_document(pg_db, document)

    chunks = [
        DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            content="How to reset a password.",
            page_number=1,
            embedding=make_embedding(0),
            chunk_metadata={"category": "account"},
        ),
        DocumentChunk(
            document_id=document.id,
            chunk_index=1,
            content="How to unlock an account.",
            page_number=2,
            embedding=make_embedding(1),
            chunk_metadata={"category": "account"},
        ),
    ]

    result = add_document_chunks(pg_db, chunks)

    assert len(result) == 2

    count = pg_db.scalar(
        select(func.count())
        .select_from(DocumentChunk)
        .where(DocumentChunk.document_id == document.id)
    )

    assert count == 2


def test_add_empty_chunks_returns_empty_list(pg_db):
    assert add_document_chunks(pg_db, []) == []


def test_duplicate_chunk_index_is_rejected(pg_db):
    document = make_document()
    create_document(pg_db, document)

    first = DocumentChunk(
        document_id=document.id,
        chunk_index=0,
        content="First chunk.",
        embedding=make_embedding(0),
    )

    second = DocumentChunk(
        document_id=document.id,
        chunk_index=0,
        content="Duplicate chunk.",
        embedding=make_embedding(1),
    )

    add_document_chunks(pg_db, [first])

    with pytest.raises(IntegrityError):
        add_document_chunks(pg_db, [second])

    pg_db.rollback()


def test_list_documents(pg_db):
    first = make_document("first.pdf")
    second = make_document("second.pdf")

    create_document(pg_db, first)
    create_document(pg_db, second)

    results = list_documents(pg_db, limit=10)

    filenames = {document.source_filename for document in results}

    assert "first.pdf" in filenames
    assert "second.pdf" in filenames


def test_list_documents_rejects_invalid_pagination(pg_db):
    with pytest.raises(ValueError):
        list_documents(pg_db, limit=0)

    with pytest.raises(ValueError):
        list_documents(pg_db, offset=-1)


def test_delete_document_cascades_to_chunks(pg_db):
    document = make_document()
    create_document(pg_db, document)

    chunk = DocumentChunk(
        document_id=document.id,
        chunk_index=0,
        content="Password reset instructions.",
        embedding=make_embedding(0),
    )

    add_document_chunks(pg_db, [chunk])

    assert delete_document(pg_db, document.id) is True

    assert get_document_by_id(pg_db, document.id) is None

    remaining_chunks = pg_db.scalar(
        select(func.count())
        .select_from(DocumentChunk)
        .where(DocumentChunk.document_id == document.id)
    )

    assert remaining_chunks == 0


def test_delete_nonexistent_document_returns_false(pg_db):
    assert delete_document(pg_db, str(uuid4())) is False


def test_vector_search_ranks_closest_chunk_first(pg_db):
    document = make_document()
    create_document(pg_db, document)

    chunks = [
        DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            content="Unrelated network troubleshooting.",
            embedding=make_embedding(1),
        ),
        DocumentChunk(
            document_id=document.id,
            chunk_index=1,
            content="Password reset instructions.",
            embedding=make_embedding(0),
        ),
    ]

    add_document_chunks(pg_db, chunks)

    results = search_similar_chunks(
        pg_db,
        query_embedding=make_embedding(0),
        limit=2,
    )

    assert len(results) == 2

    best_chunk, filename, distance = results[0]

    assert best_chunk.content == "Password reset instructions."
    assert filename == document.source_filename
    assert distance == pytest.approx(0.0, abs=1e-6)


def test_vector_search_filters_by_document_id(pg_db):
    first_document = make_document("first.pdf")
    second_document = make_document("second.pdf")

    create_document(pg_db, first_document)
    create_document(pg_db, second_document)

    add_document_chunks(
        pg_db,
        [
            DocumentChunk(
                document_id=first_document.id,
                chunk_index=0,
                content="First document content.",
                embedding=make_embedding(0),
            ),
            DocumentChunk(
                document_id=second_document.id,
                chunk_index=0,
                content="Second document content.",
                embedding=make_embedding(1),
            ),
        ],
    )

    results = search_similar_chunks(
        pg_db,
        query_embedding=make_embedding(0),
        document_id=second_document.id,
    )

    assert len(results) == 1
    assert results[0][0].document_id == second_document.id


def test_vector_search_filters_by_max_distance(pg_db):
    document = make_document()
    create_document(pg_db, document)

    add_document_chunks(
        pg_db,
        [
            DocumentChunk(
                document_id=document.id,
                chunk_index=0,
                content="Exact match.",
                embedding=make_embedding(0),
            ),
            DocumentChunk(
                document_id=document.id,
                chunk_index=1,
                content="Orthogonal vector.",
                embedding=make_embedding(1),
            ),
        ],
    )

    results = search_similar_chunks(
        pg_db,
        query_embedding=make_embedding(0),
        max_distance=0.1,
    )

    assert len(results) == 1
    assert results[0][0].content == "Exact match."


@pytest.mark.parametrize(
    "embedding",
    [
        [0.1, 0.2],
        [float("nan")] + [0.0] * 383,
        [float("inf")] + [0.0] * 383,
        [True] + [0.0] * 383,
    ],
)
def test_vector_search_rejects_invalid_embeddings(pg_db, embedding):
    with pytest.raises(ValueError):
        search_similar_chunks(pg_db, embedding)


def test_vector_search_rejects_invalid_limit(pg_db):
    with pytest.raises(ValueError):
        search_similar_chunks(
            pg_db,
            query_embedding=make_embedding(0),
            limit=0,
        )


def test_vector_search_rejects_invalid_max_distance(pg_db):
    with pytest.raises(ValueError):
        search_similar_chunks(
            pg_db,
            query_embedding=make_embedding(0),
            max_distance=-0.1,
        )
