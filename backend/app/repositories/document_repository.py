
import math
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.document import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
)


def create_document(db: Session, document: Document) -> Document:
    """Add a document to the current transaction."""
    db.add(document)
    db.flush()
    return document


def add_document_chunks(
    db: Session,
    chunks: Sequence[DocumentChunk],
) -> list[DocumentChunk]:
    """Add chunks to the current transaction."""
    if not chunks:
        return []

    db.add_all(chunks)
    db.flush()
    return list(chunks)


def get_document_by_id(
    db: Session,
    document_id: str,
) -> Document | None:
    """Retrieve a document by ID."""
    return db.get(Document, document_id)


def list_documents(
    db: Session,
    limit: int = 50,
    offset: int = 0,
) -> list[Document]:
    """List documents, newest first."""
    if limit <= 0:
        raise ValueError("limit must be greater than zero.")

    if offset < 0:
        raise ValueError("offset cannot be negative.")

    statement = (
        select(Document)
        .order_by(Document.created_at.desc(), Document.id)
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def delete_document(db: Session, document_id: str) -> bool:
    """Delete a document and its chunks."""
    document = db.get(Document, document_id)

    if document is None:
        return False

    db.delete(document)
    db.flush()
    return True


def search_similar_chunks(
    db: Session,
    query_embedding: Sequence[float],
    limit: int = 5,
    document_id: str | None = None,
    max_distance: float | None = None,
) -> list[tuple[DocumentChunk, str, float]]:
    """Search chunks by cosine distance."""

    if isinstance(query_embedding, (str, bytes)):
        raise TypeError("query_embedding must be a sequence of numbers.")

    vector = list(query_embedding)

    if len(vector) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions; "
            f"received {len(vector)}."
        )

    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in vector
    ):
        raise ValueError("Embedding values must be finite numbers.")

    if limit <= 0:
        raise ValueError("limit must be greater than zero.")

    if max_distance is not None and (
        isinstance(max_distance, bool)
        or not isinstance(max_distance, (int, float))
        or not math.isfinite(max_distance)
        or max_distance < 0
    ):
        raise ValueError(
            "max_distance must be a finite, non-negative number."
        )

    distance = DocumentChunk.embedding.cosine_distance(vector)

    statement = (
        select(
            DocumentChunk,
            Document.source_filename,
            distance.label("cosine_distance"),
        )
        .join(
            Document,
            Document.id == DocumentChunk.document_id,
        )
        .order_by(distance.asc(), DocumentChunk.id.asc())
        .limit(limit)
    )

    if document_id is not None:
        statement = statement.where(
            DocumentChunk.document_id == document_id
        )

    if max_distance is not None:
        statement = statement.where(distance <= max_distance)

    rows = db.execute(statement).all()

    return [
        (chunk, filename, float(cosine_distance))
        for chunk, filename, cosine_distance in rows
    ]
