
import hashlib
from typing import BinaryIO
from uuid import uuid4

from sqlalchemy.orm import Session

from backend.app.db.transactions import commit_or_rollback
from backend.app.models.document import (
    Document,
    DocumentChunk as DocumentChunkModel,
)
from backend.app.rag.chunking.text_chunker import chunk_document
from backend.app.rag.embeddings.embedding_service import EmbeddingService
from backend.app.rag.ingestion.document_loader import load_document
from backend.app.rag.ingestion.text_cleaner import clean_text
from backend.app.repositories.document_repository import (
    add_document_chunks,
    create_document,
)


def ingest_document(
    db: Session,
    filename: str,
    file: BinaryIO,
    uploaded_by_user_id: int | None = None,
    embedding_service: EmbeddingService | None = None,
    chunk_size: int = 1000,
    overlap: int | None = None,
    commit_transaction: bool = True,
) -> Document:
    """
    Load, clean, chunk, embed, and persist a document.

    By default, all database writes are committed in one transaction.
    Set commit_transaction=False to let the caller manage the
    transaction, which is useful for atomic bulk ingestion.
    """

    # 1. Load the uploaded document.
    loaded_document = load_document(filename, file)

    # 2. Normalize extracted text.
    cleaned_content = clean_text(loaded_document["content"])

    if not cleaned_content:
        raise ValueError("Document contains no usable text after cleaning.")

    # 3. Generate a stable hash of the cleaned content.
    content_hash = hashlib.sha256(
        cleaned_content.encode("utf-8")
    ).hexdigest()

    # 4. Generate a document ID.
    document_id = str(uuid4())

    # 5. Prepare document metadata.
    document_data = {
        **loaded_document,
        "content": cleaned_content,
    }

    # 6. Split the document into chunks.
    chunks = chunk_document(
        document=document_data,
        document_id=document_id,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    if not chunks:
        raise ValueError("Document did not produce any text chunks.")

    # 7. Generate embeddings.
    embedder = embedding_service or EmbeddingService()

    embeddings = embedder.embed_texts(
        [chunk.content for chunk in chunks]
    )

    if len(embeddings) != len(chunks):
        raise ValueError(
            "Embedding count does not match the number of chunks."
        )

    # 8. Create the database document model.
    db_document = Document(
        id=document_id,
        source_filename=loaded_document["filename"],
        file_type=loaded_document["file_type"],
        content_hash=content_hash,
        uploaded_by_user_id=uploaded_by_user_id,
    )

    try:
        # 9. Insert the document first.
        create_document(db, db_document)

        # 10. Convert chunk schemas into SQLAlchemy models.
        db_chunks = [
            DocumentChunkModel(
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_number=chunk.page_number,
                embedding=embedding,
                chunk_metadata=chunk.metadata,
            )
            for chunk, embedding in zip(
                chunks,
                embeddings,
                strict=True,
            )
        ]

        # 11. Insert all chunks.
        add_document_chunks(db, db_chunks)
        # 12. Commit the complete transaction.
        # 12. Commit or leave transaction management to the caller.
        if commit_transaction:
            commit_or_rollback(db)
        else:
            db.flush()

    except Exception as original_error:
        if commit_transaction:
            try:
                db.rollback()
            except Exception as rollback_error:original_error.add_note(
                    f"Database rollback also failed: {rollback_error!r}"
                )

        # When commit_transaction=False, the caller owns rollback.
        raise

    return db_document
