
from backend.app.rag.embeddings.embedding_service import EmbeddingService
from backend.app.rag.schemas.retrieval import RetrievedChunk
from backend.app.repositories.document_repository import (
    search_similar_chunks,
)


def retrieve_similar_chunks(
    db,
    query: str,
    top_k: int = 5,
    document_id: str | None = None,
    max_distance: float | None = None,
    embedding_service: EmbeddingService | None = None,
) -> list[RetrievedChunk]:
    """
    Retrieve the most relevant document chunks for a query.

    The query is embedded using the configured embedding service.
    PostgreSQL/pgvector ranks stored chunks by cosine distance.

    Lower cosine distance means greater similarity.
    similarity_score = 1 - cosine_distance.
    """

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    # Generate the query embedding.
    embedder = embedding_service or EmbeddingService()
    query_embedding = embedder.embed_text(query.strip())

    # Search the vector database.
    matches = search_similar_chunks(
        db=db,
        query_embedding=query_embedding,
        limit=top_k,
        document_id=document_id,
        max_distance=max_distance,
    )

    # Convert repository results into retrieval schemas.
    results = []

    for chunk, filename, distance in matches:
        results.append(
            RetrievedChunk(
                document_id=chunk.document_id,
                chunk_id=chunk.id,
                source_filename=filename,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_number=chunk.page_number,
                cosine_distance=distance,
                similarity_score=1.0 - distance,
                metadata=chunk.chunk_metadata,
            )
        )

    return results
