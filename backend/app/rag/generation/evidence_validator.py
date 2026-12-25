from collections.abc import Sequence

from backend.app.rag.schemas.retrieval import RetrievedChunk


def has_retrieved_evidence(
    chunks: Sequence[RetrievedChunk],
) -> bool:
    """
    Check whether retrieval returned at least one usable text chunk.

    This is an evidence-presence check, not a semantic entailment check.
    It does not guarantee that the retrieved material answers the question.
    """

    if not chunks:
        return False

    return any(
        isinstance(chunk.content, str) and bool(chunk.content.strip())
        for chunk in chunks
    )