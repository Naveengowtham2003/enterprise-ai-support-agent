from backend.app.rag.generation.evidence_validator import (
    has_retrieved_evidence,
)
from backend.app.rag.schemas.retrieval import RetrievedChunk


def make_chunk(content: str) -> RetrievedChunk:
    return RetrievedChunk(
        document_id="test-document",
        chunk_id=1,
        source_filename="vpn_troubleshooting.md",
        chunk_index=0,
        content=content,
        cosine_distance=0.1,
        similarity_score=0.9,
        metadata={},
    )


def test_returns_false_when_no_chunks_exist():
    assert has_retrieved_evidence([]) is False


def test_returns_true_when_usable_evidence_exists():
    assert has_retrieved_evidence(
        [make_chunk("Restart the VPN client.")]
    ) is True


def test_returns_false_when_all_chunks_are_empty():
    assert has_retrieved_evidence(
        [make_chunk("   ")]
    ) is False


def test_returns_true_when_at_least_one_chunk_is_usable():
    chunks = [
        make_chunk("   "),
        make_chunk("Check your VPN credentials."),
    ]

    assert has_retrieved_evidence(chunks) is True