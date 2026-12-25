import pytest

from backend.app.rag.generation.prompt_builder import (
    build_answer_prompt,
)
from backend.app.rag.schemas.retrieval import RetrievedChunk


def make_chunk(
    content: str,
    filename: str = "vpn_troubleshooting.md",
) -> RetrievedChunk:
    return RetrievedChunk(
        document_id="test-document",
        chunk_id=1,
        source_filename=filename,
        chunk_index=0,
        content=content,
        cosine_distance=0.1,
        similarity_score=0.9,
        metadata={},
    )


def test_prompt_contains_user_question():
    prompt = build_answer_prompt(
        "How do I troubleshoot VPN?",
        [make_chunk("Restart the VPN client.")],
    )

    assert "How do I troubleshoot VPN?" in prompt


def test_prompt_contains_retrieved_evidence():
    prompt = build_answer_prompt(
        "How do I troubleshoot VPN?",
        [make_chunk("Restart the VPN client.")],
    )

    assert "Restart the VPN client." in prompt
    assert "vpn_troubleshooting.md" in prompt


def test_prompt_assigns_source_labels():
    chunks = [
        make_chunk("Restart the VPN client."),
        make_chunk("Check your credentials."),
    ]

    prompt = build_answer_prompt(
        "How do I troubleshoot VPN?",
        chunks,
    )

    assert "[S1]" in prompt
    assert "[S2]" in prompt


def test_prompt_instructs_model_to_use_only_evidence():
    prompt = build_answer_prompt(
        "How do I troubleshoot VPN?",
        [make_chunk("Restart the VPN client.")],
    )

    assert "ONLY the evidence" in prompt
    assert "Do not use outside knowledge" in prompt


@pytest.mark.parametrize("question", ["", "   "])
def test_prompt_rejects_empty_question(question):
    with pytest.raises(ValueError):
        build_answer_prompt(
            question,
            [make_chunk("Restart the VPN client.")],
        )


def test_prompt_rejects_empty_evidence():
    with pytest.raises(ValueError):
        build_answer_prompt(
            "How do I troubleshoot VPN?",
            [],
        )