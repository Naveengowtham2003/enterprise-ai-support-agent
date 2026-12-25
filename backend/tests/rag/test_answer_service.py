from unittest.mock import AsyncMock

import pytest

from backend.app.rag.generation import answer_service
from backend.app.rag.generation.answer_service import (
    ABSTENTION_MESSAGE,
    generate_grounded_answer,
)
from backend.app.rag.schemas.retrieval import RetrievedChunk


def make_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        document_id="test-document",
        chunk_id=1,
        source_filename="vpn_troubleshooting.md",
        chunk_index=0,
        content="Restart the VPN client and check your connection.",
        cosine_distance=0.1,
        similarity_score=0.9,
        metadata={},
    )


class FakeLLM:
    def __init__(self):
        self.generate = AsyncMock(
            return_value="Restart your VPN client. [S1]"
        )
        self.last_provider = "GeminiFakeProvider"
        self.model = "gemini-test"


@pytest.mark.anyio
async def test_generates_answer_from_retrieved_evidence(monkeypatch):
    chunk = make_chunk()
    llm = FakeLLM()

    def fake_retrieval(**kwargs):
        return [chunk]

    monkeypatch.setattr(
        answer_service,
        "retrieve_similar_chunks",
        fake_retrieval,
    )

    result = await generate_grounded_answer(
        db=object(),
        question="How do I fix my VPN?",
        llm=llm,
    )

    assert result["answer"] == "Restart your VPN client. [S1]"
    assert result["evidence_found"] is True
    assert result["provider"] == "GeminiFakeProvider"
    assert result["model"] == "gemini-test"

    assert len(result["sources"]) == 1
    assert result["sources"][0]["source_id"] == "S1"
    assert result["sources"][0]["filename"] == (
        "vpn_troubleshooting.md"
    )

    llm.generate.assert_awaited_once()


@pytest.mark.anyio
async def test_abstains_when_retrieval_returns_no_chunks(monkeypatch):
    llm = FakeLLM()

    monkeypatch.setattr(
        answer_service,
        "retrieve_similar_chunks",
        lambda **kwargs: [],
    )

    result = await generate_grounded_answer(
        db=object(),
        question="What is our company travel policy?",
        llm=llm,
    )

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["evidence_found"] is False
    assert result["sources"] == []
    assert result["provider"] is None
    assert result["model"] is None

    llm.generate.assert_not_awaited()


@pytest.mark.anyio
async def test_rejects_empty_question():
    llm = FakeLLM()

    with pytest.raises(ValueError):
        await generate_grounded_answer(
            db=object(),
            question="   ",
            llm=llm,
        )

    llm.generate.assert_not_awaited()


@pytest.mark.anyio
async def test_rejects_invalid_top_k():
    llm = FakeLLM()

    with pytest.raises(ValueError):
        await generate_grounded_answer(
            db=object(),
            question="How do I fix my VPN?",
            llm=llm,
            top_k=0,
        )

    llm.generate.assert_not_awaited()