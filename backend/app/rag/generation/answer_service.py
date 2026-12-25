from functools import partial

import anyio

from backend.app.llm import LLMProvider
from backend.app.rag.generation.evidence_validator import (
    has_retrieved_evidence,
)
from backend.app.rag.generation.prompt_builder import (
    build_answer_prompt,
)
from backend.app.rag.retrieval.vector_search import (
    retrieve_similar_chunks,
)


ABSTENTION_MESSAGE = (
    "I could not find relevant information in the available "
    "knowledge base to answer this question. "
    "Please contact your support team for assistance."
)


async def generate_grounded_answer(
    db,
    question: str,
    llm: LLMProvider,
    top_k: int = 5,
    document_id: str | None = None,
    max_distance: float | None = None,
) -> dict:
    """
    Retrieve enterprise knowledge and generate an evidence-constrained answer.

    Synchronous embedding and database retrieval run in a worker thread.
    LLM generation remains asynchronous.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    retrieval = partial(
        retrieve_similar_chunks,
        db=db,
        query=question.strip(),
        top_k=top_k,
        document_id=document_id,
        max_distance=max_distance,
    )

    chunks = await anyio.to_thread.run_sync(retrieval)

    sources = [
        {
            "source_id": f"S{index}",
            "document_id": chunk.document_id,
            "chunk_id": chunk.chunk_id,
            "filename": chunk.source_filename,
            "chunk_index": chunk.chunk_index,
            "page_number": chunk.page_number,
            "similarity_score": chunk.similarity_score,
        }
        for index, chunk in enumerate(chunks, start=1)
    ]

    if not has_retrieved_evidence(chunks):
        return {
            "answer": ABSTENTION_MESSAGE,
            "sources": [],
            "evidence_found": False,
            "provider": None,
            "model": None,
        }

    prompt = build_answer_prompt(
        question=question.strip(),
        chunks=chunks,
    )

    answer = await llm.generate(
        prompt=prompt,
        system_instruction=(
            "You are a careful enterprise support assistant. "
            "Use only the supplied evidence. Never invent "
            "company-specific information."
        ),
        temperature=0.1,
        max_output_tokens=1024,
    )

    provider_name = getattr(
        llm,
        "last_provider",
        llm.__class__.__name__,
    )

    return {
        "answer": answer,
        "sources": sources,
        "evidence_found": True,
        "provider": provider_name,
        "model": llm.model,
    }