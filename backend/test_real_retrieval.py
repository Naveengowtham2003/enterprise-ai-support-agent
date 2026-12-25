
from backend.app.db.database import SessionLocal
from backend.app.models.user import User  # Register users table
from backend.app.models.document import Document, DocumentChunk
from backend.app.rag.embeddings.embedding_service import EmbeddingService
from backend.app.rag.retrieval.vector_search import retrieve_similar_chunks


TEST_QUERIES = [
    {
        "question": "I forgot my company login password. How can I recover it?",
        "expected_document": "password_reset.md",
    },
    {
        "question": "My corporate VPN keeps disconnecting. How can I fix it?",
        "expected_document": "vpn_troubleshooting.md",
    },
    {
        "question": "Where can I download my monthly salary slip?",
        "expected_document": "payroll_access.md",
    },
    {
        "question": "How do I change my cafeteria meal preference?",
        "expected_document": None,
    },
]


def main() -> None:
    db = SessionLocal()

    try:
        database_name = db.execute(
            __import__("sqlalchemy").text("SELECT current_database()")
        ).scalar_one()

        if database_name != "enterprise_ai_support":
            raise RuntimeError(
                f"Unexpected database: {database_name}"
            )

        embedding_service = EmbeddingService(device="cpu")

        print(f"Connected database: {database_name}")
        print("Real semantic retrieval test")
        print("=" * 65)

        for index, test_case in enumerate(TEST_QUERIES, start=1):
            question = test_case["question"]
            expected = test_case["expected_document"]

            print(f"\nTest {index}: {question}")
            print(f"Expected document: {expected or 'No relevant document'}")

            results = retrieve_similar_chunks(
                db=db,
                query=question,
                top_k=3,
                embedding_service=embedding_service,
            )

            if not results:
                print("No chunks retrieved.")
                continue

            for rank, result in enumerate(results, start=1):
                print(f"\n  Rank: {rank}")
                print(f"  Source: {result.source_filename}")
                print(f"  Chunk index: {result.chunk_index}")
                print(
                    f"  Similarity: {result.similarity_score:.4f}"
                )
                print(f"  Content: {result.content[:250]}")

            if expected:
                top_match = results[0].source_filename
                print(
                    "\n  Top-1 result: "
                    + ("PASS" if top_match == expected else "REVIEW")
                )
            else:
                print(
                    "\n  Out-of-scope query: "
                    "Review retrieved results for relevance."
                )

        print("\n" + "=" * 65)
        print("Semantic retrieval test completed.")

    finally:
        db.close()


if __name__ == "__main__":
    main()
