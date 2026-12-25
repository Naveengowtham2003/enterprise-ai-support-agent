
import json
from pathlib import Path

from backend.app.db.database import SessionLocal
from backend.app.rag.embeddings.embedding_service import EmbeddingService
from backend.app.rag.retrieval.vector_search import retrieve_similar_chunks


EVALUATION_DIR = Path(__file__).resolve().parent
REPORT_PATH = EVALUATION_DIR / "answerability_evaluation_report.json"

THRESHOLD = 0.55


def main():
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    false_acceptances = [
        item for item in report["results"]
        if item["answerability"] != "answerable"
        and item["top_similarity"] is not None
        and item["top_similarity"] >= THRESHOLD
    ]

    false_rejections = [
        item for item in report["results"]
        if item["answerability"] == "answerable"
        and (
            item["top_similarity"] is None
            or item["top_similarity"] < THRESHOLD
        )
    ]

    error_cases = [
        ("FALSE ACCEPTANCE", item)
        for item in false_acceptances
    ] + [
        ("FALSE REJECTION", item)
        for item in false_rejections
    ]

    db = SessionLocal()

    try:
        embedding_service = EmbeddingService(device="cpu")

        print("RETRIEVED EVIDENCE INSPECTION")
        print("=" * 90)

        for error_type, item in error_cases:
            print(f"\n[{error_type}] {item['id']}")
            print(f"Question: {item['query']}")
            print(f"Actual label: {item['answerability']}")
            print(f"Top similarity: {item['top_similarity']}")

            retrieved = retrieve_similar_chunks(
                db=db,
                query=item["query"],
                top_k=5,
                embedding_service=embedding_service,
            )

            for rank, chunk in enumerate(retrieved, start=1):
                print("\n" + "-" * 80)
                print(
                    f"Rank: {rank} | "
                    f"Document: {chunk.source_filename} | "
                    f"Chunk ID: {chunk.chunk_id}"
                )
                print(
                    f"Similarity: {chunk.similarity_score:.4f}"
                )
                print("Chunk content:")
                print(chunk.content)

            print("\n" + "=" * 90)

    finally:
        db.close()


if __name__ == "__main__":
    main()
