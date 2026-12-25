
import json
from pathlib import Path
from statistics import mean

from sqlalchemy import func, select, text

from backend.app.db.database import SessionLocal
from backend.app.models.user import User  # Register users table
from backend.app.models.document import Document, DocumentChunk
from backend.app.rag.embeddings.embedding_service import EmbeddingService
from backend.app.rag.retrieval.vector_search import retrieve_similar_chunks


EVALUATION_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVALUATION_DIR / "golden_queries.json"
REPORT_PATH = EVALUATION_DIR / "retrieval_evaluation_report.json"

EXPECTED_DATABASE = "enterprise_ai_support"
TOP_K = 3


def load_dataset() -> list[dict]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    if not isinstance(data, list) or not data:
        raise ValueError("Golden dataset must be a non-empty JSON list.")

    required_fields = {"id", "query", "expected_document"}
    seen_ids = set()

    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Every dataset entry must be a JSON object.")

        if not required_fields.issubset(item):
            raise ValueError(
                f"Dataset entry is missing fields: {item}"
            )

        if not all(
            isinstance(item[field], str) and item[field].strip()
            for field in ("id", "query")
        ):
            raise ValueError(f"Invalid ID or query: {item}")

        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate evaluation ID: {item['id']}")

        seen_ids.add(item["id"])

        expected = item["expected_document"]
        if expected is not None and (
            not isinstance(expected, str) or not expected.strip()
        ):
            raise ValueError(
                f"Invalid expected_document for {item['id']}"
            )

    return data


def calculate_metrics(results: list[dict]) -> dict:
    supported = [
        item for item in results
        if item["expected_document"] is not None
    ]

    if not supported:
        raise ValueError("No supported queries found in the dataset.")

    recall_at_1 = sum(
        item["rank"] == 1 for item in supported
    ) / len(supported)

    recall_at_3 = sum(
        item["rank"] is not None and item["rank"] <= 3
        for item in supported
    ) / len(supported)

    reciprocal_ranks = [
        1.0 / item["rank"] if item["rank"] is not None else 0.0
        for item in supported
    ]

    return {
        "supported_query_count": len(supported),
        "recall_at_1": round(recall_at_1, 4),
        "recall_at_3": round(recall_at_3, 4),
        "mrr": round(mean(reciprocal_ranks), 4),
    }


def main() -> None:
    dataset = load_dataset()
    db = SessionLocal()

    try:
        database_name = db.execute(
            text("SELECT current_database()")
        ).scalar_one()

        if database_name != EXPECTED_DATABASE:
            raise RuntimeError(
                f"Expected database '{EXPECTED_DATABASE}', "
                f"but connected to '{database_name}'."
            )

        document_count = db.scalar(
            select(func.count(Document.id))
        )
        chunk_count = db.scalar(
            select(func.count(DocumentChunk.id))
        )

        if not document_count or not chunk_count:
            raise RuntimeError(
                "The knowledge base contains no documents or chunks."
            )

        embedding_service = EmbeddingService(device="cpu")

        print(f"Database: {database_name}")
        print(f"Documents: {document_count}")
        print(f"Chunks: {chunk_count}")
        print(f"Evaluation queries: {len(dataset)}")
        print("=" * 70)

        evaluation_results = []

        for item in dataset:
            query_id = item["id"]
            query = item["query"]
            expected = item["expected_document"]

            retrieved = retrieve_similar_chunks(
                db=db,
                query=query,
                top_k=TOP_K,
                embedding_service=embedding_service,
            )

            retrieved_documents = [
                {
                    "document": result.source_filename,
                    "chunk_id": result.chunk_id,
                    "rank": rank,
                    "similarity_score": round(
                        float(result.similarity_score), 4
                    ),
                }
                for rank, result in enumerate(retrieved, start=1)
            ]

            matching_rank = next(
                (
                    result["rank"]
                    for result in retrieved_documents
                    if result["document"] == expected
                ),
                None,
            ) if expected is not None else None

            evaluation_results.append(
                {
                    "id": query_id,
                    "query": query,
                    "expected_document": expected,
                    "retrieved_documents": retrieved_documents,
                    "rank": matching_rank,
                    "is_correct_at_1": matching_rank == 1,
                    "is_correct_at_3": (
                        matching_rank is not None
                        and matching_rank <= 3
                    ) if expected is not None else None,
                    "is_out_of_scope": expected is None,
                    "top_similarity": (
                        retrieved_documents[0]["similarity_score"]
                        if retrieved_documents else None
                    ),
                }
            )

            if expected is None:
                status = "OUT OF SCOPE"
            elif matching_rank == 1:
                status = "PASS - Rank 1"
            elif matching_rank is not None:
                status = f"PASS - Rank {matching_rank}"
            else:
                status = "MISS - Not in top 3"

            print(f"\n[{query_id}] {query}")
            print(f"Expected: {expected or 'No relevant document'}")
            print(f"Result: {status}")

            for result in retrieved_documents:
                print(
                    f"  Rank {result['rank']}: "
                    f"{result['document']} | "
                    f"Similarity: {result['similarity_score']:.4f}"
                )

        metrics = calculate_metrics(evaluation_results)

        out_of_scope_results = [
            item for item in evaluation_results
            if item["is_out_of_scope"]
        ]

        out_of_scope_scores = [
            item["top_similarity"]
            for item in out_of_scope_results
            if item["top_similarity"] is not None
        ]

        report = {
            "database": database_name,
            "embedding_model": embedding_service.model_name,
            "top_k": TOP_K,
            "total_queries": len(dataset),
            "metrics": metrics,
            "out_of_scope_analysis": {
                "query_count": len(out_of_scope_results),
                "top_similarity_scores": [
                    {
                        "id": item["id"],
                        "query": item["query"],
                        "top_similarity": item["top_similarity"],
                        "top_document": (
                            item["retrieved_documents"][0]["document"]
                            if item["retrieved_documents"] else None
                        ),
                    }
                    for item in out_of_scope_results
                ],
                "minimum_top_similarity": (
                    round(min(out_of_scope_scores), 4)
                    if out_of_scope_scores else None
                ),
                "maximum_top_similarity": (
                    round(max(out_of_scope_scores), 4)
                    if out_of_scope_scores else None
                ),
                "mean_top_similarity": (
                    round(mean(out_of_scope_scores), 4)
                    if out_of_scope_scores else None
                ),
            },
            "results": evaluation_results,
        }

        REPORT_PATH.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print("\n" + "=" * 70)
        print("EVALUATION SUMMARY")
        print("=" * 70)
        print(f"Recall@1: {metrics['recall_at_1']:.4f}")
        print(f"Recall@3: {metrics['recall_at_3']:.4f}")
        print(f"MRR:      {metrics['mrr']:.4f}")

        print("\nOut-of-scope similarity analysis")
        print(f"Queries: {len(out_of_scope_results)}")

        if out_of_scope_scores:
            print(f"Minimum: {min(out_of_scope_scores):.4f}")
            print(f"Maximum: {max(out_of_scope_scores):.4f}")
            print(f"Mean:    {mean(out_of_scope_scores):.4f}")

        print(f"\nReport saved to: {REPORT_PATH}")
        print("Evaluation completed successfully.")

    finally:
        db.close()


if __name__ == "__main__":
    main()
