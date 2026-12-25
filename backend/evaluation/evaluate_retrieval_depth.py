
import json
from pathlib import Path
from statistics import mean

from sqlalchemy import text

from backend.app.db.database import SessionLocal
from backend.app.rag.embeddings.embedding_service import EmbeddingService
from backend.app.rag.retrieval.vector_search import retrieve_similar_chunks


EVALUATION_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVALUATION_DIR / "golden_queries.json"
REPORT_PATH = EVALUATION_DIR / "retrieval_depth_report.json"

EXPECTED_DATABASE = "enterprise_ai_support"
RETRIEVAL_DEPTHS = [3, 5, 8, 10]


def normalize_text(value: str) -> str:
    return " ".join(value.casefold().split())


def main() -> None:
    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    supported = [
        item for item in dataset
        if item["expected_document"] is not None
    ]

    db = SessionLocal()

    try:
        database_name = db.execute(
            text("SELECT current_database()")
        ).scalar_one()

        if database_name != EXPECTED_DATABASE:
            raise RuntimeError(
                f"Expected {EXPECTED_DATABASE}, got {database_name}"
            )

        embedding_service = EmbeddingService(device="cpu")

        print(f"Database: {database_name}")
        print(f"Supported queries: {len(supported)}")
        print(f"Retrieval depths: {RETRIEVAL_DEPTHS}")
        print("=" * 75)

        # Embed and retrieve once per query at maximum depth.
        # Smaller depths are evaluated using prefixes of the same ranking.
        query_results = {}

        for item in supported:
            query_results[item["id"]] = retrieve_similar_chunks(
                db=db,
                query=item["query"],
                top_k=max(RETRIEVAL_DEPTHS),
                embedding_service=embedding_service,
            )

        report = {
            "database": database_name,
            "embedding_model": embedding_service.model_name,
            "retrieval_depths": {},
        }

        for depth in RETRIEVAL_DEPTHS:
            document_hits = 0
            complete_evidence = 0
            evidence_coverages = []
            context_characters = []

            query_details = []

            for item in supported:
                retrieved = query_results[item["id"]][:depth]

                expected_document = item["expected_document"]

                expected_chunks = [
                    chunk for chunk in retrieved
                    if chunk.source_filename == expected_document
                ]

                document_hit = bool(expected_chunks)

                if document_hit:
                    document_hits += 1

                expected_content = normalize_text(
                    " ".join(chunk.content for chunk in expected_chunks)
                )

                required = item["required_evidence"]

                matched = [
                    phrase for phrase in required
                    if normalize_text(phrase) in expected_content
                ]

                missing = [
                    phrase for phrase in required
                    if normalize_text(phrase) not in expected_content
                ]

                coverage = len(matched) / len(required)

                if not missing:
                    complete_evidence += 1

                evidence_coverages.append(coverage)

                context_size = sum(
                    len(chunk.content) for chunk in retrieved
                )
                context_characters.append(context_size)

                query_details.append({
                    "id": item["id"],
                    "document_hit": document_hit,
                    "document_hit_rank": (
                        next(
                            rank
                            for rank, chunk in enumerate(
                                retrieved, start=1
                            )
                            if chunk.source_filename == expected_document
                        )
                        if document_hit else None
                    ),
                    "matched_evidence": matched,
                    "missing_evidence": missing,
                    "evidence_coverage": round(coverage, 4),
                    "context_characters": context_size,
                })

            total = len(supported)

            metrics = {
                "document_hit_rate": round(document_hits / total, 4),
                "evidence_completeness_rate": round(
                    complete_evidence / total, 4
                ),
                "mean_evidence_coverage": round(
                    mean(evidence_coverages), 4
                ),
                "average_context_characters": round(
                    mean(context_characters), 2
                ),
            }

            report["retrieval_depths"][str(depth)] = {
                "metrics": metrics,
                "queries": query_details,
            }

            print(f"\nTOP_K = {depth}")
            print("-" * 75)
            print(f"Document hit rate: {metrics['document_hit_rate']:.4f}")
            print(
                "Evidence completeness: "
                f"{metrics['evidence_completeness_rate']:.4f}"
            )
            print(
                "Mean evidence coverage: "
                f"{metrics['mean_evidence_coverage']:.4f}"
            )
            print(
                "Average context characters: "
                f"{metrics['average_context_characters']:.2f}"
            )

            failures = [
                query for query in query_details
                if query["missing_evidence"]
            ]

            print(f"Queries with missing evidence: {len(failures)}")

            for failure in failures:
                print(
                    f"  {failure['id']}: "
                    f"{failure['missing_evidence']}"
                )

        REPORT_PATH.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print("\n" + "=" * 75)
        print(f"Report saved to: {REPORT_PATH}")
        print("Retrieval-depth evaluation completed.")

    finally:
        db.close()


if __name__ == "__main__":
    main()
