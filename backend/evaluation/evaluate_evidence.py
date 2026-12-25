
import json
import re
from pathlib import Path
from statistics import mean

from sqlalchemy import text

from backend.app.db.database import SessionLocal
from backend.app.models.user import User  # Register users table
from backend.app.models.document import Document, DocumentChunk
from backend.app.rag.embeddings.embedding_service import EmbeddingService
from backend.app.rag.retrieval.vector_search import retrieve_similar_chunks


EVALUATION_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVALUATION_DIR / "golden_queries.json"
REPORT_PATH = EVALUATION_DIR / "evidence_evaluation_report.json"

EXPECTED_DATABASE = "enterprise_ai_support"
TOP_K = 5


def normalize_text(value: str) -> str:
    """Normalize text for case-insensitive phrase matching."""
    return re.sub(r"\s+", " ", value).strip().casefold()


def load_dataset() -> list[dict]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    if not isinstance(data, list) or not data:
        raise ValueError("Dataset must be a non-empty JSON list.")

    seen_ids = set()

    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Each dataset entry must be an object.")

        required_fields = {
            "id",
            "query",
            "expected_document",
            "required_evidence",
        }

        if not required_fields.issubset(item):
            raise ValueError(
                f"Missing required fields in entry: {item}"
            )

        if not isinstance(item["id"], str) or not item["id"].strip():
            raise ValueError("Every query must have a non-empty ID.")

        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate query ID: {item['id']}")

        seen_ids.add(item["id"])

        if not isinstance(item["query"], str) or not item["query"].strip():
            raise ValueError(f"Invalid query: {item['id']}")

        if not isinstance(item["required_evidence"], list):
            raise ValueError(
                f"required_evidence must be a list: {item['id']}"
            )

        expected = item["expected_document"]

        if expected is None:
            if item["required_evidence"]:
                raise ValueError(
                    f"Unsupported query must have empty evidence: "
                    f"{item['id']}"
                )
        else:
            if not isinstance(expected, str) or not expected.strip():
                raise ValueError(
                    f"Invalid expected document: {item['id']}"
                )

            if not item["required_evidence"]:
                raise ValueError(
                    f"Supported query requires evidence: {item['id']}"
                )

            if not all(
                isinstance(phrase, str) and phrase.strip()
                for phrase in item["required_evidence"]
            ):
                raise ValueError(
                    f"Invalid evidence phrase: {item['id']}"
                )

    return data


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
                f"connected to '{database_name}'."
            )

        embedding_service = EmbeddingService(device="cpu")

        print(f"Database: {database_name}")
        print(f"Embedding model: {embedding_service.model_name}")
        print(f"Evaluation queries: {len(dataset)}")
        print(f"Top K: {TOP_K}")
        print("=" * 75)

        results = []

        for item in dataset:
            query_id = item["id"]
            query = item["query"]
            expected_document = item["expected_document"]
            required_evidence = item["required_evidence"]

            retrieved = retrieve_similar_chunks(
                db=db,
                query=query,
                top_k=TOP_K,
                embedding_service=embedding_service,
            )

            retrieved_documents = [
                {
                    "source_filename": chunk.source_filename,
                    "chunk_id": chunk.chunk_id,
                    "rank": rank,
                    "similarity_score": round(
                        float(chunk.similarity_score), 4
                    ),
                    "content": chunk.content,
                }
                for rank, chunk in enumerate(retrieved, start=1)
            ]

            if expected_document is None:
                # Empty evidence annotations do not prove absence
                # of answer evidence. We only record retrieval candidates.
                result = {
                    "id": query_id,
                    "query": query,
                    "expected_document": None,
                    "required_evidence": [],
                    "retrieved_documents": retrieved_documents,
                    "document_hit_rank": None,
                    "matched_evidence": [],
                    "missing_evidence": [],
                    "evidence_coverage": None,
                    "evidence_complete": None,
                    "assessment": "UNSUPPORTED - evidence not assessed",
                    "top_similarity": (
                        retrieved_documents[0]["similarity_score"]
                        if retrieved_documents else None
                    ),
                }

                print(f"\n[{query_id}] {query}")
                print("Assessment: UNSUPPORTED - evidence not assessed")

                for candidate in retrieved_documents:
                    print(
                        f"  Rank {candidate['rank']}: "
                        f"{candidate['source_filename']} | "
                        f"Similarity: {candidate['similarity_score']:.4f}"
                    )

                results.append(result)
                continue

            expected_matches = [
                candidate
                for candidate in retrieved_documents
                if candidate["source_filename"] == expected_document
            ]

            document_hit_rank = (
                expected_matches[0]["rank"]
                if expected_matches else None
            )

            # Only inspect chunks from the expected document.
            expected_content = normalize_text(
                " ".join(
                    candidate["content"]
                    for candidate in expected_matches
                )
            )

            matched_evidence = [
                phrase
                for phrase in required_evidence
                if normalize_text(phrase) in expected_content
            ]

            missing_evidence = [
                phrase
                for phrase in required_evidence
                if normalize_text(phrase) not in expected_content
            ]

            evidence_coverage = (
                len(matched_evidence) / len(required_evidence)
            )

            evidence_complete = not missing_evidence

            result = {
                "id": query_id,
                "query": query,
                "expected_document": expected_document,
                "required_evidence": required_evidence,
                "retrieved_documents": retrieved_documents,
                "document_hit_rank": document_hit_rank,
                "matched_evidence": matched_evidence,
                "missing_evidence": missing_evidence,
                "evidence_coverage": round(evidence_coverage, 4),
                "evidence_complete": evidence_complete,
                "assessment": (
                    "PASS"
                    if evidence_complete
                    else "INCOMPLETE EVIDENCE"
                ),
                "top_similarity": (
                    retrieved_documents[0]["similarity_score"]
                    if retrieved_documents else None
                ),
            }

            results.append(result)

            print(f"\n[{query_id}] {query}")
            print(f"Expected document: {expected_document}")
            print(f"Document hit rank: {document_hit_rank}")
            print(
                f"Evidence coverage: "
                f"{evidence_coverage:.1%}"
            )
            print(
                f"Evidence assessment: {result['assessment']}"
            )

            for phrase in matched_evidence:
                print(f"  [FOUND] {phrase}")

            for phrase in missing_evidence:
                print(f"  [MISSING] {phrase}")

        supported_results = [
            result for result in results
            if result["expected_document"] is not None
        ]

        unsupported_results = [
            result for result in results
            if result["expected_document"] is None
        ]

        document_hit_at_1 = sum(
            result["document_hit_rank"] == 1
            for result in supported_results
        ) / len(supported_results)

        document_hit_at_3 = sum(
            result["document_hit_rank"] is not None
            and result["document_hit_rank"] <= 3
            for result in supported_results
        ) / len(supported_results)

        complete_count = sum(
            result["evidence_complete"]
            for result in supported_results
        )

        evidence_completeness_rate = (
            complete_count / len(supported_results)
        )

        all_evidence_coverage = [
            result["evidence_coverage"]
            for result in supported_results
        ]

        mean_evidence_coverage = mean(all_evidence_coverage)

        report = {
            "database": database_name,
            "embedding_model": embedding_service.model_name,
            "top_k": TOP_K,
            "total_queries": len(results),
            "supported_queries": len(supported_results),
            "unsupported_queries": len(unsupported_results),
            "metrics": {
                "document_hit_at_1": round(document_hit_at_1, 4),
                "document_hit_at_3": round(document_hit_at_3, 4),
                "evidence_completeness_rate": round(
                    evidence_completeness_rate, 4
                ),
                "mean_evidence_coverage": round(
                    mean_evidence_coverage, 4
                ),
            },
            "unsupported_query_analysis": {
                "count": len(unsupported_results),
                "nearest_candidates_recorded": True,
                "answerability_assessed": False,
                "note": (
                    "Empty required_evidence annotations do not prove "
                    "that retrieved content lacks answer evidence. "
                    "A separate answerability verifier is required."
                ),
            },
            "results": results,
        }

        REPORT_PATH.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print("\n" + "=" * 75)
        print("EVIDENCE EVALUATION SUMMARY")
        print("=" * 75)
        print(f"Supported queries: {len(supported_results)}")
        print(f"Unsupported queries: {len(unsupported_results)}")
        print(f"Document Hit@1: {document_hit_at_1:.4f}")
        print(f"Document Hit@3: {document_hit_at_3:.4f}")
        print(
            f"Evidence completeness: "
            f"{evidence_completeness_rate:.4f}"
        )
        print(
            f"Mean evidence coverage: "
            f"{mean_evidence_coverage:.4f}"
        )
        print("\nUnsupported-query answerability: NOT ASSESSED")
        print(f"\nReport saved to: {REPORT_PATH}")
        print("Evidence evaluation completed.")

    finally:
        db.close()


if __name__ == "__main__":
    main()
