import json
import re
from collections import Counter
from pathlib import Path

from sqlalchemy import text
from backend.app.db.database import SessionLocal
from backend.app.rag.embeddings.embedding_service import EmbeddingService
from backend.app.rag.retrieval.vector_search import retrieve_similar_chunks


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "golden_queries.json"
REPORT_PATH = BASE_DIR / "evidence_sufficiency_report.json"

EXPECTED_DATABASE = "enterprise_ai_support"
TOP_K = 5

VALID_BEHAVIORS = {
    "answer",
    "answer_with_limitation",
    "abstain",
    "out_of_scope",
}


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def load_dataset():
    records = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    if not isinstance(records, list) or not records:
        raise ValueError("Golden dataset must be a non-empty list.")

    seen = set()

    for item in records:
        query_id = item.get("id")

        if not query_id or query_id in seen:
            raise ValueError(f"Missing or duplicate query ID: {query_id}")

        seen.add(query_id)

        if not isinstance(item.get("query"), str):
            raise ValueError(f"Invalid query: {query_id}")

        if "evidence_checks" not in item:
            continue

        behavior = item.get("expected_response_behavior")

        if behavior not in VALID_BEHAVIORS:
            raise ValueError(f"Invalid response behavior: {query_id}")

        if not isinstance(item["evidence_checks"], list):
            raise ValueError(f"Invalid evidence_checks: {query_id}")

        point_count = len(item.get("expected_answer_points", []))

        for check in item["evidence_checks"]:
            if not isinstance(check.get("point_index"), int):
                raise ValueError(f"Invalid point index: {query_id}")

            if not 0 <= check["point_index"] < point_count:
                raise ValueError(f"Point index out of range: {query_id}")

            if not check.get("source_filename"):
                raise ValueError(f"Missing source filename: {query_id}")

            phrases = check.get("required_phrases")

            if not isinstance(phrases, list) or not phrases:
                raise ValueError(f"Missing evidence phrases: {query_id}")

            if not all(
                isinstance(p, str) and p.strip() for p in phrases
            ):
                raise ValueError(f"Invalid evidence phrase: {query_id}")

    return records


def evaluate_record(item, retrieved):
    checks = item.get("evidence_checks")

    if checks is None:
        return {
            "id": item["id"],
            "query": item["query"],
            "answerability": item.get("answerability"),
            "expected_response_behavior": item.get(
                "expected_response_behavior"
            ),
            "assessment": "NOT_ASSESSED",
            "reason": "Evidence checks have not been annotated.",
            "evidence_points": [],
        }

    chunk_content = {}

    for chunk in retrieved:
        filename = chunk.source_filename
        chunk_content.setdefault(filename, []).append(chunk.content)

    normalized_content = {
        filename: normalize(" ".join(contents))
        for filename, contents in chunk_content.items()
    }

    point_results = []

    for check in checks:
        filename = check["source_filename"]
        source_text = normalized_content.get(filename, "")

        matched = [
            phrase
            for phrase in check["required_phrases"]
            if normalize(phrase) in source_text
        ]

        missing = [
            phrase
            for phrase in check["required_phrases"]
            if normalize(phrase) not in source_text
        ]

        point_results.append({
            "point_index": check["point_index"],
            "expected_answer_point": item["expected_answer_points"][
                check["point_index"]
            ],
            "source_filename": filename,
            "matched_phrases": matched,
            "missing_phrases": missing,
            "status": (
                "SUPPORTED"
                if not missing
                else "PARTIALLY_SUPPORTED"
                if matched
                else "NOT_SUPPORTED"
            ),
        })

    # Unannotated answer points are not assumed to be supported.
    checked_indexes = {check["point_index"] for check in checks}

    unchecked_indexes = [
        index
        for index in range(len(item.get("expected_answer_points", [])))
        if index not in checked_indexes
    ]

    statuses = [point["status"] for point in point_results]

    if not checks:
        assessment = "NO_EVIDENCE_CHECKS"
    elif statuses and all(s == "SUPPORTED" for s in statuses):
        if unchecked_indexes:
            assessment = "PARTIALLY_ANNOTATED"
        else:
            assessment = "ALL_CHECKED_POINTS_SUPPORTED"
    elif any(s in {"SUPPORTED", "PARTIALLY_SUPPORTED"} for s in statuses):
        assessment = "PARTIALLY_SUPPORTED"
    else:
        assessment = "NO_CHECKED_POINTS_SUPPORTED"

    return {
        "id": item["id"],
        "query": item["query"],
        "answerability": item.get("answerability"),
        "expected_response_behavior": item.get(
            "expected_response_behavior"
        ),
        "assessment": assessment,
        "evidence_points": point_results,
        "unchecked_point_indexes": unchecked_indexes,
        "must_not_claim": item.get("must_not_claim", []),
        "limitation_note": (
            "must_not_claim items require separate response-level "
            "validation; retrieval phrase matching cannot verify "
            "that a generated answer avoids unsupported claims."
        ),
    }


def main():
    dataset = load_dataset()
    annotated = [
        item for item in dataset
        if "evidence_checks" in item
    ]

    db = SessionLocal()

    try:
        database_name = db.execute(
            text("SELECT current_database()")
        ).scalar_one()

        if database_name != EXPECTED_DATABASE:
            raise RuntimeError(
                f"Expected {EXPECTED_DATABASE}, connected to {database_name}"
            )

        embedding_service = EmbeddingService(device="cpu")

        print("EVIDENCE SUFFICIENCY EVALUATION")
        print("=" * 75)
        print(f"Database: {database_name}")
        print(f"Embedding model: {embedding_service.model_name}")
        print(f"Total golden queries: {len(dataset)}")
        print(f"Annotated queries: {len(annotated)}")
        print(f"Retrieval depth: {TOP_K}")
        print("=" * 75)

        results = []

        for item in dataset:
            retrieved = retrieve_similar_chunks(
                db=db,
                query=item["query"],
                top_k=TOP_K,
                embedding_service=embedding_service,
            )

            result = evaluate_record(item, retrieved)
            result["retrieved_chunks"] = [
                {
                    "rank": rank,
                    "source_filename": chunk.source_filename,
                    "chunk_id": chunk.chunk_id,
                    "similarity_score": round(
                        float(chunk.similarity_score), 4
                    ),
                }
                for rank, chunk in enumerate(retrieved, start=1)
            ]

            results.append(result)

            print(
                f"[{result['id']}] "
                f"{result['assessment']}"
            )

        annotated_results = [
            result for result in results
            if result["assessment"] != "NOT_ASSESSED"
        ]

        assessment_counts = Counter(
            result["assessment"] for result in annotated_results
        )

        point_results = [
            point
            for result in annotated_results
            for point in result.get("evidence_points", [])
        ]

        point_counts = Counter(
            point["status"] for point in point_results
        )

        supported_points = point_counts["SUPPORTED"]
        total_points = len(point_results)

        report = {
            "database": database_name,
            "embedding_model": embedding_service.model_name,
            "top_k": TOP_K,
            "total_queries": len(dataset),
            "annotated_queries": len(annotated),
            "unannotated_queries": len(dataset) - len(annotated),
            "query_assessment_counts": dict(assessment_counts),
            "evidence_point_counts": dict(point_counts),
            "metrics": {
                "checked_evidence_points": total_points,
                "supported_evidence_points": supported_points,
                "exact_phrase_support_rate": round(
                    supported_points / total_points, 4
                ) if total_points else None,
            },
            "evaluation_method": (
                "Case-insensitive exact phrase matching against "
                "retrieved top-k chunks from the annotated source document."
            ),
            "limitations": [
                "Exact phrase matching can miss semantically equivalent wording.",
                "Phrase presence does not prove logical entailment.",
                "Only explicitly annotated evidence checks are evaluated.",
                "Negative policy claims require separate response-level evaluation.",
                "Unannotated golden queries are reported as NOT_ASSESSED."
            ],
            "results": results,
        }

        REPORT_PATH.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print("\n" + "=" * 75)
        print("EVALUATION SUMMARY")
        print("=" * 75)
        print(f"Total queries: {len(dataset)}")
        print(f"Annotated queries: {len(annotated)}")
        print(f"Unannotated queries: {len(dataset) - len(annotated)}")
        print(f"Evidence points checked: {total_points}")
        print(f"Evidence points supported: {supported_points}")
        print(f"Evidence point counts: {dict(point_counts)}")
        print(
            "Exact phrase support rate: "
            f"{supported_points / total_points:.2%}"
            if total_points else "Exact phrase support rate: N/A"
        )
        print(f"\nReport saved: {REPORT_PATH}")
        print("Evaluation completed.")

    finally:
        db.close()


if __name__ == "__main__":
    main()