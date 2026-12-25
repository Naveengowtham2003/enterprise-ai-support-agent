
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
REPORT_PATH = EVALUATION_DIR / "answerability_evaluation_report.json"

EXPECTED_DATABASE = "enterprise_ai_support"

# Use the smallest tested depth that achieved complete evidence coverage.
TOP_K = 5

# Candidate thresholds for exploratory analysis only.
THRESHOLDS = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80,
]

VALID_LABELS = {
    "answerable",
    "in_scope_unanswerable",
    "out_of_scope",
}


def safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def load_dataset() -> list[dict]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    if not isinstance(data, list) or not data:
        raise ValueError("Golden dataset must be a non-empty JSON list.")

    required_fields = {
        "id",
        "query",
        "expected_document",
        "answerability",
    }

    seen_ids = set()

    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Every dataset entry must be a JSON object.")

        if not required_fields.issubset(item):
            raise ValueError(
                f"Dataset entry is missing required fields: {item}"
            )

        if not isinstance(item["id"], str) or not item["id"].strip():
            raise ValueError(f"Invalid ID: {item}")

        if not isinstance(item["query"], str) or not item["query"].strip():
            raise ValueError(f"Invalid query: {item}")

        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate evaluation ID: {item['id']}")

        seen_ids.add(item["id"])

        if item["answerability"] not in VALID_LABELS:
            raise ValueError(
                f"Invalid answerability label for {item['id']}: "
                f"{item['answerability']}"
            )

        expected = item["expected_document"]

        if item["answerability"] == "answerable":
            if not isinstance(expected, str) or not expected.strip():
                raise ValueError(
                    f"Answerable query {item['id']} must have "
                    "an expected_document."
                )
        elif expected is not None:
            raise ValueError(
                f"Unanswerable query {item['id']} must have "
                "expected_document=None."
            )

    return data


def calculate_metrics(results: list[dict], threshold: float) -> dict:
    """
    Positive class: answerable.
    Negative class: both unanswerable categories.
    """

    tp = fp = tn = fn = 0

    for item in results:
        actual_answerable = item["answerability"] == "answerable"

        predicted_answerable = (
            item["top_similarity"] is not None
            and item["top_similarity"] >= threshold
        )

        if actual_answerable and predicted_answerable:
            tp += 1
        elif not actual_answerable and predicted_answerable:
            fp += 1
        elif not actual_answerable and not predicted_answerable:
            tn += 1
        else:
            fn += 1

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall,
    )

    balanced_accuracy = (recall + specificity) / 2

    return {
        "threshold": threshold,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
    }


def calculate_group_analysis(results: list[dict], threshold: float) -> dict:
    """
    Analyze the two negative groups separately.

    False acceptance means an unanswerable query was classified
    as answerable by the similarity threshold.
    """

    groups = {}

    for label in ("in_scope_unanswerable", "out_of_scope"):
        group = [
            item for item in results
            if item["answerability"] == label
        ]

        accepted = [
            item for item in group
            if item["top_similarity"] is not None
            and item["top_similarity"] >= threshold
        ]

        groups[label] = {
            "query_count": len(group),
            "accepted_as_answerable": len(accepted),
            "rejected_as_unanswerable": len(group) - len(accepted),
            "false_acceptance_rate": round(
                safe_divide(len(accepted), len(group)), 4
            ),
            "accepted_query_ids": [
                item["id"] for item in accepted
            ],
        }

    return groups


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

        label_counts = {
            label: sum(
                item["answerability"] == label
                for item in dataset
            )
            for label in sorted(VALID_LABELS)
        }

        print("RAG ANSWERABILITY EVALUATION")
        print("=" * 75)
        print(f"Database: {database_name}")
        print(f"Documents: {document_count}")
        print(f"Chunks: {chunk_count}")
        print(f"Embedding model: {embedding_service.model_name}")
        print(f"Retrieval depth: {TOP_K}")
        print(f"Total queries: {len(dataset)}")

        print("\nDataset distribution:")

        for label, count in label_counts.items():
            print(f"  {label}: {count}")

        print("\nRunning retrieval evaluation...")
        print("=" * 75)

        evaluation_results = []

        for item in dataset:
            retrieved = retrieve_similar_chunks(
                db=db,
                query=item["query"],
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

            top_similarity = (
                retrieved_documents[0]["similarity_score"]
                if retrieved_documents else None
            )

            result = {
                "id": item["id"],
                "query": item["query"],
                "answerability": item["answerability"],
                "expected_document": item["expected_document"],
                "top_similarity": top_similarity,
                "top_document": (
                    retrieved_documents[0]["document"]
                    if retrieved_documents else None
                ),
                "retrieved_documents": retrieved_documents,
            }

            evaluation_results.append(result)

            print(
                f"[{item['id']}] "
                f"{item['answerability']} | "
                f"top similarity: "
                f"{top_similarity if top_similarity is not None else 'N/A'}"
            )

        threshold_analyses = []

        print("\n" + "=" * 100)
        print("THRESHOLD ANALYSIS")
        print("=" * 100)

        print(
            f"{'Threshold':>9} | {'TP':>3} | {'FP':>3} | "
            f"{'TN':>3} | {'FN':>3} | {'Precision':>9} | "
            f"{'Recall':>7} | {'Specificity':>11} | {'F1':>6}"
        )

        for threshold in THRESHOLDS:
            metrics = calculate_metrics(
                evaluation_results,
                threshold,
            )

            threshold_analyses.append(metrics)

            print(
                f"{threshold:>9.2f} | "
                f"{metrics['true_positives']:>3} | "
                f"{metrics['false_positives']:>3} | "
                f"{metrics['true_negatives']:>3} | "
                f"{metrics['false_negatives']:>3} | "
                f"{metrics['precision']:>9.3f} | "
                f"{metrics['recall']:>7.3f} | "
                f"{metrics['specificity']:>11.3f} | "
                f"{metrics['f1']:>6.3f}"
            )

        group_analyses = {
            str(threshold): calculate_group_analysis(
                evaluation_results,
                threshold,
            )
            for threshold in THRESHOLDS
        }

        report = {
            "database": database_name,
            "embedding_model": embedding_service.model_name,
            "top_k": TOP_K,
            "total_queries": len(dataset),
            "label_distribution": label_counts,
            "positive_class": "answerable",
            "negative_classes": [
                "in_scope_unanswerable",
                "out_of_scope",
            ],
            "decision_rule": (
                "Predicted answerable when top_similarity >= threshold"
            ),
            "threshold_analyses": threshold_analyses,
            "negative_group_analysis": group_analyses,
            "results": evaluation_results,
            "production_threshold_selected": False,
            "limitations": [
                "Cosine similarity is a retrieval relevance signal, "
                "not proof that sufficient evidence exists.",
                "Answerability labels are based on the current "
                "knowledge-base scope and annotations.",
                "The evaluation dataset is small and requires "
                "broader validation.",
                "No production abstention threshold has been selected.",
            ],
        }

        REPORT_PATH.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print("\n" + "=" * 75)
        print("EVALUATION COMPLETED")
        print("=" * 75)
        print(f"Results: {len(evaluation_results)}")
        print(f"Report saved to: {REPORT_PATH}")
        print("No production threshold has been selected.")

    finally:
        db.close()


if __name__ == "__main__":
    main()
