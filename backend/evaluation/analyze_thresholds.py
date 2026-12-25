
import json
from pathlib import Path

EVALUATION_DIR = Path(__file__).resolve().parent
REPORT_PATH = EVALUATION_DIR / "retrieval_evaluation_report.json"
OUTPUT_PATH = EVALUATION_DIR / "threshold_analysis_report.json"

# These are candidate values for analysis, not production settings.
THRESHOLDS = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80,
]


def safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> None:
    if not REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation report not found: {REPORT_PATH}"
        )

    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    results = report.get("results", [])

    if not results:
        raise ValueError("Evaluation report contains no results.")

    labelled_results = [
        item for item in results
        if item.get("top_similarity") is not None
    ]

    if not labelled_results:
        raise ValueError("No similarity scores available.")

    positive_count = sum(
        item["expected_document"] is not None
        for item in labelled_results
    )
    negative_count = len(labelled_results) - positive_count

    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "Threshold analysis requires both supported "
            "and out-of-scope examples."
        )

    analyses = []

    print("RAG RELEVANCE THRESHOLD ANALYSIS")
    print("=" * 90)
    print(f"Supported examples: {positive_count}")
    print(f"Out-of-scope examples: {negative_count}")
    print(f"Total examples: {len(labelled_results)}")
    print("\nA query is accepted when top_similarity >= threshold.")
    print("\n")

    for threshold in THRESHOLDS:
        tp = fp = tn = fn = 0

        for item in labelled_results:
            actual_supported = (
                item["expected_document"] is not None
            )
            predicted_supported = (
                item["top_similarity"] >= threshold
            )

            if actual_supported and predicted_supported:
                tp += 1
            elif not actual_supported and predicted_supported:
                fp += 1
            elif not actual_supported and not predicted_supported:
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

        result = {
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

        analyses.append(result)

        print(
            f"{threshold:>8.2f} | "
            f"{tp:>3} | {fp:>3} | {tn:>3} | {fn:>3} | "
            f"{precision:>8.3f} | {recall:>6.3f} | "
            f"{specificity:>10.3f} | {f1:>6.3f}"
        )

    output = {
        "source_report": REPORT_PATH.name,
        "decision_rule": "accept when top_similarity >= threshold",
        "example_count": len(labelled_results),
        "supported_count": positive_count,
        "out_of_scope_count": negative_count,
        "production_threshold_selected": False,
        "analyses": analyses,
        "warning": (
            "Small evaluation dataset. These results are exploratory "
            "and must not be treated as production threshold validation."
        ),
    }

    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 90)
    print(f"Analysis saved to: {OUTPUT_PATH}")
    print("No production threshold has been selected.")


if __name__ == "__main__":
    main()
