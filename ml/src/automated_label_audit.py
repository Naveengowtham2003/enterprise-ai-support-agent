
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = (
    ML_ROOT
    / "data"
    / "curated"
    / "queue_label_approval.csv"
)

DEFAULT_MODEL = (
    ML_ROOT
    / "models"
    / "queue_classifier.joblib"
)

DEFAULT_OUTPUT = (
    ML_ROOT
    / "data"
    / "processed"
    / "model_errors"
    / "label_audit"
    / "automated_label_recommendations.csv"
)

VALID_QUEUES = {
    "Technical Support",
    "Product Support",
    "IT Support",
    "Service Outages and Maintenance",
}


# These rules generate suggestions, not verified labels.
RULES = [
    {
        "queue": "IT Support",
        "name": "security_incident",
        "keywords": [
            "unauthorized access",
            "unapproved access",
            "data breach",
            "compromised account",
            "suspicious login",
            "phishing",
            "ransomware",
            "malware",
        ],
    },
    {
        "queue": "Service Outages and Maintenance",
        "name": "service_outage",
        "keywords": [
            "widespread outage",
            "service outage",
            "unexpected downtime",
            "service unavailable",
            "multiple applications affected",
            "system-wide outage",
        ],
    },
    {
        "queue": "Product Support",
        "name": "product_guidance",
        "keywords": [
            "product features",
            "feature availability",
            "how to use",
            "usage guidance",
            "user guide",
            "tutorial",
            "product documentation",
            "scalability features",
        ],
    },
    {
        "queue": "Technical Support",
        "name": "technical_malfunction",
        "keywords": [
            "driver malfunction",
            "device disconnects",
            "software crash",
            "application crashes",
            "installation error",
            "connection problems",
            "technical malfunction",
        ],
    },
]


def load_model(model_path: Path):
    """Load the trained queue classification model."""

    if not model_path.exists():
        raise FileNotFoundError(
            f"Queue model not found: {model_path}"
        )

    model = joblib.load(model_path)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "The loaded model must support predict_proba()."
        )

    if not hasattr(model, "classes_"):
        raise TypeError(
            "The loaded model must expose classes_."
        )

    model_queues = set(model.classes_)

    if not model_queues.issubset(VALID_QUEUES):
        raise ValueError(
            f"Unexpected model classes: {model_queues}"
        )

    return model


def load_audit_dataset(input_path: Path) -> pd.DataFrame:
    """Load and validate the existing audit sample."""

    if not input_path.exists():
        raise FileNotFoundError(
            f"Audit dataset not found: {input_path}"
        )

    df = pd.read_csv(input_path, keep_default_na=False)

    required_columns = {
        "source_row_id",
        "text",
        "original_label",
        "approval_status",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df["source_row_id"].duplicated().any():
        raise ValueError("Duplicate source IDs detected.")

    if not df["original_label"].isin(VALID_QUEUES).all():
        raise ValueError("Invalid original queue labels.")

    if df["text"].astype(str).str.strip().eq("").any():
        raise ValueError("Empty ticket descriptions detected.")

    return df


def apply_routing_rules(text: str) -> dict:
    """
    Return a rule-based queue suggestion.

    Multiple different matching queues are treated as ambiguous.
    """

    normalized_text = str(text).lower()

    matched_rules = []

    for rule in RULES:
        matched_keywords = [
            keyword
            for keyword in rule["keywords"]
            if keyword in normalized_text
        ]

        if matched_keywords:
            matched_rules.append({
                "queue": rule["queue"],
                "rule": rule["name"],
                "keywords": matched_keywords,
            })

    matched_queues = {
        item["queue"] for item in matched_rules
    }

    if len(matched_queues) == 0:
        return {
            "rule_queue": "",
            "rule_status": "no_match",
            "rule_evidence": "",
        }

    if len(matched_queues) > 1:
        return {
            "rule_queue": "",
            "rule_status": "conflicting_rules",
            "rule_evidence": str(matched_rules),
        }

    selected_queue = next(iter(matched_queues))

    evidence = [
        f"{item['rule']}: {', '.join(item['keywords'])}"
        for item in matched_rules
    ]

    return {
        "rule_queue": selected_queue,
        "rule_status": "single_queue_match",
        "rule_evidence": " | ".join(evidence),
    }



def predict_queue(model, text: str) -> dict:
    """Generate an ML prediction and probability information."""

    probabilities = np.asarray(
        model.predict_proba([text])[0],
        dtype=float,
    )

    if probabilities.ndim != 1:
        raise ValueError(
            "Model probabilities must be a one-dimensional array."
        )

    if len(probabilities) != len(model.classes_):
        raise ValueError(
            "Probability count does not match model classes."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Model returned non-finite probabilities."
        )

    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError(
            "Model returned probabilities outside [0, 1]."
        )

    if not np.isclose(probabilities.sum(), 1.0, atol=1e-5):
        raise ValueError(
            "Model probabilities must sum to approximately 1."
        )

    ranked_indices = np.argsort(probabilities)[::-1]

    best_index = ranked_indices[0]

    second_index = (
        ranked_indices[1]
        if len(ranked_indices) > 1
        else None
    )

    predicted_queue = str(model.classes_[best_index])

    top_probability = float(probabilities[best_index])

    second_probability = (
        float(probabilities[second_index])
        if second_index is not None
        else 0.0
    )

    return {
        "model_queue": predicted_queue,
        "top_class_probability": round(top_probability, 4),
        "prediction_margin": round(
            top_probability - second_probability,
            4,
        ),
    }



def generate_recommendation(rule_result, model_result) -> dict:
    """
    Compare rule and model outputs.

    Never silently resolve disagreements.
    All candidates require validation.
    """

    rule_queue = rule_result["rule_queue"]
    rule_status = rule_result["rule_status"]
    model_queue = model_result["model_queue"]

    if rule_status == "conflicting_rules":
        status = "rule_conflict_requires_human_review"
        candidate_queue = ""
        candidate_source = "none"

    elif rule_status == "no_match":
        status = "model_only_candidate_requires_review"
        candidate_queue = model_queue
        candidate_source = "model_only"

    elif rule_queue == model_queue:
        status = "rule_model_agreement_requires_validation"
        candidate_queue = rule_queue
        candidate_source = "rule_and_model"

    else:
        status = "rule_model_disagreement_requires_human_review"
        candidate_queue = ""
        candidate_source = "none"

    return {
        "recommendation_status": status,
        "candidate_queue": candidate_queue,
        "candidate_source": candidate_source,
        "review_required": True,
    }


def audit_ticket_dataset(
    df: pd.DataFrame,
    model,
) -> pd.DataFrame:
    """Run automated rules and ML predictions over every ticket."""

    results = []

    for _, row in df.iterrows():
        rule_result = apply_routing_rules(row["text"])

        model_result = predict_queue(
            model,
            row["text"],
        )

        recommendation = generate_recommendation(
            rule_result,
            model_result,
        )

        results.append({
    "source_row_id": row["source_row_id"],
    "original_label": row["original_label"],

    "rule_queue": rule_result["rule_queue"],
    "rule_status": rule_result["rule_status"],
    "rule_evidence": rule_result["rule_evidence"],

    "model_queue": model_result["model_queue"],
    "top_class_probability": (
        model_result["top_class_probability"]
    ),
    "prediction_margin": (
        model_result["prediction_margin"]
    ),

    "recommendation_status": (
        recommendation["recommendation_status"]
    ),
    "candidate_queue": (
        recommendation["candidate_queue"]
    ),
    "candidate_source": (
        recommendation["candidate_source"]
    ),
    "review_required": (
        recommendation["review_required"]
    ),
})

    result_df = pd.DataFrame(results)

    return result_df



def print_summary(results: pd.DataFrame) -> None:
    """Display the audit report summary."""

    print("\nAUTOMATED LABEL AUDIT SUMMARY")
    print("=" * 55)

    print(f"Total tickets analysed: {len(results)}")

    print("\nRecommendation status:")
    print(
        results["recommendation_status"]
        .value_counts()
        .to_string()
    )

    print("\nRule-based suggestions:")
    print(
        results["rule_queue"]
        .replace("", "No suggestion")
        .value_counts()
        .to_string()
    )

    print("\nML predictions:")
    print(
        results["model_queue"]
        .value_counts()
        .to_string()
    )

    disagreement_status = (
        "rule_model_disagreement_requires_human_review"
    )

    disagreements = results[
        results["recommendation_status"]
        == disagreement_status
    ]

    print(
        f"\nRule/model disagreements: {len(disagreements)}"
    )

    conflict_status = "rule_conflict_requires_human_review"

    conflicts = results[
        results["recommendation_status"]
        == conflict_status
    ]

    print(
        f"Conflicting rules requiring review: {len(conflicts)}"
    )

    print(
        "\nNote: Model probabilities are not calibrated "
        "confidence scores. No labels were automatically approved."
    )



def run_pipeline(
    input_path: Path,
    model_path: Path,
    output_path: Path,
) -> pd.DataFrame:

    print("Loading audit dataset...")

    df = load_audit_dataset(input_path)

    print("Loading trained queue model...")

    model = load_model(model_path)

    print("Running automated audit...")

    results = audit_ticket_dataset(df, model)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(output_path, index=False)

    print_summary(results)

    print(f"\nAudit report saved to: {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Automated ticket queue label audit."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    run_pipeline(
        input_path=args.input,
        model_path=args.model,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
