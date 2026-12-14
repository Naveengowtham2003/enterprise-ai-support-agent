
from pathlib import Path

import pandas as pd


ML_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ML_ROOT / "data" / "processed" / "english_it_tickets.csv"

PREDICTION_DIR = (
    ML_ROOT / "data" / "evaluation" / "selected_models"
)

OUTPUT_DIR = (
    ML_ROOT / "data" / "evaluation" / "selected_model_errors"
)

TARGETS = ("queue", "priority")

REVIEW_SAMPLE_SIZE = 20
RANDOM_STATE = 42

REQUIRED_SOURCE_COLUMNS = {
    "source_row_id",
    "text",
    "queue",
    "priority",
}

REQUIRED_PREDICTION_COLUMNS = {
    "source_row_id",
    "actual",
    "predicted",
    "correct",
}


def load_source_dataset() -> pd.DataFrame:
    """Load and validate the original processed ticket dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    missing = REQUIRED_SOURCE_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            f"Source dataset missing columns: {sorted(missing)}"
        )

    if df["source_row_id"].isna().any():
        raise ValueError("Source dataset contains missing IDs.")

    if df["source_row_id"].duplicated().any():
        raise ValueError("Source dataset contains duplicate IDs.")

    if df["text"].isna().any():
        raise ValueError("Source dataset contains missing ticket text.")

    return df


def load_predictions(target: str) -> pd.DataFrame:
    """Load and validate predictions for one classification target."""

    if target not in TARGETS:
        raise ValueError(f"Unsupported target: {target}")

    path = PREDICTION_DIR / f"{target}_linear_svm_predictions.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {path}"
        )

    predictions = pd.read_csv(path)

    missing = REQUIRED_PREDICTION_COLUMNS - set(predictions.columns)

    if missing:
        raise ValueError(
            f"Prediction file missing columns: {sorted(missing)}"
        )

    if predictions["source_row_id"].isna().any():
        raise ValueError("Prediction file contains missing IDs.")

    if predictions["source_row_id"].duplicated().any():
        raise ValueError("Prediction file contains duplicate IDs.")

    if predictions[["actual", "predicted"]].isna().any().any():
        raise ValueError("Prediction file contains missing labels.")

    if not predictions["correct"].isin([True, False]).all():
        raise ValueError(
            "Prediction file contains invalid correctness values."
        )

    calculated_correct = (
        predictions["actual"] == predictions["predicted"]
    )

    if not calculated_correct.equals(predictions["correct"]):
        raise ValueError(
            "Correctness column does not match actual and predicted labels."
        )

    return predictions


def build_error_dataset(
    source: pd.DataFrame,
    predictions: pd.DataFrame,
    target: str,
) -> pd.DataFrame:
    """
    Join prediction errors with original ticket text.

    The source dataset is never modified.
    """

    if target not in TARGETS:
        raise ValueError(f"Unsupported target: {target}")

    if predictions["source_row_id"].duplicated().any():
        raise ValueError("Duplicate prediction IDs detected.")

    merged = predictions.merge(
        source[["source_row_id", "text"]],
        on="source_row_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    expected_correct = (
    predictions["actual"] == predictions["predicted"]
)

    if not predictions["correct"].equals(expected_correct):
        raise ValueError(
            "Prediction correctness flags do not match actual and predicted labels."
        )

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        missing_ids = merged.loc[
            unmatched, "source_row_id"
        ].tolist()

        raise ValueError(
            f"Predictions contain unknown source IDs: {missing_ids[:10]}"
        )

    merged = merged.drop(columns=["_merge"])

    # Verify the prediction's actual label against the source label.
    source_labels = source.set_index("source_row_id")[target]

    expected_actual = merged["source_row_id"].map(source_labels)

    if not expected_actual.equals(merged["actual"]):
        raise ValueError(
            "Prediction actual labels do not match source dataset labels."
        )

    errors = merged.loc[
        ~merged["correct"].astype(bool)
    ].copy()

    errors["target"] = target
    errors["confusion_pair"] = (
        errors["actual"].astype(str)
        + " -> "
        + errors["predicted"].astype(str)
    )

    return errors[
        [
            "source_row_id",
            "target",
            "actual",
            "predicted",
            "correct",
            "confusion_pair",
            "text",
        ]
    ].reset_index(drop=True)


def summarize_confusion_pairs(
    errors: pd.DataFrame,
) -> pd.DataFrame:
    """Count and rank the most common classification errors."""

    if errors.empty:
        return pd.DataFrame(
            columns=[
                "actual",
                "predicted",
                "confusion_pair",
                "error_count",
                "error_percentage",
            ]
        )

    summary = (
        errors.groupby(
            ["actual", "predicted", "confusion_pair"],
            dropna=False,
        )
        .size()
        .reset_index(name="error_count")
    )

    total_errors = summary["error_count"].sum()

    summary["error_percentage"] = (
        summary["error_count"] / total_errors * 100
    ).round(2)

    return summary.sort_values(
        ["error_count", "confusion_pair"],
        ascending=[False, True],
    ).reset_index(drop=True)


def create_review_sample(
    errors: pd.DataFrame,
    sample_size: int = REVIEW_SAMPLE_SIZE,
) -> pd.DataFrame:
    """
    Select a reproducible sample from each confusion pair.

    This gives smaller error groups a chance to be inspected
    rather than selecting only the largest group.
    """

    if sample_size < 1:
        raise ValueError("sample_size must be at least 1.")

    if errors.empty:
        return errors.copy()

    samples = []

    for _, group in errors.groupby(
        "confusion_pair",
        sort=True,
    ):
        sample = group.sample(
            n=min(sample_size, len(group)),
            random_state=RANDOM_STATE,
        )

        samples.append(sample)

    return (
        pd.concat(samples, ignore_index=True)
        .sort_values(
            ["confusion_pair", "source_row_id"]
        )
        .reset_index(drop=True)
    )


def analyze_target(
    source: pd.DataFrame,
    target: str,
) -> dict:
    """Run error analysis for one classification target."""

    print(f"\n{'=' * 65}")
    print(f"ERROR ANALYSIS: {target.upper()}")
    print(f"{'=' * 65}")

    predictions = load_predictions(target)

    errors = build_error_dataset(
        source=source,
        predictions=predictions,
        target=target,
    )

    total = len(predictions)
    error_count = len(errors)
    correct_count = total - error_count

    error_rate = (
        error_count / total * 100 if total else 0.0
    )

    print(f"Holdout predictions: {total:,}")
    print(f"Correct predictions: {correct_count:,}")
    print(f"Incorrect predictions: {error_count:,}")
    print(f"Error rate: {error_rate:.2f}%")

    summary = summarize_confusion_pairs(errors)

    review_sample = create_review_sample(errors)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    error_path = OUTPUT_DIR / f"{target}_errors.csv"
    summary_path = OUTPUT_DIR / f"{target}_confusion_summary.csv"
    sample_path = OUTPUT_DIR / f"{target}_review_sample.csv"

    errors.to_csv(error_path, index=False)
    summary.to_csv(summary_path, index=False)
    review_sample.to_csv(sample_path, index=False)

    print("\nTop confusion pairs:")

    if summary.empty:
        print("No classification errors found.")
    else:
        print(summary.head(10).to_string(index=False))

    print("\nSaved files:")
    print(f"Errors: {error_path}")
    print(f"Confusion summary: {summary_path}")
    print(f"Review sample: {sample_path}")

    return {
        "target": target,
        "total_predictions": total,
        "correct_predictions": correct_count,
        "incorrect_predictions": error_count,
        "error_rate": error_rate,
        "error_count_by_pair": summary.to_dict(orient="records"),
        "error_file": str(error_path),
        "summary_file": str(summary_path),
        "review_sample_file": str(sample_path),
    }


def run_analysis() -> None:
    print("Loading source ticket dataset...")

    source = load_source_dataset()

    print(f"Source records: {len(source):,}")

    results = []

    for target in TARGETS:
        results.append(
            analyze_target(source, target)
        )

    report = {
        "experiment": "selected_linear_svm_error_analysis",
        "dataset_records": len(source),
        "targets": results,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT_DIR / "error_analysis_summary.json"

    import json

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("ERROR ANALYSIS COMPLETED")
    print("=" * 65)
    print(f"Summary report: {report_path}")


if __name__ == "__main__":
    run_analysis()
