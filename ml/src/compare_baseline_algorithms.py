
from __future__ import annotations
from sklearn.metrics import make_scorer
import json
import time
from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import (
    ComplementNB,
    MultinomialNB,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ML_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ML_ROOT / "data" / "processed" / "english_it_tickets.csv"
)

OUTPUT_DIR = ML_ROOT / "data" / "experiments"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGETS = ("queue", "priority")

SCORING = {
    "accuracy": "accuracy",
    "macro_precision": make_scorer(
        precision_score,
        average="macro",
        zero_division=0,
    ),
    "macro_recall": make_scorer(
        recall_score,
        average="macro",
        zero_division=0,
    ),
    "macro_f1": make_scorer(
        f1_score,
        average="macro",
        zero_division=0,
    ),
    "weighted_f1": make_scorer(
        f1_score,
        average="weighted",
        zero_division=0,
    ),
}


def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the processed ticket dataset."""

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    df = pd.read_csv(data_path)

    required = {
        "source_row_id",
        "text",
        "queue",
        "priority",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df[list(required)].isna().any().any():
        raise ValueError(
            "Required dataset columns contain missing values."
        )

    if df["source_row_id"].duplicated().any():
        raise ValueError("Duplicate source IDs detected.")

    if df["text"].astype(str).str.strip().eq("").any():
        raise ValueError("Empty ticket descriptions detected.")

    return df.copy()


def create_training_partition(
    df: pd.DataFrame,
    target: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Recreate the original stratified split.

    The held-out test partition is returned but never used
    for algorithm selection.
    """

    if target not in TARGETS:
        raise ValueError(
            f"Unsupported target: {target}"
        )

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[target],
    )

    train_ids = set(train_df["source_row_id"])
    test_ids = set(test_df["source_row_id"])

    if train_ids.intersection(test_ids):
        raise ValueError("Training/test data overlap detected.")

    return train_df.copy(), test_df.copy()


def build_vectorizer() -> TfidfVectorizer:
    """Build a shared TF-IDF configuration."""

    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        max_features=30000,
        min_df=2,
        sublinear_tf=True,
    )


def build_candidates() -> dict:
    """Return comparable text-classification pipelines."""

    return {
        "logistic_regression": Pipeline([
            ("tfidf", build_vectorizer()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),

        "linear_svm": Pipeline([
            ("tfidf", build_vectorizer()),
            (
                "classifier",
                LinearSVC(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),

        "multinomial_nb": Pipeline([
            ("tfidf", build_vectorizer()),
            (
                "classifier",
                MultinomialNB(alpha=1.0),
            ),
        ]),

        "complement_nb": Pipeline([
            ("tfidf", build_vectorizer()),
            (
                "classifier",
                ComplementNB(alpha=1.0),
            ),
        ]),
    }


def validate_training_data(
    train_df: pd.DataFrame,
    target: str,
    cv_folds: int = CV_FOLDS,
) -> None:
    """Ensure every class can participate in stratified CV."""

    if target not in train_df.columns:
        raise ValueError(
            f"Target column not found: {target}"
        )

    if train_df.empty:
        raise ValueError("Training partition is empty.")

    if train_df[target].isna().any():
        raise ValueError("Target labels contain missing values.")

    if cv_folds < 2:
        raise ValueError("At least two CV folds are required.")

    class_counts = train_df[target].value_counts()

    if class_counts.min() < cv_folds:
        raise ValueError(
            "Every class must contain at least "
            f"{cv_folds} records for stratified CV."
        )


def compare_target(
    train_df: pd.DataFrame,
    target: str,
    cv_folds: int = CV_FOLDS,
) -> pd.DataFrame:
    """
    Compare candidate algorithms using training data only.

    Cross-validation is performed inside the training partition.
    The held-out test partition is never passed to this function.
    """

    validate_training_data(
        train_df,
        target,
        cv_folds,
    )

    x_train = train_df["text"].astype(str)
    y_train = train_df[target].astype(str)

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    candidates = build_candidates()
    results = []

    for model_name, pipeline in candidates.items():
        print(f"  Comparing {model_name}...")

        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            return_train_score=False,
            n_jobs=1,
            error_score="raise",
        )

        results.append({
            "target": target,
            "model": model_name,
            "cv_folds": cv_folds,
            "accuracy_mean": float(
                scores["test_accuracy"].mean()
            ),
            "accuracy_std": float(
                scores["test_accuracy"].std()
            ),
            "macro_precision_mean": float(
                scores["test_macro_precision"].mean()
            ),
            "macro_recall_mean": float(
                scores["test_macro_recall"].mean()
            ),
            "macro_f1_mean": float(
                scores["test_macro_f1"].mean()
            ),
            "macro_f1_std": float(
                scores["test_macro_f1"].std()
            ),
            "weighted_f1_mean": float(
                scores["test_weighted_f1"].mean()
            ),
            "mean_fit_time_seconds": float(
                scores["fit_time"].mean()
            ),
            "mean_prediction_time_seconds": float(
                scores["score_time"].mean()
            ),
        })

    results_df = pd.DataFrame(results)

    return results_df.sort_values(
        by=["macro_f1_mean", "weighted_f1_mean"],
        ascending=False,
    ).reset_index(drop=True)


def run_experiments(
    data_path: Path = DATA_PATH,
) -> dict:
    """Run cross-validation comparisons for both targets."""

    print("Loading dataset...")

    df = load_dataset(data_path)

    print(f"Dataset records: {len(df):,}")

    all_results = {}

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for target in TARGETS:
        print(f"\n{'=' * 55}")
        print(f"ALGORITHM COMPARISON: {target.upper()}")
        print("=" * 55)

        train_df, test_df = create_training_partition(
            df,
            target,
        )

        print(f"Training records: {len(train_df):,}")
        print(f"Held-out test records reserved: {len(test_df):,}")
        print(f"Cross-validation folds: {CV_FOLDS}")

        results = compare_target(
            train_df,
            target,
        )

        all_results[target] = results

        print("\nCross-validation results:")
        print(results.to_string(index=False))

        results.to_csv(
            OUTPUT_DIR / f"{target}_algorithm_comparison.csv",
            index=False,
        )

    report = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cross_validation": {
            "strategy": "StratifiedKFold",
            "folds": CV_FOLDS,
            "selection_metric": "macro_f1_mean",
        },
        "test_set_policy": (
            "The held-out test partition was reserved and "
            "not used for algorithm selection."
        ),
        "results": {
            target: records.to_dict(orient="records")
            for target, records in all_results.items()
        },
    }

    report_path = OUTPUT_DIR / "algorithm_comparison.json"

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nAlgorithm comparison completed.")
    print(f"Reports saved to: {OUTPUT_DIR}")

    return all_results


def main() -> None:
    run_experiments()


if __name__ == "__main__":
    main()
