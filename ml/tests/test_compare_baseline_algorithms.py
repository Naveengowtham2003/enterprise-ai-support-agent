
import pandas as pd
import pytest

from ml.src.compare_baseline_algorithms import (
    build_candidates,
    compare_target,
    create_training_partition,
    load_dataset,
    validate_training_data,
)


@pytest.fixture
def sample_dataset():
    return pd.DataFrame({
        "source_row_id": range(1, 101),
        "text": [
            f"Customer support ticket description {i}"
            for i in range(100)
        ],
        "queue": [
            "Technical Support",
            "Product Support",
        ] * 50,
        "priority": [
            "high",
            "medium",
            "low",
            "high",
        ] * 25,
    })


def test_dataset_loads_successfully(tmp_path, sample_dataset):
    path = tmp_path / "tickets.csv"
    sample_dataset.to_csv(path, index=False)

    loaded = load_dataset(path)

    assert len(loaded) == 100
    assert set(loaded.columns) >= {
        "source_row_id",
        "text",
        "queue",
        "priority",
    }


def test_dataset_rejects_duplicate_ids(tmp_path, sample_dataset):
    path = tmp_path / "tickets.csv"

    modified = sample_dataset.copy()
    modified.loc[1, "source_row_id"] = (
        modified.loc[0, "source_row_id"]
    )

    modified.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Duplicate"):
        load_dataset(path)


def test_dataset_rejects_empty_text(tmp_path, sample_dataset):
    path = tmp_path / "tickets.csv"

    modified = sample_dataset.copy()
    modified.loc[0, "text"] = " "

    modified.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Empty"):
        load_dataset(path)


def test_training_partition_has_no_overlap(sample_dataset):
    train_df, test_df = create_training_partition(
        sample_dataset,
        "queue",
    )

    train_ids = set(train_df["source_row_id"])
    test_ids = set(test_df["source_row_id"])

    assert train_ids.isdisjoint(test_ids)
    assert len(train_df) + len(test_df) == len(sample_dataset)


def test_training_partition_is_reproducible(sample_dataset):
    train_a, test_a = create_training_partition(
        sample_dataset,
        "queue",
    )

    train_b, test_b = create_training_partition(
        sample_dataset,
        "queue",
    )

    assert train_a["source_row_id"].tolist() == (
        train_b["source_row_id"].tolist()
    )

    assert test_a["source_row_id"].tolist() == (
        test_b["source_row_id"].tolist()
    )


def test_invalid_target_is_rejected(sample_dataset):
    with pytest.raises(ValueError):
        create_training_partition(
            sample_dataset,
            "unknown",
        )


def test_candidate_algorithms_are_available():
    candidates = build_candidates()

    assert set(candidates) == {
        "logistic_regression",
        "linear_svm",
        "multinomial_nb",
        "complement_nb",
    }


def test_training_validation_rejects_rare_classes():
    df = pd.DataFrame({
        "text": [f"Ticket {i}" for i in range(10)],
        "queue": ["A"] * 8 + ["B"] * 2,
    })

    with pytest.raises(ValueError, match="stratified CV"):
        validate_training_data(
            df,
            "queue",
            cv_folds=5,
        )


def test_training_validation_rejects_missing_target():
    df = pd.DataFrame({
        "text": ["Ticket 1", "Ticket 2"],
        "queue": ["A", None],
    })

    with pytest.raises(ValueError, match="missing"):
        validate_training_data(
            df,
            "queue",
            cv_folds=2,
        )


def test_compare_target_returns_ranked_results(sample_dataset):
    train_df, _ = create_training_partition(
        sample_dataset,
        "queue",
    )

    results = compare_target(
        train_df,
        "queue",
        cv_folds=3,
    )

    assert len(results) == 4
    assert results.iloc[0]["macro_f1_mean"] >= (
        results.iloc[-1]["macro_f1_mean"]
    )

    assert results["macro_f1_mean"].between(0, 1).all()
    assert results["accuracy_mean"].between(0, 1).all()

    assert results["mean_fit_time_seconds"].ge(0).all()
    assert results["mean_prediction_time_seconds"].ge(0).all()
