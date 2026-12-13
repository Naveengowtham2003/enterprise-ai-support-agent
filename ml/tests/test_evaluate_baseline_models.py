
import numpy as np
import pandas as pd
import pytest

from ml.src.evaluate_baseline_models import (
    calculate_dataset_fingerprint,
    evaluate_target,
    load_dataset,
    recreate_test_split,
)


@pytest.fixture
def sample_dataset():
    return pd.DataFrame({
        "source_row_id": range(1, 21),
        "text": [
            f"Example ticket description number {i}"
            for i in range(20)
        ],
        "queue": [
            "Technical Support",
            "Product Support",
        ] * 10,
        "priority": [
            "high",
            "medium",
            "low",
            "high",
        ] * 5,
    })


class FakeModel:
    classes_ = np.array([
        "Product Support",
        "Technical Support",
    ])

    def predict(self, texts):
        return [
            "Technical Support"
            if "number" in text
            else "Product Support"
            for text in texts
        ]


def test_dataset_fingerprint_is_reproducible(sample_dataset):
    first = calculate_dataset_fingerprint(sample_dataset)
    second = calculate_dataset_fingerprint(sample_dataset.copy())

    assert first == second
    assert len(first) == 64


def test_dataset_fingerprint_changes_when_data_changes(sample_dataset):
    original = calculate_dataset_fingerprint(sample_dataset)

    modified = sample_dataset.copy()
    modified.loc[0, "text"] = "Changed description"

    updated = calculate_dataset_fingerprint(modified)

    assert original != updated


def test_recreated_split_has_no_overlap(sample_dataset):
    train_df, test_df = recreate_test_split(
        sample_dataset,
        "queue",
    )

    train_ids = set(train_df["source_row_id"])
    test_ids = set(test_df["source_row_id"])

    assert train_ids.isdisjoint(test_ids)
    assert len(train_df) + len(test_df) == len(sample_dataset)


def test_recreated_split_is_reproducible(sample_dataset):
    train_a, test_a = recreate_test_split(
        sample_dataset,
        "queue",
    )

    train_b, test_b = recreate_test_split(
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
        recreate_test_split(sample_dataset, "unknown")


def test_evaluation_returns_expected_metrics(sample_dataset):
    metrics, predictions, confusion = evaluate_target(
        sample_dataset,
        "queue",
        FakeModel(),
    )

    assert metrics["target"] == "queue"
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1
    assert 0 <= metrics["weighted_f1"] <= 1

    assert len(predictions) == 4
    assert "correct" in predictions.columns

    assert confusion.shape == (2, 2)


def test_evaluation_preserves_source_ids(sample_dataset):
    _, predictions, _ = evaluate_target(
        sample_dataset,
        "queue",
        FakeModel(),
    )

    expected_train, expected_test = recreate_test_split(
        sample_dataset,
        "queue",
    )

    assert set(predictions["source_row_id"]) == set(
        expected_test["source_row_id"]
    )


def test_load_dataset_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "tickets.csv"

    df = pd.DataFrame({
        "source_row_id": [1, 1],
        "text": ["First ticket", "Second ticket"],
        "queue": ["IT Support", "IT Support"],
        "priority": ["high", "low"],
    })

    df.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_dataset(path)


def test_load_dataset_rejects_missing_columns(tmp_path):
    path = tmp_path / "tickets.csv"

    pd.DataFrame({
        "source_row_id": [1],
        "text": ["Example ticket"],
    }).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_dataset(path)
