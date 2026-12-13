
import pandas as pd
import pytest

from ml.src.preprocess_dataset import (
    SELECTED_QUEUES,
    normalize_text,
    preprocess_dataset,
)


def test_normalize_text():
    assert normalize_text("  VPN   connection\nfailed  ") == (
        "VPN connection failed"
    )


def test_normalize_text_handles_missing_values():
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""


def test_preprocessed_dataset_has_expected_columns():
    df = preprocess_dataset()

    expected_columns = {
        "source_row_id",
        "text",
        "queue",
        "priority",
        "type",
        "language",
    }

    assert set(df.columns) == expected_columns


def test_preprocessed_dataset_contains_only_english():
    df = preprocess_dataset()

    assert (df["language"] == "en").all()


def test_preprocessed_dataset_contains_only_selected_queues():
    df = preprocess_dataset()

    assert set(df["queue"].unique()).issubset(SELECTED_QUEUES)


def test_preprocessed_dataset_has_no_missing_required_values():
    df = preprocess_dataset()

    assert not df[["text", "queue", "priority"]].isna().any().any()
    assert df["text"].str.strip().ne("").all()


def test_preprocessed_dataset_has_valid_priority_labels():
    df = preprocess_dataset()

    assert set(df["priority"].unique()).issubset(
        {"low", "medium", "high"}
    )


def test_preprocessed_dataset_preserves_source_row_ids():
    df = preprocess_dataset()

    assert df["source_row_id"].is_unique
    assert df["source_row_id"].ge(0).all()
