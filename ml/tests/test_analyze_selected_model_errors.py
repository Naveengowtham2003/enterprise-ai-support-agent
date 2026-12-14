
import pandas as pd
import pytest

from ml.src import analyze_selected_model_errors as analysis


@pytest.fixture
def source_data():
    return pd.DataFrame(
        {
            "source_row_id": [101, 102, 103, 104],
            "text": [
                "Cannot access company VPN",
                "Application crashes during startup",
                "Request for product configuration help",
                "Multiple services are unavailable",
            ],
            "queue": [
                "IT Support",
                "Technical Support",
                "Product Support",
                "Service Outages and Maintenance",
            ],
            "priority": ["high", "medium", "low", "high"],
        }
    )


@pytest.fixture
def prediction_data():
    return pd.DataFrame(
        {
            "source_row_id": [101, 102, 103, 104],
            "actual": [
                "IT Support",
                "Technical Support",
                "Product Support",
                "Service Outages and Maintenance",
            ],
            "predicted": [
                "Technical Support",
                "Technical Support",
                "Technical Support",
                "IT Support",
            ],
            "correct": [False, True, False, False],
        }
    )


def test_build_error_dataset_returns_only_incorrect_predictions(
    source_data, prediction_data
):
    errors = analysis.build_error_dataset(
    source_data,
    prediction_data,
    target="queue",
)

    assert len(errors) == 3
    assert errors["source_row_id"].tolist() == [101, 103, 104]
    assert errors["correct"].eq(False).all()


def test_build_error_dataset_preserves_source_text(
    source_data, prediction_data
):
    errors = analysis.build_error_dataset(
    source_data,
    prediction_data,
    target="queue",
)

    assert "text" in errors.columns
    assert errors.loc[
        errors["source_row_id"] == 101, "text"
    ].iloc[0] == "Cannot access company VPN"


def test_build_error_dataset_rejects_unknown_source_ids(
    source_data, prediction_data
):
    prediction_data.loc[0, "source_row_id"] = 999

    with pytest.raises((ValueError, KeyError)):
        analysis.build_error_dataset(
    source_data,
    prediction_data,
    target="queue",
)


def test_build_error_dataset_rejects_duplicate_prediction_ids(
    source_data, prediction_data
):
    duplicate = prediction_data.iloc[[0]]
    prediction_data = pd.concat(
        [prediction_data, duplicate],
        ignore_index=True,
    )

    with pytest.raises((ValueError, AssertionError)):
        analysis.build_error_dataset(
    source_data,
    prediction_data,
    target="queue",
)


def test_build_error_dataset_rejects_inconsistent_actual_labels(
    source_data, prediction_data
):
    prediction_data.loc[0, "actual"] = "Product Support"

    with pytest.raises((ValueError, AssertionError)):
        analysis.build_error_dataset(
    source_data,
    prediction_data,
    target="queue",
)


def test_build_error_dataset_rejects_incorrect_correctness_flag(
    source_data, prediction_data
):
    prediction_data.loc[0, "correct"] = True

    with pytest.raises((ValueError, AssertionError)):
        analysis.build_error_dataset(
    source_data,
    prediction_data,
    target="queue",
)


def test_summarize_confusion_pairs_counts_errors_correctly(
    source_data, prediction_data
):
    errors = analysis.build_error_dataset(
    source_data,
    prediction_data,
    target="queue",
)
    summary = analysis.summarize_confusion_pairs(errors)

    assert not summary.empty
    assert {"actual", "predicted"}.issubset(summary.columns)

    total_errors = summary["error_count"].sum()
    assert total_errors == 3


def test_summarize_confusion_pairs_orders_largest_group_first(
    source_data, prediction_data
):
    errors = analysis.build_error_dataset(
    source_data,
    prediction_data,
    target="queue",
)
    summary = analysis.summarize_confusion_pairs(errors)

    assert summary["error_count"].tolist() == sorted(
        summary["error_count"].tolist(),
        reverse=True,
    )


def test_create_review_sample_respects_per_pair_limit(
    source_data, prediction_data
):
    errors = analysis.build_error_dataset(
    source_data,
    prediction_data,
    target="queue",
)

    sample = analysis.create_review_sample(
        errors,
        sample_size=1,
    )

    assert len(sample) <= len(errors)
    assert sample.groupby(
        ["actual", "predicted"]
    ).size().max() <= 1


def test_create_review_sample_is_reproducible(
    source_data, prediction_data
):
    errors = analysis.build_error_dataset(
    source_data,
    prediction_data,
    target="queue",
)

    first = analysis.create_review_sample(errors, sample_size=1)
    second = analysis.create_review_sample(errors, sample_size=1)

    pd.testing.assert_frame_equal(first, second)


def test_create_review_sample_rejects_invalid_sample_size(
    source_data, prediction_data
):
    errors = analysis.build_error_dataset(
    source_data,
    prediction_data,
    target="queue",
)

    with pytest.raises((ValueError, TypeError)):
        analysis.create_review_sample(errors, sample_size=0)
