
import pandas as pd

from ml.src.validate_dataset import validate_dataset


def create_valid_dataset(path):
    df = pd.DataFrame(
        [
            {
                "ticket_id": "TCK-001",
                "title": "VPN connection failure",
                "description": (
                    "The VPN disconnects whenever I connect "
                    "to the corporate network."
                ),
                "category": "network_connectivity",
                "priority": "high",
                "created_at": "2026-12-10T09:30:00Z",
            },
            {
                "ticket_id": "TCK-002",
                "title": "Unable to reset password",
                "description": (
                    "The password reset link is not working "
                    "for my account."
                ),
                "category": "account_access",
                "priority": "medium",
                "created_at": "2026-12-11T10:00:00Z",
            },
        ]
    )

    df.to_csv(path, index=False)


def test_valid_dataset_passes(tmp_path):
    path = tmp_path / "tickets.csv"
    create_valid_dataset(path)

    df, errors = validate_dataset(path)

    assert len(df) == 2
    assert errors == []


def test_duplicate_ticket_ids_are_rejected(tmp_path):
    path = tmp_path / "tickets.csv"
    create_valid_dataset(path)

    df = pd.read_csv(path, dtype=str)
    df.loc[1, "ticket_id"] = "TCK-001"
    df.to_csv(path, index=False)

    _, errors = validate_dataset(path)

    assert any("Duplicate ticket IDs" in error for error in errors)


def test_invalid_category_is_rejected(tmp_path):
    path = tmp_path / "tickets.csv"
    create_valid_dataset(path)

    df = pd.read_csv(path, dtype=str)
    df.loc[0, "category"] = "general_problem"
    df.to_csv(path, index=False)

    _, errors = validate_dataset(path)

    assert any("Invalid category labels" in error for error in errors)


def test_invalid_priority_is_rejected(tmp_path):
    path = tmp_path / "tickets.csv"
    create_valid_dataset(path)

    df = pd.read_csv(path, dtype=str)
    df.loc[0, "priority"] = "urgent"
    df.to_csv(path, index=False)

    _, errors = validate_dataset(path)

    assert any("Invalid priority labels" in error for error in errors)


def test_missing_required_column_is_rejected(tmp_path):
    path = tmp_path / "tickets.csv"

    pd.DataFrame(
        [{"ticket_id": "TCK-001", "title": "VPN connection failure"}]
    ).to_csv(path, index=False)

    _, errors = validate_dataset(path)

    assert any("Missing required columns" in error for error in errors)
