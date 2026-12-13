
import pandas as pd
import pytest
from ml.src.automated_label_audit import print_summary
from ml.src.automated_label_audit import (
    apply_routing_rules,
    generate_recommendation,
    predict_queue,
    audit_ticket_dataset,
)


def test_security_incident_rule():
    result = apply_routing_rules(
        "Unauthorized access attempts detected on medical records."
    )

    assert result["rule_queue"] == "IT Support"
    assert result["rule_status"] == "single_queue_match"


def test_service_outage_rule():
    result = apply_routing_rules(
        "The service outage affected multiple applications."
    )

    assert result["rule_queue"] == (
        "Service Outages and Maintenance"
    )


def test_product_guidance_rule():
    result = apply_routing_rules(
        "Please provide a tutorial and user guide."
    )

    assert result["rule_queue"] == "Product Support"


def test_no_rule_match():
    result = apply_routing_rules(
        "I need assistance with an unusual issue."
    )

    assert result["rule_status"] == "no_match"
    assert result["rule_queue"] == ""


def test_conflicting_rules_require_review():
    rule = {
        "rule_queue": "",
        "rule_status": "conflicting_rules",
    }

    model = {"model_queue": "IT Support"}

    result = generate_recommendation(rule, model)

    assert result["review_required"] is True
    assert result["candidate_queue"] == ""
    assert result["candidate_source"] == "none"


def test_model_only_is_not_verified():
    rule = {
        "rule_queue": "",
        "rule_status": "no_match",
    }

    model = {"model_queue": "Product Support"}

    result = generate_recommendation(rule, model)

    assert result["candidate_queue"] == "Product Support"
    assert result["candidate_source"] == "model_only"
    assert result["review_required"] is True


def test_rule_model_agreement_requires_validation():
    rule = {
        "rule_queue": "IT Support",
        "rule_status": "single_queue_match",
    }

    model = {"model_queue": "IT Support"}

    result = generate_recommendation(rule, model)

    assert result["candidate_queue"] == "IT Support"
    assert result["candidate_source"] == "rule_and_model"
    assert result["review_required"] is True


def test_rule_model_disagreement_has_no_winner():
    rule = {
        "rule_queue": "IT Support",
        "rule_status": "single_queue_match",
    }

    model = {"model_queue": "Technical Support"}

    result = generate_recommendation(rule, model)

    assert result["candidate_queue"] == ""
    assert result["candidate_source"] == "none"
    assert result["review_required"] is True


def test_audit_does_not_modify_input_dataset():
    class FakeModel:
        classes_ = [
            "IT Support",
            "Product Support",
        ]

        def predict_proba(self, texts):
            return [[0.8, 0.2] for _ in texts]

    df = pd.DataFrame([
        {
            "source_row_id": 1,
            "text": "Unauthorized access detected.",
            "original_label": "Technical Support",
            "approval_status": "pending",
        }
    ])

    original = df.copy(deep=True)

    audit_ticket_dataset(df, FakeModel())

    pd.testing.assert_frame_equal(df, original)


def test_summary_reports_rule_model_disagreements(capsys):
    results = pd.DataFrame({
        "recommendation_status": [
            "rule_model_disagreement_requires_human_review",
            "rule_model_disagreement_requires_human_review",
            "model_only_candidate_requires_review",
            "rule_model_agreement_requires_validation",
        ],
        "rule_queue": [
            "",
            "IT Support",
            "",
            "Product Support",
        ],
        "model_queue": [
            "IT Support",
            "Technical Support",
            "Product Support",
            "Product Support",
        ],
    })

    print_summary(results)

    captured = capsys.readouterr()

    assert "Rule/model disagreements: 2" in captured.out
    assert "Total tickets analysed: 4" in captured.out

