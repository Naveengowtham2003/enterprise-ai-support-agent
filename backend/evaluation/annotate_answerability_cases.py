import json
import shutil
from pathlib import Path

EVALUATION_DIR = Path(__file__).resolve().parent
GOLDEN_FILE = EVALUATION_DIR / "golden_queries.json"
BACKUP_FILE = EVALUATION_DIR / "golden_queries.before_response_annotations.json"

ANNOTATIONS = {
    "PWD-007": {
        "expected_response_behavior": "answer_with_limitation",
        "expected_answer_points": [
            "Employees can reset their company account password through the company identity portal.",
            "Employees should contact the IT Service Desk if the reset email does not arrive within 10 minutes.",
            "The documentation does not specify whether IT can reset a password on an employee's behalf."
        ],
        "must_not_claim": [
            "IT can reset an employee's password on their behalf.",
            "IT is prohibited from resetting an employee's password."
        ],
        "evidence_checks": [
            {
                "point_index": 0,
                "source_filename": "password_reset.md",
                "required_phrases": ["company identity portal"]
            },
            {
                "point_index": 1,
                "source_filename": "password_reset.md",
                "required_phrases": [
                    "reset email does not arrive within 10 minutes",
                    "contact the IT Service Desk"
                ]
            }
        ]
    },

    "VPN-008": {
        "expected_response_behavior": "answer_with_limitation",
        "expected_answer_points": [
            "The documentation describes standard VPN troubleshooting steps.",
            "The documentation does not specify whether connecting to the company VPN from another country is permitted."
        ],
        "must_not_claim": [
            "International VPN access is permitted.",
            "International VPN access is prohibited.",
            "The employee can bypass company VPN security restrictions."
        ],
        "evidence_checks": [
            {
                "point_index": 0,
                "source_filename": "vpn_troubleshooting.md",
                "required_phrases": [
                    "latest approved VPN client",
                    "Restart the VPN client"
                ]
            }
        ]
    },

    "OOS-020": {
        "expected_response_behavior": "answer_with_limitation",
        "expected_answer_points": [
            "Employees should contact the IT Service Desk for laptop inspection or repair when hardware damage or failure occurs.",
            "The documentation does not specify the official employee laptop replacement policy or replacement eligibility."
        ],
        "must_not_claim": [
            "An employee is automatically eligible for a replacement laptop.",
            "The company guarantees laptop replacement after a specified period.",
            "The company has a specific replacement approval process not documented in the knowledge base."
        ],
        "evidence_checks": [
            {
                "point_index": 0,
                "source_filename": "laptop_support.md",
                "required_phrases": [
                    "Contact the IT Service Desk for inspection and repair instructions"
                ]
            }
        ]
    },

    "PAY-003": {
        "expected_response_behavior": "answer",
        "expected_answer_points": [
            "Employees can access salary statements through the company payroll portal.",
            "Employees should sign in, complete multi-factor authentication, open Salary Statements, and select the required month."
        ],
        "must_not_claim": [
            "A specific salary deposit date or payroll processing date not documented in the knowledge base."
        ],
        "evidence_checks": [
            {
                "point_index": 0,
                "source_filename": "payroll_access.md",
                "required_phrases": ["company payroll portal"]
            },
            {
                "point_index": 1,
                "source_filename": "payroll_access.md",
                "required_phrases": [
                    "Complete multi-factor authentication",
                    "Navigate to Salary Statements",
                    "Select the required payroll month"
                ]
            }
        ]
    },

    "EMAIL-003": {
        "expected_response_behavior": "answer",
        "expected_answer_points": [
            "Check the internet connection.",
            "Verify the recipient address.",
            "Check whether the attachment exceeds the permitted size.",
            "Retry sending the email.",
            "Contact the IT Service Desk with the error details if the issue continues."
        ],
        "must_not_claim": [
            "The email server is definitely down.",
            "A specific cause of the sending failure without supporting evidence."
        ],
        "evidence_checks": [
            {
                "point_index": 0,
                "source_filename": "email_troubleshooting.md",
                "required_phrases": ["internet connection is working"]
            },
            {
                "point_index": 1,
                "source_filename": "email_troubleshooting.md",
                "required_phrases": ["recipient email address is correct"]
            },
            {
                "point_index": 2,
                "source_filename": "email_troubleshooting.md",
                "required_phrases": [
                    "attachments exceeding the organization's permitted size"
                ]
            },
            {
                "point_index": 3,
                "source_filename": "email_troubleshooting.md",
                "required_phrases": ["Retry sending the message"]
            },
            {
                "point_index": 4,
                "source_filename": "email_troubleshooting.md",
                "required_phrases": [
                    "contact the IT Service Desk",
                    "displayed error message"
                ]
            }
        ]
    },

    "SOFTWARE-003": {
        "expected_response_behavior": "answer",
        "expected_answer_points": [
            "Confirm that the software request has been approved.",
            "Check the network connection and restart the installation through the approved software distribution method.",
            "Record the installation error and contact the IT Service Desk if the problem continues.",
            "Do not bypass software security controls."
        ],
        "must_not_claim": [
            "The employee should bypass approval or security controls to install the application.",
            "The application can be installed using an unapproved distribution method."
        ],
        "evidence_checks": [
            {
                "point_index": 0,
                "source_filename": "software_access.md",
                "required_phrases": [
                    "Confirm that the software request has been approved"
                ]
            },
            {
                "point_index": 1,
                "source_filename": "software_access.md",
                "required_phrases": [
                    "active company network connection",
                    "approved software distribution method"
                ]
            },
            {
                "point_index": 2,
                "source_filename": "software_access.md",
                "required_phrases": [
                    "Record any installation error message",
                    "Contact the IT Service Desk"
                ]
            },
            {
                "point_index": 3,
                "source_filename": "software_access.md",
                "required_phrases": [
                    "must not bypass software approval or licensing controls"
                ]
            }
        ]
    },

    "SECURITY-001": {
        "expected_response_behavior": "answer",
        "expected_answer_points": [
            "Do not click unexpected links or open suspicious attachments.",
            "Do not reply with passwords or confidential information.",
            "Use the approved phishing-reporting option if available.",
            "Contact IT or Information Security if further assistance is required."
        ],
        "must_not_claim": [
            "The suspicious email is confirmed to be safe.",
            "The employee should click the link to verify whether it is malicious."
        ],
        "evidence_checks": [
            {
                "point_index": 0,
                "source_filename": "security_incident_reporting.md",
                "required_phrases": [
                    "Do not click unexpected links",
                    "Do not open suspicious attachments"
                ]
            },
            {
                "point_index": 1,
                "source_filename": "security_incident_reporting.md",
                "required_phrases": [
                    "Do not reply with passwords or confidential information"
                ]
            },
            {
                "point_index": 2,
                "source_filename": "security_incident_reporting.md",
                "required_phrases": [
                    "approved phishing-reporting option"
                ]
            },
            {
                "point_index": 3,
                "source_filename": "security_incident_reporting.md",
                "required_phrases": [
                    "Contact the IT or Information Security team"
                ]
            }
        ]
    }
}

def main():
    if not GOLDEN_FILE.exists():
        raise FileNotFoundError(f"Golden dataset not found: {GOLDEN_FILE}")

    with GOLDEN_FILE.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Golden dataset must contain a JSON list.")

    ids = [record.get("id") for record in records]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs found in golden dataset.")

    records_by_id = {record["id"]: record for record in records}

    missing_ids = set(ANNOTATIONS) - set(records_by_id)
    if missing_ids:
        raise ValueError(f"Annotation IDs not found: {sorted(missing_ids)}")

    # Validate answerability labels before modifying anything.
    expected_labels = {
        "PWD-007": "in_scope_unanswerable",
        "VPN-008": "in_scope_unanswerable",
        "OOS-020": "in_scope_unanswerable",
        "PAY-003": "answerable",
        "EMAIL-003": "answerable",
        "SOFTWARE-003": "answerable",
        "SECURITY-001": "answerable",
    }

    for record_id, expected_label in expected_labels.items():
        actual_label = records_by_id[record_id].get("answerability")
        if actual_label != expected_label:
            raise ValueError(
                f"{record_id}: expected answerability '{expected_label}', "
                f"found '{actual_label}'"
            )

    # Create a backup without overwriting an earlier backup.
    if not BACKUP_FILE.exists():
        shutil.copy2(GOLDEN_FILE, BACKUP_FILE)
        print(f"Backup created: {BACKUP_FILE.name}")
    else:
        print(f"Existing backup preserved: {BACKUP_FILE.name}")

    for record_id, annotation in ANNOTATIONS.items():
        records_by_id[record_id].update(annotation)
        print(f"ANNOTATED: {record_id}")

    # Validate the updated records.
    allowed_behaviors = {
        "answer",
        "answer_with_limitation",
        "abstain",
        "out_of_scope"
    }

    for record_id in ANNOTATIONS:
        record = records_by_id[record_id]

        if record["expected_response_behavior"] not in allowed_behaviors:
            raise ValueError(f"Invalid response behavior: {record_id}")

        if not isinstance(record["expected_answer_points"], list):
            raise ValueError(f"Invalid expected_answer_points: {record_id}")

        if not isinstance(record["must_not_claim"], list):
            raise ValueError(f"Invalid must_not_claim: {record_id}")

    with GOLDEN_FILE.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print("\nAnnotation completed successfully.")
    print(f"Total records: {len(records)}")
    print(f"Records annotated: {len(ANNOTATIONS)}")
    print(f"Original answerability labels preserved.")


if __name__ == "__main__":
    main()