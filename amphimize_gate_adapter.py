
"""
Adapter for the actual AmphiMize P4 structural receipt validator.

This tests receipt validation, not complete multi-objective
candidate eligibility.
"""

from src.p4_integrated_gate import (
    verify_structural_validation_receipt,
)


def evaluate(record: dict) -> dict:
    candidate = record.get("candidate")
    receipt = record.get("receipt")

    if not isinstance(candidate, dict):
        return {
            "status": "ERROR",
            "reason_code": "CANDIDATE_RECORD_MISSING",
        }

    # Invoke the production validator directly.
    result = verify_structural_validation_receipt(
        receipt=receipt,
        candidate=candidate,
    )

    passed = result.get("valid") is True

    return {
        # The production candidate-level behavior is abstention
        # when required structural evidence is invalid.
        "status": "PASS" if passed else "ABSTAIN",
        "reason_code": (
            result.get("error_code")
            or "STRUCTURAL_RECEIPT_VERIFIED"
        ),
        "reason": result.get("reason", ""),
        "production_status": result.get("status"),
        "receipt_valid": passed,
    }


