import copy
import json
import sys
from pathlib import Path

# Add the repository root to the import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.p4_integrated_gate import (
    structural_receipt_sha256,
    verify_structural_validation_receipt,
)

BUNDLE_PATH = (
    PROJECT_ROOT
    / "results/phase6/real_heteromer_1a3n_targetspec_v3/"
    / "1a3n_stage1_evidence_bundle_TEST_ONLY.json"
)


def candidate_from_receipt(receipt):
    return {
        "raw_id": receipt["raw_id"],
        "pdb_id": receipt["pdb_id"],
        "source_structure_path": receipt["source_structure_path"],
        "author_chain": receipt["author_chain"],
        "author_residue_number": receipt["author_residue_number"],
        "author_insertion_code": receipt["author_insertion_code"],
        "wt_aa": receipt["wt_aa"],
        "target_chains": list(receipt["target_chains"]),
        "partner_chains": list(receipt["partner_chains"]),
    }


def resign(receipt):
    receipt["receipt_sha256"] = structural_receipt_sha256(receipt)


def run_case(name, receipt, candidate, expected_valid, expected_code=None):
    result = verify_structural_validation_receipt(
        receipt=receipt,
        candidate=candidate,
    )

    passed = result["valid"] is expected_valid

    if expected_code is not None:
        passed = passed and result["error_code"] == expected_code

    print(json.dumps({
        "case": name,
        "test_passed": passed,
        "validator_valid": result["valid"],
        "error_code": result.get("error_code"),
        "reason": result.get("reason"),
    }))

    if not passed:
        raise AssertionError(
            f"{name}: unexpected production validator result"
        )


def main():
    if not BUNDLE_PATH.is_file():
        raise FileNotFoundError(BUNDLE_PATH)

    bundle = json.loads(BUNDLE_PATH.read_text())
    if bundle.get("test_only") is not True:
        raise ValueError("Expected explicitly TEST_ONLY fixture")

    original = bundle["structural_receipt"]
    original_candidate = candidate_from_receipt(original)

    print("FIXTURE: TEST_ONLY")
    print("PDB:", original["pdb_id"])
    print("Receipt:", original["receipt_sha256"])

    # 1. Untouched valid control.
    run_case(
        "valid_control",
        copy.deepcopy(original),
        copy.deepcopy(original_candidate),
        True,
    )

    # 2. Candidate raw-ID mismatch.
    candidate = copy.deepcopy(original_candidate)
    candidate["raw_id"] = "INTENTIONALLY_WRONG_RAW_ID"

    run_case(
        "candidate_identity_mismatch",
        copy.deepcopy(original),
        candidate,
        False,
        "CANDIDATE_RECEIPT_IDENTITY_MISMATCH",
    )

    # 3. Candidate chain mismatch.
    candidate = copy.deepcopy(original_candidate)
    candidate["author_chain"] = "INTENTIONALLY_WRONG_CHAIN"

    run_case(
        "candidate_chain_mismatch",
        copy.deepcopy(original),
        candidate,
        False,
        "CANDIDATE_RECEIPT_IDENTITY_MISMATCH",
    )

    # 4. Receipt references a nonexistent chain.
    receipt = copy.deepcopy(original)
    candidate = copy.deepcopy(original_candidate)

    old_chain = receipt["author_chain"]
    wrong_chain = "ZZ_TEST_MISSING"

    if old_chain in receipt["target_chains"]:
        index = receipt["target_chains"].index(old_chain)
        receipt["target_chains"][index] = wrong_chain
    elif old_chain in receipt["partner_chains"]:
        index = receipt["partner_chains"].index(old_chain)
        receipt["partner_chains"][index] = wrong_chain
    else:
        raise ValueError("Original author chain is not in either partition")

    receipt["author_chain"] = wrong_chain
    receipt["canonical_split"] = (
        f'target:{",".join(receipt["target_chains"])}'
        f'|partner:{",".join(receipt["partner_chains"])}'
    )
    resign(receipt)

    candidate = candidate_from_receipt(receipt)

    run_case(
        "nonexistent_receipt_chain",
        receipt,
        candidate,
        False,
        "DECLARED_CHAIN_MISSING",
    )

    # 5. Receipt and candidate agree on an incorrect WT.
    receipt = copy.deepcopy(original)
    candidate = copy.deepcopy(original_candidate)

    replacement = next(
        aa for aa in "ACDEFGHIKLMNPQRSTVWY"
        if aa != receipt["wt_aa"]
    )

    receipt["wt_aa"] = replacement
    resign(receipt)
    candidate["wt_aa"] = replacement

    run_case(
        "wrong_wild_type",
        receipt,
        candidate,
        False,
        "WT_RESIDUE_MISMATCH",
    )

    # 6. Receipt and candidate agree on a nonexistent residue.
    receipt = copy.deepcopy(original)
    candidate = copy.deepcopy(original_candidate)

    wrong_position = 999999
    receipt["author_residue_number"] = wrong_position
    resign(receipt)
    candidate["author_residue_number"] = wrong_position

    run_case(
        "wrong_residue_number",
        receipt,
        candidate,
        False,
        "AUTHOR_RESIDUE_MISSING",
    )

    # 7. Validly re-signed receipt with a false source hash.
    receipt = copy.deepcopy(original)
    candidate = copy.deepcopy(original_candidate)

    receipt["source_structure_sha256"] = "0" * 64
    resign(receipt)

    run_case(
        "stale_structure_hash",
        receipt,
        candidate,
        False,
        "STRUCTURE_HASH_MISMATCH",
    )

    # 8. Tampered receipt digest.
    receipt = copy.deepcopy(original)
    candidate = copy.deepcopy(original_candidate)

    receipt["receipt_sha256"] = "0" * 64

    run_case(
        "invalid_receipt_digest",
        receipt,
        candidate,
        False,
        "STRUCTURAL_RECEIPT_DIGEST_MISMATCH",
    )

    print("\nALL PILOT ASSERTIONS PASSED")
    print("Important: this is one TEST_ONLY structure, not a benchmark.")
    print(
        "Missing-atom completeness remains an untested validation "
        "requirement."
    )


if __name__ == "__main__":
    main()
