import copy
import hashlib
from pathlib import Path

import pytest

from src.p4_integrated_gate import (
    STRUCTURAL_RECEIPT_SCHEMA_VERSION,
    adjudicate_candidate,
    index_evidence,
    make_structural_validation_receipt,
    structural_receipt_sha256,
    verify_structural_validation_receipt,
)


ROOT = Path(__file__).resolve().parents[1]
STRUCTURE = ROOT / "prototype4" / "data" / "structures" / "mmcif" / "1bj1.cif"
SEQUENCE = "ACDEFGHIKLMNPQRSTVWYAC"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt_for(path=STRUCTURE, **overrides):
    source_hash = overrides.get("source_structure_sha256")
    if source_hash is None:
        source_hash = file_hash(path)
    value = make_structural_validation_receipt(
        raw_id="gate-test-1",
        pdb_id="1BJ1",
        source_structure_path=path,
        source_structure_sha256=source_hash,
        target_chains=["H", "L"],
        partner_chains=["V", "W"],
        author_chain="H",
        author_residue_number=31,
        author_insertion_code="",
        wt_aa="N",
        validation_timestamp_utc="2026-11-27T00:00:00Z",
    )
    value.update(overrides)
    if "target_chains" in overrides or "partner_chains" in overrides:
        value["canonical_split"] = (
            f"target:{','.join(value['target_chains'])}"
            f"|partner:{','.join(value['partner_chains'])}"
        )
    value["receipt_sha256"] = structural_receipt_sha256(value)
    return value


def candidate_for(receipt, **overrides):
    value = {
        "candidate_id": "gate-test-candidate",
        "sequence": SEQUENCE,
        "require_structural_receipt": True,
        "raw_id": receipt["raw_id"],
        "pdb_id": receipt["pdb_id"],
        "source_structure_path": receipt["source_structure_path"],
        "source_structure_sha256": receipt["source_structure_sha256"],
        "author_chain": receipt["author_chain"],
        "author_residue_number": receipt["author_residue_number"],
        "author_insertion_code": receipt["author_insertion_code"],
        "wt": receipt["wt_aa"],
        "target_chains": list(receipt["target_chains"]),
        "partner_chains": list(receipt["partner_chains"]),
    }
    value.update(overrides)
    return value


def evidence(receipt, candidate=None):
    candidate = candidate or candidate_for(receipt)
    target = {
        "sequence": SEQUENCE,
        "structural_validation_receipt": receipt,
        "p4_target_evidence": {
            "status": "success",
            "target_structure_id": "9SYA",
            "target_geometry_score_mean": 1.0,
            "hotspot_distances_A_mean": {"Arg203": 4.0, "Arg205": 5.0},
            "target_chain_assignment_valid": True,
        },
    }
    reliability = {
        "sequence": SEQUENCE,
        "feature_dimension": 410,
        "uncertainty": 0.25,
        "calibration_status": "calibrated",
        "applicability_domain_status": "in_domain",
        "validation_split_unit": "family",
    }
    epistasis = {
        "sequence": SEQUENCE,
        "predicted_delta_epsilon": -0.35,
        "epistasis_model_sha256": "a" * 64,
        "validation_family_count": 19,
        "validation_status": "family_held_out_validated",
    }
    result = adjudicate_candidate(
        candidate,
        index_evidence([target]),
        index_evidence([reliability]),
        index_evidence([epistasis]),
    )
    return result


def test_canonical_receipt_generation_and_schema():
    receipt = receipt_for()
    assert receipt["receipt_schema_version"] == STRUCTURAL_RECEIPT_SCHEMA_VERSION
    assert receipt["receipt_sha256"] == structural_receipt_sha256(receipt)
    assert verify_structural_validation_receipt(receipt, candidate_for(receipt))["valid"]


def test_receipt_hashing_is_deterministic():
    first = receipt_for()
    second = receipt_for()
    assert structural_receipt_sha256(first) == structural_receipt_sha256(second)
    assert first["receipt_sha256"] == second["receipt_sha256"]


def test_altered_receipt_digest_is_rejected():
    receipt = receipt_for()
    receipt["wt_aa"] = "A"
    result = verify_structural_validation_receipt(receipt, candidate_for(receipt))
    assert result["error_code"] == "STRUCTURAL_RECEIPT_DIGEST_MISMATCH"


def test_altered_structure_hash_is_rejected_even_with_recomputed_digest():
    receipt = receipt_for(source_structure_sha256="0" * 64)
    result = verify_structural_validation_receipt(receipt, candidate_for(receipt))
    assert result["error_code"] == "STRUCTURE_HASH_MISMATCH"


def test_missing_structure_file_is_rejected(tmp_path):
    path = tmp_path / "missing.cif"
    receipt = receipt_for(path=path, source_structure_sha256="0" * 64)
    result = verify_structural_validation_receipt(receipt, candidate_for(receipt))
    assert result["error_code"] == "STRUCTURE_FILE_MISSING"


def test_corrupted_structure_is_rejected(tmp_path):
    path = tmp_path / "corrupt.cif"
    path.write_text("not an mmCIF structure\n", encoding="utf-8")
    receipt = receipt_for(path=path)
    result = verify_structural_validation_receipt(receipt, candidate_for(receipt))
    assert result["error_code"] == "STRUCTURE_PARSE_FAILED"


@pytest.mark.parametrize(
    ("target", "partner", "error"),
    [
        (["H", "V"], ["V", "W"], "STRUCTURAL_PARTITION_OVERLAP"),
        (["H", "H"], ["V", "W"], "STRUCTURAL_PARTITION_DUPLICATE_CHAIN"),
        (["H", "L"], ["V", "X"], "DECLARED_CHAIN_MISSING"),
        (["H", "L"], ["H", "V"], "STRUCTURAL_PARTITION_OVERLAP"),
        (["L"], ["V", "W"], "MUTATION_CHAIN_NOT_EXACTLY_ONE_GROUP"),
    ],
)
def test_partition_validation(target, partner, error):
    receipt = receipt_for(target_chains=target, partner_chains=partner)
    result = verify_structural_validation_receipt(receipt, candidate_for(receipt))
    assert result["error_code"] == error


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("author_residue_number", 999, "AUTHOR_RESIDUE_MISSING"),
        ("author_insertion_code", "A", "AUTHOR_RESIDUE_MISSING"),
        ("wt_aa", "A", "WT_RESIDUE_MISMATCH"),
    ],
)
def test_author_residue_validation(field, value, error):
    receipt = receipt_for(**{field: value})
    result = verify_structural_validation_receipt(receipt, candidate_for(receipt))
    assert result["error_code"] == error


def test_candidate_receipt_identity_mismatch_is_rejected():
    receipt = receipt_for()
    result = verify_structural_validation_receipt(
        receipt,
        candidate_for(receipt, raw_id="different-candidate"),
    )
    assert result["error_code"] == "CANDIDATE_RECEIPT_IDENTITY_MISMATCH"


def test_valid_receipt_and_valid_evidence_are_accepted():
    receipt = receipt_for()
    result = evidence(receipt)
    assert result["decision"] == "ELIGIBLE_FOR_MULTI_OBJECTIVE_REVIEW"
    assert result["target_optimization"]["receipt_status"] == "PASS"
    assert result["scalar_fitness_generated"] is False


def test_invalid_receipt_prevents_adaptive_update():
    receipt = receipt_for()
    receipt["source_structure_sha256"] = "0" * 64
    result = evidence(receipt)
    assert result["decision"] == "ABSTAIN"
    assert result["target_optimization"]["error_code"] == "STRUCTURAL_RECEIPT_DIGEST_MISMATCH"
    assert result["scalar_fitness_generated"] is False


def test_valid_receipt_for_another_candidate_is_rejected():
    receipt = receipt_for()
    result = evidence(receipt, candidate_for(receipt, raw_id="other-raw-id"))
    assert result["decision"] == "ABSTAIN"
    assert result["target_optimization"]["error_code"] == "CANDIDATE_RECEIPT_IDENTITY_MISMATCH"


def test_recomputed_digest_cannot_conceal_inconsistent_structure_metadata():
    receipt = receipt_for(target_chains=["V", "W"], partner_chains=["H", "L"])
    result = evidence(
        receipt,
        candidate_for(
            receipt,
            target_chains=["H", "L"],
            partner_chains=["V", "W"],
        ),
    )
    assert result["decision"] == "ABSTAIN"
    assert result["target_optimization"]["error_code"] == "CANDIDATE_RECEIPT_PARTITION_MISMATCH"

