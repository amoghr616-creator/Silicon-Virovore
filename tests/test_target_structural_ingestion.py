from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.p4_integrated_gate import make_structural_validation_receipt
from src.target_spec import TargetSpec, sha256_file
from src.target_structural_ingestion import (
    extract_target_mutation_features,
    inspect_target_structure,
    resolve_target_residue,
    verify_target_mutation_receipt,
)


def write_two_chain_pdb(path: Path, *, target_resname: str = "ALA") -> Path:
    """Tiny deterministic two-chain coordinate fixture for parser/gate tests."""
    atoms = [
        # Target chain A, author residue 1: alanine by default.
        ("N", target_resname, "A", 1, 0.000, 0.000, 0.000, "N"),
        ("CA", target_resname, "A", 1, 1.450, 0.000, 0.000, "C"),
        ("C", target_resname, "A", 1, 2.000, 1.400, 0.000, "C"),
        ("O", target_resname, "A", 1, 1.400, 2.400, 0.000, "O"),
        ("CB", target_resname, "A", 1, 1.950, -0.800, 1.200, "C"),
        # Partner chain B, author residue 1: glycine.
        ("N", "GLY", "B", 1, 3.200, -0.200, 0.200, "N"),
        ("CA", "GLY", "B", 1, 4.400, 0.500, 0.300, "C"),
        ("C", "GLY", "B", 1, 5.500, -0.300, 0.500, "C"),
        ("O", "GLY", "B", 1, 6.500, 0.200, 0.600, "O"),
    ]
    lines = []
    for serial, (name, resname, chain, resnum, x, y, z, element) in enumerate(atoms, 1):
        lines.append(
            f"ATOM  {serial:5d} {name:<4s} {resname:>3s} {chain}{resnum:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{20.00:6.2f}          {element:>2s}  "
        )
    lines.extend(["TER", "END"])
    path.write_text("\n".join(lines) + "\n")
    return path


def make_spec(path: Path, *, partner=True, crosswalk=True) -> TargetSpec:
    digest = sha256_file(path)
    return TargetSpec(
        target_id="TEST_TARGET",
        target_sequence="A",
        structure_path=path,
        structure_sha256=digest,
        structure_source_method="experimental",
        target_chains=("A",),
        partner_chains=("B",) if partner else (),
        residue_crosswalk={1: ("A", 1, "", "A")} if crosswalk else {},
    )


def make_candidate_and_receipt(spec: TargetSpec):
    record = {
        "raw_id": "candidate-001:mutation-001",
        "pdb_id": "TEST",
        "source_structure_path": str(spec.structure_path.resolve()),
        "structure_sha256": spec.structure_sha256,
        "source_structure_sha256": spec.structure_sha256,
        "target_chains": list(spec.target_chains),
        "partner_chains": list(spec.partner_chains),
        "author_chain": "A",
        "author_residue_number": 1,
        "author_insertion_code": "",
        "wt_aa": "A",
        "mut_aa": "V",
    }
    receipt = make_structural_validation_receipt(
        raw_id=record["raw_id"],
        pdb_id=record["pdb_id"],
        source_structure_path=spec.structure_path,
        source_structure_sha256=spec.structure_sha256,
        target_chains=list(spec.target_chains),
        partner_chains=list(spec.partner_chains),
        author_chain="A",
        author_residue_number=1,
        author_insertion_code="",
        wt_aa="A",
        validation_timestamp_utc="2026-11-28T00:00:00Z",
    )
    return record, receipt


def test_sequence_only_target_abstains_from_structure(tmp_path):
    spec = TargetSpec(
        target_id="sequence-only",
        target_sequence="ACDE",
        target_chains=("A",),
        partner_chains=(),
    )
    result = inspect_target_structure(spec)
    assert result.status == "SEQUENCE_ONLY"
    assert result.observed_sha256 is None


def test_hash_verified_target_structure_and_crosswalk_pass(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb")
    spec = make_spec(path)
    result = inspect_target_structure(spec)
    assert result.status == "STRUCTURE_VALIDATION_PASS"
    assert result.available_chains == ("A", "B")
    assert result.verified_crosswalk_entries == 1
    assert result.partner_context_available is True


def test_changed_structure_bytes_fail_hash_check(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb")
    spec = make_spec(path)
    path.write_text(path.read_text() + "REMARK TAMPERED\n")
    result = inspect_target_structure(spec)
    assert result.status == "STRUCTURE_HASH_OR_FILE_FAIL"


def test_declared_missing_partner_chain_fails(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb")
    spec = TargetSpec(
        target_id="missing-partner",
        target_sequence="A",
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A",),
        partner_chains=("Z",),
        residue_crosswalk={1: ("A", 1, "", "A")},
    )
    result = inspect_target_structure(spec)
    assert result.status == "STRUCTURE_MAPPING_FAIL"
    assert result.missing_partner_chains == ("Z",)


def test_unmapped_sequence_position_is_explicitly_pending(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb")
    spec = make_spec(path, crosswalk=False)
    result = inspect_target_structure(spec)
    assert result.status == "STRUCTURE_CHAINS_PASS_MAPPING_PENDING"
    resolution = resolve_target_residue(spec, 1)
    assert resolution.status == "MAPPING_NOT_PROVIDED"


def test_crosswalk_is_checked_against_actual_coordinate_wt(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb", target_resname="GLY")
    spec = TargetSpec(
        target_id="wrong-wt",
        target_sequence="A",
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A",),
        partner_chains=("B",),
        residue_crosswalk={1: ("A", 1, "", "A")},
    )
    result = inspect_target_structure(spec)
    assert result.status == "STRUCTURE_MAPPING_FAIL"
    assert "WT_RESIDUE_MISMATCH" in (result.reason or "")


def test_existing_stage1_receipt_verifier_is_used_and_passes(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb")
    spec = make_spec(path)
    record, receipt = make_candidate_and_receipt(spec)
    result = verify_target_mutation_receipt(
        spec, receipt=receipt, candidate_record=record, sequence_position_1based=1
    )
    assert result["valid"] is True
    assert result["status"] == "PASS"


def test_tampered_receipt_abstains(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb")
    spec = make_spec(path)
    record, receipt = make_candidate_and_receipt(spec)
    receipt["author_residue_number"] = 2
    result = verify_target_mutation_receipt(
        spec, receipt=receipt, candidate_record=record, sequence_position_1based=1
    )
    assert result["valid"] is False
    assert result["status"] == "FAIL"


def test_candidate_chain_partition_mismatch_abstains(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb")
    spec = make_spec(path)
    record, receipt = make_candidate_and_receipt(spec)
    record["partner_chains"] = ["A"]
    result = verify_target_mutation_receipt(
        spec, receipt=receipt, candidate_record=record, sequence_position_1based=1
    )
    assert result["valid"] is False
    assert result["error_code"].startswith("TARGETSPEC_CANDIDATE_MISMATCH")


def test_missing_receipt_abstains_before_descriptor_extraction(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb")
    spec = make_spec(path)
    record, _ = make_candidate_and_receipt(spec)
    result = extract_target_mutation_features(
        spec, sequence_position_1based=1, receipt=None, candidate_record=record
    )
    assert result.status == "M3_ABSTAIN_INVALID_RECEIPT"
    assert result.descriptors is None


def test_valid_receipt_produces_p6_structural_descriptors(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb")
    spec = make_spec(path)
    record, receipt = make_candidate_and_receipt(spec)
    result = extract_target_mutation_features(
        spec, sequence_position_1based=1, receipt=receipt, candidate_record=record
    )
    assert result.status == "STRUCTURAL_FEATURES_PASS"
    assert result.receipt_status == "PASS"
    assert result.descriptor_sha256 is not None
    assert result.descriptors is not None
    required = {
        "relative_sasa_isolated",
        "relative_sasa_complex",
        "min_partner_heavy_atom_distance_A",
        "heavy_atom_contact_pairs_4_5A",
        "partner_residue_contacts_4_5A",
        "polar_NO_atom_pairs_3_5A",
        "min_polar_NO_distance_A",
    }
    assert required.issubset(result.descriptors)


def test_target_only_homodimer_reference_does_not_claim_peptide_interface(tmp_path):
    path = write_two_chain_pdb(tmp_path / "homodimer.pdb")
    spec = make_spec(path, partner=False)
    inspection = inspect_target_structure(spec)
    assert inspection.status == "STRUCTURE_VALIDATION_PASS"
    result = extract_target_mutation_features(
        spec,
        sequence_position_1based=1,
        receipt=None,
        candidate_record=None,
    )
    assert result.status == "M3_ABSTAIN_NO_PARTNER_CHAINS"
    assert result.descriptors is None


def test_candidate_missing_required_stage1_identity_abstains(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb")
    spec = make_spec(path)
    _, receipt = make_candidate_and_receipt(spec)
    result = verify_target_mutation_receipt(
        spec,
        receipt=receipt,
        candidate_record={"raw_id": "only-id"},
        sequence_position_1based=1,
    )
    assert result["valid"] is False
    assert result["status"] == "ABSTAIN"


def test_sequence_level_wt_mismatch_is_rejected(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complex.pdb")
    spec = make_spec(path)
    result = resolve_target_residue(spec, 1, expected_wt_aa="G")
    assert result.status == "WT_SEQUENCE_MISMATCH"


def test_pdb_inspection_reports_complete_target_residue_inventory(tmp_path):
    path = write_two_chain_pdb(tmp_path / "complete_target.pdb")
    spec = make_spec(path)
    result = inspect_target_structure(spec)
    audit = next(
        item for item in result.chain_residue_audits
        if item.chain_id == "A" and item.sequence_position_1based == 1
    )
    assert audit.coordinate_status == "COMPLETE"
    assert set(audit.observed_atom_names) == {"N", "CA", "C", "O", "CB"}


def test_m3_abstains_when_mutation_site_has_partial_side_chain(tmp_path):
    path = write_two_chain_pdb(tmp_path / "partial_lysine.pdb", target_resname="LYS")
    spec = TargetSpec(
        target_id="PARTIAL_LYSINE_TEST",
        target_sequence="K",
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A",),
        partner_chains=("B",),
        residue_crosswalk={1: ("A", 1, "", "K")},
    )
    record = {
        "raw_id": "partial-lys:mutation-001",
        "pdb_id": "PARTIAL",
        "source_structure_path": str(path.resolve()),
        "structure_sha256": spec.structure_sha256,
        "source_structure_sha256": spec.structure_sha256,
        "target_chains": ["A"],
        "partner_chains": ["B"],
        "author_chain": "A",
        "author_residue_number": 1,
        "author_insertion_code": "",
        "wt_aa": "K",
        "mut_aa": "V",
    }
    receipt = make_structural_validation_receipt(
        raw_id=record["raw_id"],
        pdb_id=record["pdb_id"],
        source_structure_path=path,
        source_structure_sha256=spec.structure_sha256,
        target_chains=["A"],
        partner_chains=["B"],
        author_chain="A",
        author_residue_number=1,
        author_insertion_code="",
        wt_aa="K",
        validation_timestamp_utc="2026-11-28T00:00:00Z",
    )
    result = extract_target_mutation_features(
        spec,
        sequence_position_1based=1,
        receipt=receipt,
        candidate_record=record,
    )
    assert result.status == "M3_ABSTAIN_INCOMPLETE_TARGET_RESIDUE"
    assert result.receipt_status == "PASS"
    assert result.descriptors is None
    assert "heavy atoms are absent" in result.reason


def test_chain_specific_resolution_requires_chain_when_multiple_copies_are_mapped(tmp_path):
    path = tmp_path / "placeholder.pdb"
    path.write_text("placeholder\n")
    spec = TargetSpec(
        target_id="HOMOMER_AMBIGUITY",
        target_sequence="K",
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        partner_chains=(),
        chain_residue_crosswalk={
            "A": {1: {"polymer_seq_id": 1, "author_residue_number": 10, "expected_wt_aa": "K"}},
            "B": {1: {"polymer_seq_id": 1, "author_residue_number": 20, "expected_wt_aa": "K"}},
        },
    )
    result = resolve_target_residue(spec, 1)
    assert result.status == "AMBIGUOUS_CHAIN_MAPPING"


def test_chain_specific_resolution_does_not_invent_missing_author_number(tmp_path):
    path = tmp_path / "placeholder.pdb"
    path.write_text("placeholder\n")
    spec = TargetSpec(
        target_id="NO_AUTHOR_NUMBER",
        target_sequence="K",
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A",),
        partner_chains=(),
        chain_residue_crosswalk={
            "A": {1: {"polymer_seq_id": 1, "author_residue_number": None, "expected_wt_aa": "K"}},
        },
    )
    result = resolve_target_residue(spec, 1, chain_id="A")
    assert result.status == "AUTHOR_RESIDUE_UNAVAILABLE"
    assert result.author_residue_number is None
