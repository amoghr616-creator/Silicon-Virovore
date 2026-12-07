from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from src.target_spec import TargetSpec, TargetSpecError, sha256_file
from tests.fixtures.target_spec_fixtures import (
    VEGFA_1BJ1_ENTITY3_SEQUENCE,
    make_1bj1_fixture,
    make_9sya_fixture,
)


SEQ = "ACDEFGHIKLMNPQRSTVWY"


def make_spec(**overrides):
    values = {
        "target_id": "example-target",
        "target_sequence": SEQ,
        "target_chains": ("A",),
        "partner_chains": ("B",),
    }
    values.update(overrides)
    return TargetSpec(**values)


def test_sequence_is_normalized_to_uppercase_and_whitespace_removed():
    spec = make_spec(target_sequence="acdef ghik\n lMNPQRSTVWY")
    assert spec.target_sequence == SEQ


def test_target_id_is_trimmed():
    assert make_spec(target_id="  target-x ").target_id == "target-x"


@pytest.mark.parametrize("sequence", ["", "ACDX", "ACDB", "ACD*", "ACDU", "ACDO"])
def test_rejects_empty_or_noncanonical_sequence(sequence):
    with pytest.raises(TargetSpecError):
        make_spec(target_sequence=sequence)


def test_requires_target_chain():
    with pytest.raises(TargetSpecError, match="at least one"):
        make_spec(target_chains=())


def test_rejects_target_partner_chain_overlap():
    with pytest.raises(TargetSpecError, match="disjoint"):
        make_spec(target_chains=("A", "B"), partner_chains=("B", "C"))


def test_rejects_duplicate_or_blank_chain_identifiers():
    with pytest.raises(TargetSpecError, match="duplicate"):
        make_spec(target_chains=("A", "A"))
    with pytest.raises(TargetSpecError, match="blank"):
        make_spec(target_chains=("A", " "))


def test_crosswalk_uses_one_based_sequence_index_and_matches_wt():
    spec = make_spec(
        structure_path=Path("example.cif"),
        structure_sha256="a" * 64,
        structure_source_method="experimental",
        residue_crosswalk={1: ("A", 10, "", "A"), 20: ("A", 99, "B", "Y")},
    )
    assert spec.residue_crosswalk[1] == ("A", 10, "", "A")
    assert spec.residue_crosswalk[20] == ("A", 99, "B", "Y")


def test_normalizes_unknown_insertion_code_tokens_to_empty():
    spec = make_spec(
        structure_path=Path("example.cif"),
        structure_sha256="a" * 64,
        structure_source_method="experimental",
        residue_crosswalk={1: ("A", 10, "?", "A")},
    )
    assert spec.residue_crosswalk[1][2] == ""


def test_rejects_crosswalk_out_of_range_or_wrong_chain():
    with pytest.raises(TargetSpecError, match="outside"):
        make_spec(
            structure_path=Path("x.cif"), structure_sha256="a" * 64,
            structure_source_method="experimental",
            residue_crosswalk={21: ("A", 1, "", "A")},
        )
    with pytest.raises(TargetSpecError, match="not a target chain"):
        make_spec(
            structure_path=Path("x.cif"), structure_sha256="a" * 64,
            structure_source_method="experimental",
            residue_crosswalk={1: ("B", 1, "", "A")},
        )


def test_rejects_non_integer_crosswalk_keys_and_duplicate_coordinates():
    with pytest.raises(TargetSpecError, match="integer 1-based"):
        make_spec(residue_crosswalk={"1": ("A", 1, "", "A")})
    with pytest.raises(TargetSpecError, match="same author coordinate"):
        make_spec(
            structure_path=Path("x.cif"), structure_sha256="a" * 64,
            structure_source_method="experimental",
            residue_crosswalk={1: ("A", 10, "", "A"), 2: ("A", 10, "", "C")},
        )


def test_rejects_crosswalk_wild_type_mismatch():
    with pytest.raises(TargetSpecError, match="WT mismatch"):
        make_spec(
            structure_path=Path("x.cif"), structure_sha256="a" * 64,
            structure_source_method="experimental",
            residue_crosswalk={1: ("A", 10, "", "C")},
        )


@pytest.mark.parametrize("method", ["experimental", "predicted", "docked", "refined"])
def test_accepts_supported_structure_source_methods(method):
    spec = make_spec(
        structure_path=Path("x.cif"), structure_sha256="A" * 64,
        structure_source_method=method,
    )
    assert spec.structure_source_method == method
    assert spec.structure_sha256 == "a" * 64


def test_structure_provenance_fields_are_all_or_none():
    with pytest.raises(TargetSpecError, match="supplied together"):
        make_spec(structure_sha256="a" * 64)
    with pytest.raises(TargetSpecError, match="supplied together"):
        make_spec(structure_path=Path("x.cif"))
    with pytest.raises(TargetSpecError, match="one of"):
        make_spec(
            structure_path=Path("x.cif"), structure_sha256="a" * 64,
            structure_source_method="unknown",
        )


def test_structure_hash_verification(tmp_path):
    path = tmp_path / "structure.cif"
    path.write_text("data_test\n")
    digest = sha256_file(path)
    spec = make_spec(
        structure_path=path, structure_sha256=digest,
        structure_source_method="experimental",
    )
    assert spec.verify_structure_file() == digest


def test_structure_hash_mismatch_fails_closed(tmp_path):
    path = tmp_path / "structure.cif"
    path.write_text("data_test\n")
    spec = make_spec(
        structure_path=path, structure_sha256="0" * 64,
        structure_source_method="experimental",
    )
    with pytest.raises(TargetSpecError, match="SHA-256 mismatch"):
        spec.verify_structure_file()


def test_sequence_only_spec_cannot_claim_a_structure_method_or_crosswalk():
    spec = make_spec()
    assert spec.structure_path is None
    assert spec.structure_sha256 is None
    assert spec.structure_source_method is None
    with pytest.raises(TargetSpecError, match="without a structure file"):
        make_spec(residue_crosswalk={1: ("A", 1, "", "A")})


def test_binding_region_is_inclusive_one_based_and_bounded():
    assert make_spec(binding_region=(1, 20)).binding_region == (1, 20)
    for region in ((0, 2), (4, 3), (1, 21), (1,), (True, 2)):
        with pytest.raises(TargetSpecError):
            make_spec(binding_region=region)


def test_structural_constraints_must_be_json_compatible_and_have_named_keys():
    assert make_spec(structural_constraints={"ph": 7.0}).structural_constraints == {"ph": 7.0}
    with pytest.raises(TargetSpecError, match="JSON-serializable"):
        make_spec(structural_constraints={"bad": object()})
    with pytest.raises(TargetSpecError, match="nonblank strings"):
        make_spec(structural_constraints={"": 1})


def test_round_trip_serialization_revalidates_fields():
    spec = make_spec(
        structure_path=Path("x.cif"), structure_sha256="b" * 64,
        structure_source_method="predicted",
        residue_crosswalk={1: ("A", 101, "A", "A")},
        binding_region=(1, 5),
        structural_constraints={"model": 2},
    )
    restored = TargetSpec.from_dict(spec.to_dict())
    assert restored == spec


def test_rejects_invalid_from_dict_crosswalk_key():
    payload = make_spec().to_dict()
    payload["residue_crosswalk"] = {"01": ["A", 1, "", "A"]}
    payload["structure_path"] = "x.cif"
    payload["structure_sha256"] = "a" * 64
    payload["structure_source_method"] = "experimental"
    with pytest.raises(TargetSpecError, match="canonical integer"):
        TargetSpec.from_dict(payload)


def test_1bj1_builtin_fixture_uses_deposited_vegf_entity_sequence_and_author_chains():
    spec = make_1bj1_fixture()
    assert len(VEGFA_1BJ1_ENTITY3_SEQUENCE) == 102
    assert spec.target_sequence == VEGFA_1BJ1_ENTITY3_SEQUENCE
    assert spec.target_chains == ("V", "W")
    assert set(spec.partner_chains) == {"H", "L", "J", "K"}
    assert spec.structure_path is None  # No local coordinate file was supplied to this fixture.
    assert not spec.residue_crosswalk  # Do not invent author residue mappings.


def test_9sya_fixture_builds_from_real_style_audit_outputs_and_checks_hash(tmp_path):
    structure = tmp_path / "9sya.cif"
    structure.write_text("data_9SYA\n")
    digest = sha256_file(structure)
    audit_path = tmp_path / "audit.json"
    audit = {
        "entry_id": "9SYA",
        "audit_version": "1.0",
        "input_sha256": digest,
        "protein_sequences_by_auth_and_label_chain": {
            "A:A": "MARRKACDEFGHIKLMNPQRSTVWY",
            "B:B": "MARRKACDEFGHIKLMNPQRSTVWY",
        },
        "paper_reported_site_audit": [
            {"auth_chain": "A", "label_seq_id": 3, "coordinate_residue_present": True},
            {"auth_chain": "A", "label_seq_id": 4, "coordinate_residue_present": True},
        ],
    }
    audit_path.write_text(json.dumps(audit))
    crosswalk_path = tmp_path / "crosswalk.csv"
    with crosswalk_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "auth_chain", "label_seq_id", "auth_seq_id", "insertion_code", "aa", "coordinate_residue_present"
        ])
        writer.writeheader()
        writer.writerow({"auth_chain": "A", "label_seq_id": 3, "auth_seq_id": 203,
                         "insertion_code": "", "aa": "R", "coordinate_residue_present": "true"})
        writer.writerow({"auth_chain": "A", "label_seq_id": 4, "auth_seq_id": 205,
                         "insertion_code": "", "aa": "R", "coordinate_residue_present": "true"})
    spec = make_9sya_fixture(
        audit_json_path=audit_path,
        crosswalk_csv_path=crosswalk_path,
        structure_path=structure,
    )
    assert spec.target_id == "9SYA"
    assert spec.target_chains == ("A", "B")
    assert spec.partner_chains == ()
    assert spec.binding_region == (3, 4)
    assert spec.residue_crosswalk[3] == ("A", 203, "", "R")
    assert spec.residue_crosswalk[4] == ("A", 205, "", "R")
    assert spec.verify_structure_file() == digest


def test_9sya_fixture_rejects_sequence_disagreement_between_homodimer_chains(tmp_path):
    structure = tmp_path / "9sya.cif"
    structure.write_text("data_9SYA\n")
    digest = sha256_file(structure)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps({
        "entry_id": "9SYA", "input_sha256": digest,
        "protein_sequences_by_auth_and_label_chain": {"A:A": "AAAA", "B:B": "AAAT"},
    }))
    crosswalk_path = tmp_path / "crosswalk.csv"
    crosswalk_path.write_text("auth_chain,label_seq_id,auth_seq_id,insertion_code,aa,coordinate_residue_present\n")
    with pytest.raises(ValueError, match="identical sequences"):
        make_9sya_fixture(
            audit_json_path=audit_path,
            crosswalk_csv_path=crosswalk_path,
            structure_path=structure,
        )


def test_core_module_contains_no_target_specific_biology_or_identifiers():
    core_path = Path(__file__).parents[1] / "src" / "target_spec.py"
    text = core_path.read_text().lower()
    forbidden = ("herv-k", "9sya", "1bj1", "arg203", "arg205", "vegf")
    assert not [token for token in forbidden if token in text]
