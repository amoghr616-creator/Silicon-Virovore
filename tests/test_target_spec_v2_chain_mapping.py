from pathlib import Path

import pytest

from src.target_spec import TargetSpec, TargetSpecError, sha256_file


def _spec(tmp_path: Path, **kwargs) -> TargetSpec:
    structure = tmp_path / "placeholder.cif"
    structure.write_text("data_placeholder\n")
    return TargetSpec(
        target_id="CHAIN_MAP_TEST",
        target_sequence="KPA",
        structure_path=structure,
        structure_sha256=sha256_file(structure),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        **kwargs,
    )


def test_v2_accepts_chain_specific_polymer_mapping_without_author_number(tmp_path):
    spec = _spec(
        tmp_path,
        chain_residue_crosswalk={
            "A": {
                1: {
                    "polymer_seq_id": 1,
                    "author_residue_number": None,
                    "insertion_code": ".",
                    "expected_wt_aa": "K",
                    "label_chain_id": "LA",
                }
            }
        },
    )
    entry = spec.chain_residue_crosswalk["A"][1]
    assert entry.polymer_seq_id == 1
    assert entry.author_residue_number is None
    assert entry.insertion_code == ""
    assert entry.expected_wt_aa == "K"
    assert entry.label_chain_id == "LA"


def test_v2_round_trip_preserves_both_chain_copies(tmp_path):
    spec = _spec(
        tmp_path,
        chain_residue_crosswalk={
            "A": {1: {"polymer_seq_id": 1, "author_residue_number": None, "expected_wt_aa": "K", "label_chain_id": "LA"}},
            "B": {1: {"polymer_seq_id": 1, "author_residue_number": 144, "expected_wt_aa": "K", "label_chain_id": "LB"}},
        },
    )
    restored = TargetSpec.from_dict(spec.to_dict())
    assert restored.chain_residue_crosswalk == spec.chain_residue_crosswalk
    assert restored.residue_crosswalk == {}


def test_v2_rejects_mapping_for_non_target_chain(tmp_path):
    with pytest.raises(TargetSpecError, match="non-target chain"):
        _spec(
            tmp_path,
            chain_residue_crosswalk={
                "C": {1: {"polymer_seq_id": 1, "expected_wt_aa": "K"}}
            },
        )


def test_v2_rejects_wrong_wild_type(tmp_path):
    with pytest.raises(TargetSpecError, match="match the target sequence"):
        _spec(
            tmp_path,
            chain_residue_crosswalk={
                "A": {1: {"polymer_seq_id": 1, "expected_wt_aa": "A"}}
            },
        )


def test_v2_rejects_mapping_without_any_coordinate_key(tmp_path):
    with pytest.raises(TargetSpecError, match="needs polymer_seq_id or author_residue_number"):
        _spec(
            tmp_path,
            chain_residue_crosswalk={
                "A": {1: {"expected_wt_aa": "K"}}
            },
        )


def test_v2_rejects_legacy_chain_mapping_conflict(tmp_path):
    with pytest.raises(TargetSpecError, match="crosswalks conflict"):
        _spec(
            tmp_path,
            residue_crosswalk={1: ("A", 144, "", "K")},
            chain_residue_crosswalk={
                "A": {1: {"polymer_seq_id": 1, "author_residue_number": 145, "expected_wt_aa": "K"}}
            },
        )


def test_v2_allows_negative_author_residue_number(tmp_path):
    spec = _spec(
        tmp_path,
        chain_residue_crosswalk={
            "A": {1: {"polymer_seq_id": 1, "author_residue_number": -3, "expected_wt_aa": "K"}}
        },
    )
    assert spec.chain_residue_crosswalk["A"][1].author_residue_number == -3
