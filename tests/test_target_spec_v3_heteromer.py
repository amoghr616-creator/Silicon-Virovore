from pathlib import Path

import pytest

from src.target_spec import (
    TargetSpec,
    TargetSpecError,
    TargetSubunitSpec,
    sha256_file,
)


def _heteromer(path: Path, **kwargs) -> TargetSpec:
    path.write_text("placeholder structure bytes\n")
    return TargetSpec(
        target_id="HETEROMER_TEST",
        target_sequence=None,
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B", "C"),
        target_subunits=(
            TargetSubunitSpec("alpha", "ACDE", ("A", "C")),
            TargetSubunitSpec("beta", "GHK", ("B",)),
        ),
        **kwargs,
    )


def test_v3_heteromer_has_distinct_sequence_per_chain(tmp_path):
    spec = _heteromer(tmp_path / "heteromer.cif")
    assert spec.is_heteromeric
    assert spec.target_sequence is None
    assert spec.sequence_for_chain("A") == "ACDE"
    assert spec.sequence_for_chain("C") == "ACDE"
    assert spec.sequence_for_chain("B") == "GHK"
    assert spec.subunit_id_for_chain("B") == "beta"


def test_v3_infers_target_chains_from_subunit_partition(tmp_path):
    path = tmp_path / "heteromer.cif"
    path.write_text("placeholder\n")
    spec = TargetSpec(
        target_id="infer-chains",
        target_sequence=None,
        target_subunits=(
            {"subunit_id": "alpha", "sequence": "AC", "chain_ids": ["A"]},
            {"subunit_id": "beta", "sequence": "G", "chain_ids": ["B"]},
        ),
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="predicted",
    )
    assert spec.target_chains == ("A", "B")


def test_v3_heteromer_round_trip_preserves_subunits_and_mappings(tmp_path):
    spec = _heteromer(
        tmp_path / "roundtrip.cif",
        chain_residue_crosswalk={
            "A": {1: {"polymer_seq_id": 1, "author_residue_number": 10, "expected_wt_aa": "A"}},
            "B": {1: {"polymer_seq_id": 1, "author_residue_number": 20, "expected_wt_aa": "G"}},
        },
        binding_regions={"alpha": (1, 3), "beta": (1, 2)},
    )
    restored = TargetSpec.from_dict(spec.to_dict())
    assert restored.is_heteromeric
    assert restored.target_subunits == spec.target_subunits
    assert restored.chain_residue_crosswalk == spec.chain_residue_crosswalk
    assert restored.binding_regions == {"alpha": (1, 3), "beta": (1, 2)}
    assert restored.target_sequence is None


def test_v3_crosswalk_wt_is_checked_against_own_subunit_sequence(tmp_path):
    path = tmp_path / "bad-wt.cif"
    path.write_text("placeholder\n")
    with pytest.raises(TargetSpecError, match="must match the target sequence"):
        _heteromer(
            path,
            chain_residue_crosswalk={
                "B": {1: {"polymer_seq_id": 1, "author_residue_number": 20, "expected_wt_aa": "A"}}
            },
        )


def test_v3_rejects_chain_assigned_to_two_subunits(tmp_path):
    path = tmp_path / "overlap.cif"
    path.write_text("placeholder\n")
    with pytest.raises(TargetSpecError, match="assigned to multiple subunits"):
        TargetSpec(
            target_id="overlap", target_sequence=None,
            target_chains=("A", "B"),
            target_subunits=(
                TargetSubunitSpec("s1", "A", ("A",)),
                TargetSubunitSpec("s2", "G", ("A", "B")),
            ),
            structure_path=path, structure_sha256=sha256_file(path),
            structure_source_method="experimental",
        )


def test_v3_requires_exact_target_chain_partition(tmp_path):
    path = tmp_path / "partition.cif"
    path.write_text("placeholder\n")
    with pytest.raises(TargetSpecError, match="exactly match"):
        TargetSpec(
            target_id="partition", target_sequence=None,
            target_chains=("A", "B", "C"),
            target_subunits=(TargetSubunitSpec("s1", "A", ("A",)),),
            structure_path=path, structure_sha256=sha256_file(path),
            structure_source_method="experimental",
        )


def test_v3_forbids_global_legacy_crosswalk_for_heteromer(tmp_path):
    path = tmp_path / "legacy-map.cif"
    path.write_text("placeholder\n")
    with pytest.raises(TargetSpecError, match="legacy residue_crosswalk is only valid"):
        _heteromer(path, residue_crosswalk={1: ("A", 1, "", "A")})


def test_v3_requires_per_subunit_binding_regions_for_heteromer(tmp_path):
    path = tmp_path / "region.cif"
    path.write_text("placeholder\n")
    with pytest.raises(TargetSpecError, match="binding_region is ambiguous"):
        _heteromer(path, binding_region=(1, 2))


def test_v3_rejects_binding_region_outside_subunit(tmp_path):
    path = tmp_path / "region-range.cif"
    path.write_text("placeholder\n")
    with pytest.raises(TargetSpecError, match="must fit"):
        _heteromer(path, binding_regions={"beta": (1, 4)})


def test_v3_homomeric_subunits_keep_single_sequence_compatibility(tmp_path):
    path = tmp_path / "homomer.cif"
    path.write_text("placeholder\n")
    spec = TargetSpec(
        target_id="homomer-v3",
        target_sequence=None,
        target_chains=("A", "B"),
        target_subunits=(
            TargetSubunitSpec("copy1", "ACD", ("A",)),
            TargetSubunitSpec("copy2", "ACD", ("B",)),
        ),
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
    )
    assert not spec.is_heteromeric
    assert spec.target_sequence == "ACD"
    assert spec.sequence_for_chain("B") == "ACD"


def test_v2_spec_dict_without_v3_fields_still_loads():
    legacy = {
        "target_id": "legacy-v2",
        "target_sequence": "ACD",
        "target_chains": ["A", "B"],
        "partner_chains": [],
        "residue_crosswalk": {},
        "chain_residue_crosswalk": {},
        "binding_region": [1, 2],
        "structural_constraints": {},
    }
    restored = TargetSpec.from_dict(legacy)
    assert restored.target_sequence == "ACD"
    assert restored.target_subunits == ()
    assert restored.sequence_for_chain("A") == "ACD"


def test_v3_subunit_sequence_hash_is_deterministic_and_serialized(tmp_path):
    spec = _heteromer(tmp_path / "hash.cif")
    by_id = {subunit.subunit_id: subunit for subunit in spec.target_subunits}
    assert len(by_id["alpha"].sequence_sha256) == 64
    payload = spec.to_dict()
    assert payload["schema_version"] == 3
    assert payload["target_subunits"][0]["sequence_sha256"] == by_id["alpha"].sequence_sha256
    restored = TargetSpec.from_dict(payload)
    assert restored.target_subunits == spec.target_subunits


def test_v3_rejects_tampered_subunit_sequence_hash(tmp_path):
    path = tmp_path / "tampered-sequence-hash.cif"
    path.write_text("placeholder\n")
    with pytest.raises(TargetSpecError, match="does not match its sequence"):
        TargetSpec(
            target_id="bad-subunit-hash",
            target_sequence=None,
            target_chains=("A", "B"),
            target_subunits=(
                {"subunit_id": "alpha", "sequence": "AC", "sequence_sha256": "0" * 64, "chain_ids": ["A"]},
                {"subunit_id": "beta", "sequence": "G", "chain_ids": ["B"]},
            ),
            structure_path=path,
            structure_sha256=sha256_file(path),
            structure_source_method="experimental",
        )


def test_v3_rejects_string_chain_ids_in_subunit_mapping(tmp_path):
    path = tmp_path / "string-chain-ids.cif"
    path.write_text("placeholder\n")
    with pytest.raises(TargetSpecError, match="tuple/list of chain identifiers"):
        TargetSpec(
            target_id="bad-chain-ids",
            target_sequence=None,
            target_subunits=(
                {"subunit_id": "alpha", "sequence": "AC", "chain_ids": "AB"},
            ),
            structure_path=path,
            structure_sha256=sha256_file(path),
            structure_source_method="experimental",
        )


def test_v3_heteromer_can_omit_legacy_target_sequence_field():
    spec = TargetSpec(
        target_id="heteromer-without-legacy-sequence",
        target_subunits=(
            TargetSubunitSpec("alpha", "ACD", ("A",)),
            TargetSubunitSpec("beta", "GH", ("B",)),
        ),
    )
    assert spec.target_sequence is None
    assert spec.target_chains == ("A", "B")
