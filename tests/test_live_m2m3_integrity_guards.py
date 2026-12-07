from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from src.mutation_context import (
    STRUCTURAL_RECEIPT_PASS,
    StructuralContext,
    build_mutation_context,
)
from src.p4_live_m2m3_adapter import (
    FittedP62Model,
    LiveM2M3Adapter,
    ModelBundle,
    STRUCTURAL_DESCRIPTORS,
    _training_overlap_status,
    _validate_structural_feature_identity,
    _verify_parent_sequence_structure_mapping,
)


class _Residue:
    _THREE = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU",
        "F": "PHE", "G": "GLY", "H": "HIS", "I": "ILE",
        "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN",
        "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER",
        "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }

    def __init__(self, aa: str, number: int, icode: str = " "):
        self.aa = aa
        self.id = (" ", number, icode)

    def get_resname(self):
        return self._THREE.get(self.aa, "UNK")


class _Chain:
    def __init__(self, residues):
        self._residues = residues

    def get_residues(self):
        return iter(self._residues)


class _Model(dict):
    pass


class _ConstantEstimator:
    def predict(self, _features):
        return [0.25]


def _bundle():
    placeholder = FittedP62Model(
        name="test",
        feature_names=(),
        estimator=_ConstantEstimator(),
        selected_alpha=1.0,
        training_raw_ids=("10", "11"),
        training_components=("IF30_A", "IF30_B"),
        excluded_components=(),
        excluded_raw_ids=(),
    )
    return ModelBundle(
        m2=placeholder,
        m3=placeholder,
        training_sha256="a" * 64,
        training_source_sha256="b" * 64,
        model_implementation_sha256="b" * 64,
        training_record_ids=("10", "11"),
        training_components=("IF30_A", "IF30_B"),
        excluded_components=("IF30_C",),
        fit_id="test",
        pdb_component_index=(
            ("1AAA", ("IF30_A",)),
            ("1BBB", ("IF30_C",)),
            ("1CCC", ("IF30_B", "IF30_C")),
        ),
    )


def test_training_overlap_checks_record_component_and_pdb():
    bundle = _bundle()
    assert _training_overlap_status(bundle, {"raw_id": "10"}) is True
    assert _training_overlap_status(bundle, {"if30_group": "IF30_B"}) is True
    assert _training_overlap_status(bundle, {"pdb_id": "1AAA"}) is True
    assert _training_overlap_status(bundle, {"pdb_id": "1BBB"}) is False
    assert _training_overlap_status(bundle, {"pdb_id": "1CCC"}) is True
    assert _training_overlap_status(bundle, {"pdb_id": "9XYZ"}) is False


def _test_context():
    return build_mutation_context(
        candidate_id="candidate-1",
        run_id="mapping-tests",
        generation=1,
        parent_candidate_id="parent-1",
        parent_sequence="ACDE",
        child_sequence="ACDF",
        operator_name="test-operator",
    )


def _structural_context():
    return StructuralContext(
        status=STRUCTURAL_RECEIPT_PASS,
        pdb_id="1XYZ",
        structure_sha256="c" * 64,
        author_chain="H",
        partner_chain_ids=("V", "W"),
        author_residue_number=14,
        author_insertion_code="",
        structure_mapping_status="STRUCTURE_MAPPING_PASS",
        receipt_verification_status="PASS",
        mapped_wt_aa="E",
    )


def _install_fake_structure(monkeypatch, sequence="GACDEF"):
    residues = [
        _Residue(aa, number)
        for number, aa in enumerate(sequence, start=10)
    ]
    module = SimpleNamespace(
        load_structure=lambda _path: (object(), _Model({"H": _Chain(residues)})),
        residue_one_letter=lambda residue: residue.aa,
    )
    monkeypatch.setitem(
        sys.modules,
        "prototype4.extract_p6_structural_features_v3",
        module,
    )


def test_parent_sequence_maps_exactly_to_author_residue(monkeypatch, tmp_path):
    _install_fake_structure(monkeypatch)
    context = _test_context()
    mapping = _verify_parent_sequence_structure_mapping(
        context,
        structural_context=_structural_context(),
        candidate_identity={"source_structure_path": str(tmp_path / "fixture.cif")},
    )
    assert mapping["sequence_position_zero_based"] == 3
    assert mapping["author_residue_number"] == 14
    assert mapping["mapped_wt_aa"] == "E"


def test_repeated_parent_sequence_mapping_abstains(monkeypatch, tmp_path):
    _install_fake_structure(monkeypatch, sequence="ACDEACDE")
    with pytest.raises(ValueError, match="NOT_UNIQUE"):
        _verify_parent_sequence_structure_mapping(
            _test_context(),
            structural_context=_structural_context(),
            candidate_identity={"source_structure_path": str(tmp_path / "fixture.cif")},
        )


def test_mapping_rejects_wrong_author_residue(monkeypatch, tmp_path):
    _install_fake_structure(monkeypatch)
    structural = StructuralContext(
        status=STRUCTURAL_RECEIPT_PASS,
        pdb_id="1XYZ",
        structure_sha256="c" * 64,
        author_chain="H",
        partner_chain_ids=("V", "W"),
        author_residue_number=15,
        author_insertion_code="",
        structure_mapping_status="STRUCTURE_MAPPING_PASS",
        receipt_verification_status="PASS",
        mapped_wt_aa="E",
    )
    with pytest.raises(ValueError, match="NUMBER_MISMATCH"):
        _verify_parent_sequence_structure_mapping(
            _test_context(),
            structural_context=structural,
            candidate_identity={"source_structure_path": str(tmp_path / "fixture.cif")},
        )


def test_structural_feature_identity_must_match_receipt_and_candidate():
    context = _test_context()
    identity = {
        "pdb_id": "1XYZ",
        "source_structure_sha256": "c" * 64,
    }
    features = {
        "pdb_id": "1XYZ",
        "structure_sha256": "c" * 64,
        "author_chain": "H",
        "author_residue_number": 14,
        "author_insertion_code": "",
        "wt_aa": "E",
        "partner_chain_ids": "V,W",
    }
    result = _validate_structural_feature_identity(
        features,
        structural_context=_structural_context(),
        candidate_identity=identity,
        context=context,
    )
    assert result["author_residue_number"] == 14


def test_structural_feature_wrong_residue_is_rejected():
    features = {
        "pdb_id": "1XYZ",
        "structure_sha256": "c" * 64,
        "author_chain": "H",
        "author_residue_number": 15,
        "author_insertion_code": "",
        "wt_aa": "E",
        "partner_chain_ids": "V,W",
    }
    with pytest.raises(ValueError, match="author_residue_number"):
        _validate_structural_feature_identity(
            features,
            structural_context=_structural_context(),
            candidate_identity={
                "pdb_id": "1XYZ",
                "source_structure_sha256": "c" * 64,
            },
            context=_test_context(),
        )


def test_adapter_requires_all_three_identity_layers_for_m3(monkeypatch, tmp_path):
    _install_fake_structure(monkeypatch)
    import src.p4_live_m2m3_adapter as adapter_module

    monkeypatch.setattr(
        adapter_module,
        "structural_context_from_receipt",
        lambda *_args, **_kwargs: _structural_context(),
    )
    adapter = LiveM2M3Adapter(model_bundle=_bundle())
    context = _test_context()
    identity = {
        "raw_id": "external-1",
        "pdb_id": "1XYZ",
        "source_structure_path": str(tmp_path / "fixture.cif"),
        "source_structure_sha256": "c" * 64,
        "author_chain": "H",
        "author_residue_number": 14,
        "author_insertion_code": "",
        "target_chains": ["H"],
        "partner_chains": ["V", "W"],
    }
    features = {
        **{name: 1.0 for name in STRUCTURAL_DESCRIPTORS},
        "feature_status": "PASS",
        "pdb_id": "1XYZ",
        "structure_sha256": "c" * 64,
        "author_chain": "H",
        "author_residue_number": 14,
        "author_insertion_code": "",
        "wt_aa": "E",
        "partner_chain_ids": "V,W",
    }

    result = adapter.assess(
        context,
        candidate_identity=identity,
        structural_receipt={"fixture": True},
        structural_features=features,
    )
    assert result.m3_status == "M3_PASS"
    assert result.m3_prediction == 0.25
    assert result.structure_descriptor_sha256 is not None

    tampered = dict(features)
    tampered["structure_sha256"] = "d" * 64
    rejected = adapter.assess(
        context,
        candidate_identity=identity,
        structural_receipt={"fixture": True},
        structural_features=tampered,
    )
    assert rejected.m3_status == "M3_ABSTAIN_FEATURE_IDENTITY_MISMATCH"
    assert rejected.m3_prediction is None


def test_excluded_record_id_does_not_override_component_or_pdb_overlap():
    bundle = _bundle()
    model_with_excluded_id = FittedP62Model(
        name="test",
        feature_names=(),
        estimator=_ConstantEstimator(),
        selected_alpha=1.0,
        training_raw_ids=("10", "11"),
        training_components=("IF30_A", "IF30_B"),
        excluded_components=("IF30_C",),
        excluded_raw_ids=("excluded-raw",),
    )
    bundle = ModelBundle(
        m2=model_with_excluded_id,
        m3=model_with_excluded_id,
        training_sha256=bundle.training_sha256,
        training_source_sha256=bundle.training_source_sha256,
        model_implementation_sha256=bundle.model_implementation_sha256,
        training_record_ids=bundle.training_record_ids,
        training_components=bundle.training_components,
        excluded_components=bundle.excluded_components,
        fit_id=bundle.fit_id,
        pdb_component_index=bundle.pdb_component_index,
    )

    # A raw ID known to the excluded component cannot override contradictory
    # candidate metadata that points to a fitted component or fitted PDB.
    assert _training_overlap_status(
        bundle,
        {"raw_id": "excluded-raw", "if30_group": "IF30_A"},
    ) is True
    assert _training_overlap_status(
        bundle,
        {"raw_id": "excluded-raw", "pdb_id": "1AAA"},
    ) is True

    # A coherent identity entirely inside the excluded component remains clear.
    assert _training_overlap_status(
        bundle,
        {"raw_id": "excluded-raw", "if30_group": "IF30_C", "pdb_id": "1BBB"},
    ) is False
