from pathlib import Path

from tests.test_target_structural_ingestion import write_two_chain_pdb
from src.target_spec import TargetSpec, TargetSubunitSpec, sha256_file
from src.target_structural_ingestion import (
    inspect_target_structure,
    resolve_target_residue,
)


def make_heteromer(path: Path) -> TargetSpec:
    write_two_chain_pdb(path)
    return TargetSpec(
        target_id="PDB_HETEROMER_TEST",
        target_sequence=None,
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        partner_chains=(),
        target_subunits=(
            TargetSubunitSpec("alpha", "A", ("A",)),
            TargetSubunitSpec("beta", "G", ("B",)),
        ),
        chain_residue_crosswalk={
            "A": {1: {"author_residue_number": 1, "expected_wt_aa": "A"}},
            "B": {1: {"author_residue_number": 1, "expected_wt_aa": "G"}},
        },
    )


def test_v3_inspection_validates_pdb_chain_mappings_per_subunit(tmp_path):
    spec = make_heteromer(tmp_path / "heteromer.pdb")
    result = inspect_target_structure(spec)
    assert result.status == "STRUCTURE_VALIDATION_CHAIN_CROSSWALK_PASS"
    assert result.target_sequence_match_chains == ()  # PDB has no authoritative SEQRES in this fixture.
    assert result.target_sequence_unresolved_chains == ("A", "B")
    assert result.chain_crosswalk_entries == 2
    assert result.verified_chain_crosswalk_entries == 2
    audits = {(x.chain_id, x.expected_wt_aa): x for x in result.chain_residue_audits}
    assert audits[("A", "A")].subunit_id == "alpha"
    assert audits[("B", "G")].subunit_id == "beta"
    assert audits[("B", "G")].coordinate_status == "COMPLETE"


def test_v3_mutation_resolution_requires_chain_for_heteromer(tmp_path):
    spec = make_heteromer(tmp_path / "heteromer-resolution.pdb")
    result = resolve_target_residue(spec, 1)
    assert result.status == "CHAIN_REQUIRED_FOR_HETEROMER"


def test_v3_mutation_resolution_uses_selected_subunit_sequence(tmp_path):
    spec = make_heteromer(tmp_path / "heteromer-chain.pdb")
    alpha = resolve_target_residue(spec, 1, chain_id="A", expected_wt_aa="A")
    beta = resolve_target_residue(spec, 1, chain_id="B", expected_wt_aa="G")
    assert alpha.status == "MAPPING_PASS"
    assert alpha.observed_wt_aa == "A"
    assert beta.status == "MAPPING_PASS"
    assert beta.observed_wt_aa == "G"


def test_v3_mutation_resolution_rejects_wt_from_other_subunit(tmp_path):
    spec = make_heteromer(tmp_path / "heteromer-wt.pdb")
    result = resolve_target_residue(spec, 1, chain_id="B", expected_wt_aa="A")
    assert result.status == "WT_SEQUENCE_MISMATCH"


def test_v3_mutation_resolution_rejects_partner_chain_as_target(tmp_path):
    spec = make_heteromer(tmp_path / "heteromer-nontarget.pdb")
    result = resolve_target_residue(spec, 1, chain_id="Z")
    assert result.status == "NON_TARGET_CHAIN"


def write_heteromer_mmcif(path: Path, *, beta_component: str = "GLY") -> Path:
    """Write a minimal two-subunit mmCIF with different polymer sequences."""
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Model import Model
    from Bio.PDB.Structure import Structure
    from Bio.PDB.Residue import Residue
    from Bio.PDB.Atom import Atom
    from Bio.PDB.mmcifio import MMCIFIO
    import numpy as np

    structure = Structure("HETV3")
    model = Model(0)
    structure.add(model)
    inventories = {
        "A": ("ALA", [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C")]),
        "B": (beta_component, [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")]),
    }
    serial = 1
    for chain_id, (resname, atom_rows) in inventories.items():
        chain = Chain(chain_id)
        model.add(chain)
        residue = Residue((" ", 1, " "), resname, " ")
        chain.add(residue)
        for atom_index, (atom_name, element) in enumerate(atom_rows):
            residue.add(Atom(
                atom_name,
                np.asarray([float(atom_index) * 1.3, float(chain_id == "B") * 2.0, 0.0]),
                20.0, 1.0, " ", f"{atom_name:>4s}", serial, element=element,
            ))
            serial += 1
    io = MMCIFIO()
    io.set_structure(structure)
    io.save(str(path))
    scheme = [
        "loop_",
        "_pdbx_poly_seq_scheme.asym_id",
        "_pdbx_poly_seq_scheme.entity_id",
        "_pdbx_poly_seq_scheme.seq_id",
        "_pdbx_poly_seq_scheme.mon_id",
        "_pdbx_poly_seq_scheme.ndb_seq_num",
        "_pdbx_poly_seq_scheme.pdb_seq_num",
        "_pdbx_poly_seq_scheme.auth_seq_num",
        "_pdbx_poly_seq_scheme.pdb_mon_id",
        "_pdbx_poly_seq_scheme.auth_mon_id",
        "_pdbx_poly_seq_scheme.pdb_strand_id",
        "_pdbx_poly_seq_scheme.pdb_ins_code",
        f"A 1 1 ALA 1 1 1 ALA ALA A .",
        f"B 2 1 {beta_component} 1 1 1 {beta_component} {beta_component} B .",
        "",
    ]
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(scheme))
    return path


def test_v3_mmcif_inspection_compares_each_chain_to_its_own_subunit(tmp_path):
    from src.target_structural_ingestion import with_derived_chain_residue_crosswalk

    path = write_heteromer_mmcif(tmp_path / "heteromer.cif")
    spec = TargetSpec(
        target_id="MMCIF_HETEROMER",
        target_sequence=None,
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        target_subunits=(
            TargetSubunitSpec("alpha", "A", ("A",)),
            TargetSubunitSpec("beta", "G", ("B",)),
        ),
    )
    mapped = with_derived_chain_residue_crosswalk(spec)
    result = inspect_target_structure(mapped)
    assert result.status == "STRUCTURE_VALIDATION_CHAIN_CROSSWALK_PASS"
    assert result.target_sequence_match_chains == ("A", "B")
    assert result.target_sequence_mismatch_chains == ()
    assert result.expected_chain_crosswalk_entries == 2
    assert result.verified_chain_crosswalk_entries == 2
    audit_by_chain = {x.chain_id: x for x in result.chain_residue_audits}
    assert audit_by_chain["A"].expected_wt_aa == "A"
    assert audit_by_chain["A"].subunit_id == "alpha"
    assert audit_by_chain["B"].expected_wt_aa == "G"
    assert audit_by_chain["B"].subunit_id == "beta"
    assert audit_by_chain["A"].coordinate_status == "COMPLETE"
    assert audit_by_chain["B"].coordinate_status == "COMPLETE"


def test_v3_mmcif_detects_wrong_sequence_in_one_heteromer_subunit(tmp_path):
    path = write_heteromer_mmcif(tmp_path / "heteromer-wrong.cif", beta_component="ALA")
    spec = TargetSpec(
        target_id="MMCIF_HETEROMER_WRONG",
        target_sequence=None,
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        target_subunits=(
            TargetSubunitSpec("alpha", "A", ("A",)),
            TargetSubunitSpec("beta", "G", ("B",)),
        ),
    )
    result = inspect_target_structure(spec)
    assert result.status == "STRUCTURE_MAPPING_FAIL"
    assert result.target_sequence_match_chains == ("A",)
    assert result.target_sequence_mismatch_chains == ("B",)


def test_v3_stage1_receipt_bridge_resolves_mutation_against_selected_subunit(tmp_path):
    from src.p4_integrated_gate import make_structural_validation_receipt
    from src.target_structural_ingestion import verify_target_mutation_receipt

    path = tmp_path / "heteromer-with-partner.pdb"
    write_two_chain_pdb(path)
    partner_atoms = [
        ("N", "N", 7.0, 0.0, 0.0),
        ("CA", "C", 8.2, 0.0, 0.0),
        ("C", "C", 9.3, 0.0, 0.0),
        ("O", "O", 10.2, 0.0, 0.0),
    ]
    with path.open("a", encoding="utf-8") as handle:
        for serial, (atom, element, x, y, z) in enumerate(partner_atoms, 10):
            handle.write(
                f"ATOM  {serial:5d} {atom:<4s} GLY C   1    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{20.00:6.2f}          {element:>2s}  \n"
            )
        handle.write("TER\nEND\n")

    spec = TargetSpec(
        target_id="HETEROMER_RECEIPT_TEST",
        target_sequence=None,
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        partner_chains=("C",),
        target_subunits=(
            TargetSubunitSpec("alpha", "A", ("A",)),
            TargetSubunitSpec("beta", "G", ("B",)),
        ),
        chain_residue_crosswalk={
            "A": {1: {"author_residue_number": 1, "expected_wt_aa": "A"}},
            "B": {1: {"author_residue_number": 1, "expected_wt_aa": "G"}},
        },
    )
    record = {
        "raw_id": "heteromer-candidate-001",
        "pdb_id": "HET3",
        "source_structure_path": str(path.resolve()),
        "structure_sha256": spec.structure_sha256,
        "source_structure_sha256": spec.structure_sha256,
        "target_chains": ["A", "B"],
        "partner_chains": ["C"],
        "author_chain": "B",
        "author_residue_number": 1,
        "author_insertion_code": "",
        "wt_aa": "G",
        "mut_aa": "A",
    }
    receipt = make_structural_validation_receipt(
        raw_id=record["raw_id"],
        pdb_id=record["pdb_id"],
        source_structure_path=path,
        source_structure_sha256=spec.structure_sha256,
        target_chains=["A", "B"],
        partner_chains=["C"],
        author_chain="B",
        author_residue_number=1,
        author_insertion_code="",
        wt_aa="G",
        validation_timestamp_utc="2026-11-28T00:00:00Z",
    )
    checked = verify_target_mutation_receipt(
        spec,
        receipt=receipt,
        candidate_record=record,
        sequence_position_1based=1,
    )
    assert checked["valid"] is True
    assert checked["status"] == "PASS"


def test_v3_stage1_receipt_rejects_wt_from_different_subunit(tmp_path):
    from src.p4_integrated_gate import make_structural_validation_receipt
    from src.target_structural_ingestion import verify_target_mutation_receipt

    path = tmp_path / "heteromer-receipt-wt.pdb"
    write_two_chain_pdb(path)
    record = {
        "raw_id": "heteromer-candidate-wrong-wt",
        "pdb_id": "HET3",
        "source_structure_path": str(path.resolve()),
        "structure_sha256": sha256_file(path),
        "source_structure_sha256": sha256_file(path),
        "target_chains": ["A", "B"],
        "partner_chains": ["C"],
        "author_chain": "B",
        "author_residue_number": 1,
        "author_insertion_code": "",
        "wt_aa": "A",
        "mut_aa": "V",
    }
    spec = TargetSpec(
        target_id="HETEROMER_RECEIPT_WRONG_WT",
        target_sequence=None,
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        partner_chains=("C",),
        target_subunits=(
            TargetSubunitSpec("alpha", "A", ("A",)),
            TargetSubunitSpec("beta", "G", ("B",)),
        ),
        chain_residue_crosswalk={
            "A": {1: {"author_residue_number": 1, "expected_wt_aa": "A"}},
            "B": {1: {"author_residue_number": 1, "expected_wt_aa": "G"}},
        },
    )
    receipt = make_structural_validation_receipt(
        raw_id=record["raw_id"],
        pdb_id=record["pdb_id"],
        source_structure_path=path,
        source_structure_sha256=spec.structure_sha256,
        target_chains=["A", "B"],
        partner_chains=["C"],
        author_chain="B",
        author_residue_number=1,
        author_insertion_code="",
        wt_aa="A",
        validation_timestamp_utc="2026-11-28T00:00:00Z",
    )
    checked = verify_target_mutation_receipt(
        spec,
        receipt=receipt,
        candidate_record=record,
        sequence_position_1based=1,
    )
    assert checked["valid"] is False
    assert checked["status"] == "ABSTAIN"
    assert checked["error_code"] == "TARGETSPEC_CANDIDATE_MISMATCH:wt_aa"


def test_v3_resolved_residue_reports_its_subunit_id(tmp_path):
    spec = make_heteromer(tmp_path / "heteromer-subunit-id.pdb")
    resolved = resolve_target_residue(spec, 1, chain_id="B")
    assert resolved.status == "MAPPING_PASS"
    assert resolved.subunit_id == "beta"
