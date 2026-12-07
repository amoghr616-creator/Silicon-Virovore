from pathlib import Path

from src.target_spec import TargetSpec, sha256_file
from src.target_structural_ingestion import (
    _mmcif_chain_residue_audits,
    derive_chain_residue_crosswalk,
    with_derived_chain_residue_crosswalk,
)


def _atom_row(serial, element, atom, comp, label_chain, label_seq, auth_seq, auth_chain):
    return (
        f"ATOM {serial} {element} {atom} . {comp} {label_chain} 1 {label_seq} . "
        f"0.0 0.0 0.0 1.0 20.0 {atom} {comp} {auth_seq} {auth_chain} 1"
    )


def _synthetic_mmcif(path: Path) -> Path:
    scheme_headers = [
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
    ]
    scheme_rows = []
    for label, auth_chain in (("LA", "A"), ("LB", "B")):
        for seq_id, (comp, auth_num) in enumerate((("LYS", "?" if auth_chain == "A" else "144"), ("PRO", "?" if auth_chain == "A" else "145"), ("ALA", "3")), 1):
            scheme_rows.append(
                f"{label} 1 {seq_id} {comp} {seq_id} {144 + seq_id - 1} {auth_num} {comp} {comp} {auth_chain} ."
            )

    atom_headers = [
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_atom_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    atom_rows = []
    serial = 1
    # Chain B: Lys 5/9 atoms (partial), Pro 7/7 (complete); Ala unobserved.
    inventories = {
        ("LB", 1): ("LYS", [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C")], "144", "B"),
        ("LB", 2): ("PRO", [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C"), ("CG", "C"), ("CD", "C")], "145", "B"),
        # Chain A residue 3 has all 5 alanine heavy atoms, but A1/A2 are unobserved.
        ("LA", 3): ("ALA", [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C")], "3", "A"),
    }
    for (label, seq_id), (comp, atoms, auth_num, auth_chain) in inventories.items():
        for atom, element in atoms:
            atom_rows.append(_atom_row(serial, element, atom, comp, label, seq_id, auth_num, auth_chain))
            serial += 1

    lines = ["data_v2synthetic", "loop_", *scheme_headers, *scheme_rows, "loop_", *atom_headers, *atom_rows]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_chain_specific_atom_audit_distinguishes_partial_complete_and_unobserved(tmp_path):
    path = _synthetic_mmcif(tmp_path / "chain_audit.cif")
    spec = TargetSpec(
        target_id="SYNTHETIC_HOMOMER",
        target_sequence="KPA",
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        partner_chains=(),
    )
    audits = _mmcif_chain_residue_audits(spec, path)
    by_key = {(audit.chain_id, audit.sequence_position_1based): audit for audit in audits}

    assert by_key[("A", 1)].coordinate_status == "UNOBSERVED"
    assert by_key[("A", 1)].author_residue_number is None
    assert by_key[("A", 3)].coordinate_status == "COMPLETE"
    assert by_key[("B", 1)].coordinate_status == "PARTIAL"
    assert by_key[("B", 1)].missing_heavy_atom_names == ("CD", "CE", "CG", "NZ")
    assert by_key[("B", 2)].coordinate_status == "COMPLETE"
    assert by_key[("B", 2)].author_residue_number == 145
    assert by_key[("B", 3)].coordinate_status == "UNOBSERVED"


def test_derive_and_attach_chain_specific_crosswalk_keeps_auth_unknown_as_none(tmp_path):
    path = _synthetic_mmcif(tmp_path / "chain_map.cif")
    spec = TargetSpec(
        target_id="SYNTHETIC_HOMOMER",
        target_sequence="KPA",
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        partner_chains=(),
    )
    derived = derive_chain_residue_crosswalk(spec)
    assert derived["A"][1]["author_residue_number"] is None
    assert derived["B"][1]["author_residue_number"] == 144
    attached = with_derived_chain_residue_crosswalk(spec)
    assert attached.chain_residue_crosswalk["A"][1].author_residue_number is None
    assert attached.chain_residue_crosswalk["B"][2].author_residue_number == 145


def test_full_inspection_integrates_chain_maps_and_coordinate_audits(tmp_path):
    from src.target_structural_ingestion import inspect_target_structure

    path = _synthetic_mmcif(tmp_path / "integrated_chain_audit.cif")
    spec = TargetSpec(
        target_id="SYNTHETIC_HOMOMER",
        target_sequence="KPA",
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        partner_chains=(),
    )
    spec_v2 = with_derived_chain_residue_crosswalk(spec)
    inspection = inspect_target_structure(spec_v2)
    assert inspection.status == "STRUCTURE_VALIDATION_CHAIN_CROSSWALK_PASS"
    assert inspection.chain_crosswalk_entries == 6
    assert inspection.verified_chain_crosswalk_entries == 6
    by_key = {(item.chain_id, item.sequence_position_1based): item for item in inspection.chain_residue_audits}
    assert by_key[("B", 1)].coordinate_status == "PARTIAL"
    assert by_key[("B", 2)].coordinate_status == "COMPLETE"
    assert by_key[("B", 3)].coordinate_status == "UNOBSERVED"


def test_derived_chain_mapping_agrees_with_existing_legacy_mapping(tmp_path):
    path = _synthetic_mmcif(tmp_path / "legacy_compatibility.cif")
    spec = TargetSpec(
        target_id="SYNTHETIC_HOMOMER",
        target_sequence="KPA",
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        partner_chains=(),
        residue_crosswalk={3: ("A", 3, "", "A")},
    )
    spec_v2 = with_derived_chain_residue_crosswalk(spec)
    assert spec_v2.chain_residue_crosswalk["A"][3].author_residue_number == 3
    assert spec_v2.residue_crosswalk[3] == ("A", 3, "", "A")


def test_full_chain_map_is_authoritative_over_legacy_representative_crosswalk(tmp_path):
    from src.target_structural_ingestion import inspect_target_structure

    path = _synthetic_mmcif(tmp_path / "legacy_and_v2.cif")
    spec = TargetSpec(
        target_id="SYNTHETIC_HOMOMER",
        target_sequence="KPA",
        structure_path=path,
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        partner_chains=(),
        residue_crosswalk={3: ("A", 3, "", "A")},
    )
    spec_v2 = with_derived_chain_residue_crosswalk(spec)
    inspection = inspect_target_structure(spec_v2)
    assert inspection.status == "STRUCTURE_VALIDATION_CHAIN_CROSSWALK_PASS"
    assert inspection.crosswalk_entries == 1
    assert inspection.verified_crosswalk_entries == 1
    assert inspection.chain_crosswalk_entries == 6
    assert inspection.verified_chain_crosswalk_entries == 6
