from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.Structure import Structure
from Bio.PDB.mmcifio import MMCIFIO

from scripts.validate_targetspec_v3_1a3n import (
    read_author_chain_sequences,
    validate_heteromeric_structure,
)


def write_four_chain_heteromer(path: Path, *, chain_d_component: str = "GLY") -> Path:
    """Write a compact alpha2-beta2-like mmCIF integration fixture."""
    structure = Structure("HET4")
    model = Model(0)
    structure.add(model)

    inventories = {
        "A": ("ALA", 0.0),
        "B": ("GLY", 10.0),
        "C": ("ALA", 2.0),
        "D": (chain_d_component, 12.0),
    }
    atom_names = {
        "ALA": (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C")),
        "GLY": (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")),
    }
    serial = 1
    for chain_id, (component, y_offset) in inventories.items():
        chain = Chain(chain_id)
        model.add(chain)
        residue = Residue((" ", 1, " "), component, " ")
        chain.add(residue)
        for atom_index, (atom_name, element) in enumerate(atom_names[component]):
            coord = np.asarray([float(atom_index) * 1.2, y_offset, 0.0])
            residue.add(Atom(
                atom_name,
                coord,
                25.0,
                1.0,
                " ",
                f"{atom_name:>4s}",
                serial,
                element=element,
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
        "A 1 1 ALA 1 1 1 ALA ALA A .",
        "B 2 1 GLY 1 1 1 GLY GLY B .",
        "C 1 1 ALA 1 1 1 ALA ALA C .",
        f"D 2 1 {chain_d_component} 1 1 1 {chain_d_component} {chain_d_component} D .",
        "",
    ]
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(scheme))
    return path


def test_read_author_chain_sequences_uses_polymer_scheme(tmp_path):
    path = write_four_chain_heteromer(tmp_path / "heteromer.cif")
    sequences = read_author_chain_sequences(path)
    assert sequences == {"A": "A", "B": "G", "C": "A", "D": "G"}


def test_real_structure_harness_runs_subunit_resolution_and_stage1(tmp_path):
    path = write_four_chain_heteromer(tmp_path / "hemoglobin-like.cif")
    report = validate_heteromeric_structure(
        path,
        pdb_id="TEST4",
        output_dir=tmp_path / "out",
        enforce_reference_lengths=False,
        enforce_entry_id=False,
    )

    assert report["full_assembly_target_spec"]["inspection_status"] == "STRUCTURE_VALIDATION_CHAIN_CROSSWALK_PASS"
    assert report["full_assembly_target_spec"]["sequence_match_chains"] == ["A", "B", "C", "D"]
    assert report["full_assembly_target_spec"]["chain_crosswalk_entries"] == 4
    assert report["full_assembly_target_spec"]["verified_chain_crosswalk_entries"] == 4
    assert report["stage1_partition"]["inspection_status"] == "STRUCTURE_VALIDATION_CHAIN_CROSSWALK_PASS"
    assert report["subunit_aware_resolution"]["no_chain_selection_status"] == "CHAIN_REQUIRED_FOR_HETEROMER"
    assert report["stage1_receipt"]["valid"] is True
    assert report["stage1_receipt"]["status"] == "PASS"
    assert report["tampered_wt_negative_control"]["valid"] is False
    assert (tmp_path / "out" / "1a3n_targetspec_v3_stage1_validation.json").is_file()
    assert (tmp_path / "out" / "1a3n_targetspec_v3_stage1_validation.sha256.txt").is_file()


def test_real_structure_harness_rejects_mismatched_identical_subunit_copy(tmp_path):
    path = write_four_chain_heteromer(tmp_path / "bad-copy.cif", chain_d_component="ALA")
    with pytest.raises(ValueError, match="beta-chain copies B and D"):
        validate_heteromeric_structure(
            path,
            pdb_id="TEST4",
            enforce_reference_lengths=False,
            enforce_entry_id=False,
        )


def test_cli_imports_project_modules_when_invoked_outside_repository(tmp_path):
    """Running the CLI from another cwd must still find src/ and prototype4/."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "validate_targetspec_v3_1a3n.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Validate TargetSpec v3" in result.stdout
    assert "--download" in result.stdout
