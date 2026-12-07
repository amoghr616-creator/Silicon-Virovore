
import hashlib
import json
import sys
from pathlib import Path

from Bio.PDB import PDBIO

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.p4_integrated_gate import (
    make_structural_validation_receipt,
    verify_structural_validation_receipt,
)

BUNDLE = (
    ROOT
    / "results/phase6/real_heteromer_1a3n_targetspec_v3/"
    / "1a3n_stage1_evidence_bundle_TEST_ONLY.json"
)

STRUCTURE = (
    ROOT
    / "prototype4/data/structures/heteromeric/1a3n.cif"
)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_candidate(receipt):
    return {
        "raw_id": receipt["raw_id"],
        "pdb_id": receipt["pdb_id"],
        "source_structure_path": receipt["source_structure_path"],
        "author_chain": receipt["author_chain"],
        "author_residue_number": receipt["author_residue_number"],
        "author_insertion_code": receipt["author_insertion_code"],
        "wt_aa": receipt["wt_aa"],
        "target_chains": receipt["target_chains"],
        "partner_chains": receipt["partner_chains"],
    }


def make_receipt(original, structure_path):
    return make_structural_validation_receipt(
        raw_id=original["raw_id"],
        pdb_id=original["pdb_id"],
        source_structure_path=structure_path,
        source_structure_sha256=sha256_file(structure_path),
        target_chains=original["target_chains"],
        partner_chains=original["partner_chains"],
        author_chain=original["author_chain"],
        author_residue_number=original["author_residue_number"],
        author_insertion_code=original["author_insertion_code"],
        wt_aa=original["wt_aa"],
        validator_version="atom-completeness-regression-v1",
        validation_timestamp_utc="2026-12-06T00:00:00Z",
    )


def test_complete_backbone_is_accepted():
    import importlib

    bundle = json.loads(BUNDLE.read_text())
    original = bundle["structural_receipt"]

    assert bundle["test_only"] is True

    receipt = make_receipt(original, STRUCTURE)

    result = verify_structural_validation_receipt(
        receipt,
        make_candidate(receipt),
    )

    assert result["valid"] is True


def test_missing_backbone_oxygen_is_rejected(tmp_path):
    import importlib

    bundle = json.loads(BUNDLE.read_text())
    original = bundle["structural_receipt"]

    assert bundle["test_only"] is True

    p6 = importlib.import_module(
        "prototype4.extract_p6_structural_features_v3"
    )

    structure, model = p6.load_structure(STRUCTURE)

    residue = p6.get_residue_by_author_id(
        model[original["author_chain"]],
        {
            "wt": original["wt_aa"],
            "chain": original["author_chain"],
            "position": original["author_residue_number"],
            "icode": original["author_insertion_code"] or " ",
            "mut": "A",
        },
    )

    assert "O" in {
        atom.get_name().strip().upper()
        for atom in residue.get_atoms()
    }

    residue.detach_child("O")

    modified_path = tmp_path / "missing_backbone_O.pdb"

    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(str(modified_path))

    receipt = make_receipt(original, modified_path)

    result = verify_structural_validation_receipt(
        receipt,
        make_candidate(receipt),
    )

    assert result["valid"] is False
    assert result["error_code"] == (
        "AUTHOR_RESIDUE_BACKBONE_ATOMS_MISSING"
    )
    assert result["missing_atoms"] == ["O"]

