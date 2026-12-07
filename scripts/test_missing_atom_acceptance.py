
#!/usr/bin/env python3

import hashlib
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from Bio.PDB import PDBIO

from src.p4_integrated_gate import (
    make_structural_validation_receipt,
    verify_structural_validation_receipt,
)

BUNDLE_PATH = (
    PROJECT_ROOT
    / "results/phase6/real_heteromer_1a3n_targetspec_v3/"
    / "1a3n_stage1_evidence_bundle_TEST_ONLY.json"
)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    bundle = json.loads(BUNDLE_PATH.read_text())
    original_receipt = bundle["structural_receipt"]

    if bundle.get("test_only") is not True:
        raise ValueError("Expected TEST_ONLY fixture")

    from importlib import import_module

    p6 = import_module(
        "prototype4.extract_p6_structural_features_v3"
    )

    original_path = Path(
        original_receipt["source_structure_path"]
    )

    structure, model = p6.load_structure(original_path)

    chain_id = original_receipt["author_chain"]
    residue_number = original_receipt["author_residue_number"]
    insertion_code = original_receipt["author_insertion_code"]

    residue = p6.get_residue_by_author_id(
        model[chain_id],
        {
            "wt": original_receipt["wt_aa"],
            "chain": chain_id,
            "position": residue_number,
            "icode": insertion_code or " ",
            "mut": "A",
        },
    )

    original_atoms = {
        atom.get_name().strip().upper()
        for atom in residue.get_atoms()
    }

    if "O" not in original_atoms:
        raise ValueError("Original residue has no backbone O atom")

    print("Original structure:", original_path)
    print("Original structure SHA-256:", sha256_file(original_path))
    print("Original residue:", residue.resname)
    print("Original atom count:", len(original_atoms))

    with tempfile.TemporaryDirectory(
        prefix="amphimize_missing_atom_"
    ) as temp_dir:

        modified_path = Path(temp_dir) / "1a3n_missing_O.pdb"

        # Modify only the in-memory structure copy.
        residue.detach_child("O")

        # Write a temporary PDB; never overwrite the original mmCIF.
        writer = PDBIO()
        writer.set_structure(structure)
        writer.save(str(modified_path))

        modified_hash = sha256_file(modified_path)

        # Reload the written file to verify the intended corruption.
        modified_structure, modified_model = p6.load_structure(
            modified_path
        )

        modified_residue = p6.get_residue_by_author_id(
            modified_model[chain_id],
            {
                "wt": original_receipt["wt_aa"],
                "chain": chain_id,
                "position": residue_number,
                "icode": insertion_code or " ",
                "mut": "A",
            },
        )

        modified_atoms = {
            atom.get_name().strip().upper()
            for atom in modified_residue.get_atoms()
        }

        print("\nModified structure:", modified_path)
        print("Modified structure SHA-256:", modified_hash)
        print("Modified residue:", modified_residue.resname)
        print("Modified atom count:", len(modified_atoms))
        print("O atom present:", "O" in modified_atoms)
        print("Missing backbone atoms:", sorted(
            {"N", "CA", "C", "O"} - modified_atoms
        ))

        if "O" in modified_atoms:
            raise AssertionError(
                "Corruption failed: oxygen atom remains"
            )

        # Create a freshly signed receipt for the modified structure.
        receipt = make_structural_validation_receipt(
            raw_id=original_receipt["raw_id"],
            pdb_id=original_receipt["pdb_id"],
            source_structure_path=modified_path,
            source_structure_sha256=modified_hash,
            target_chains=original_receipt["target_chains"],
            partner_chains=original_receipt["partner_chains"],
            author_chain=chain_id,
            author_residue_number=residue_number,
            author_insertion_code=insertion_code,
            wt_aa=original_receipt["wt_aa"],
            validator_version="missing-atom-test-v1",
            validation_timestamp_utc="2026-12-06T00:00:00Z",
        )

        candidate = {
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

        result = verify_structural_validation_receipt(
            receipt=receipt,
            candidate=candidate,
        )

        print("\nPRODUCTION VALIDATOR RESULT:")
        print(json.dumps(result, indent=2))

        if result["valid"]:
            print(
                "\nFINDING: MISSING-BACKBONE-ATOM STRUCTURE ACCEPTED."
            )
            print(
                "This confirms a validation gap for this tested case."
            )
        else:
            print(
                "\nFINDING: MODIFIED STRUCTURE REJECTED."
            )
            print(
                "Inspect the error code to determine whether "
                "the rejection was caused by atom completeness "
                "or another structural constraint."
            )


if __name__ == "__main__":
    main()

