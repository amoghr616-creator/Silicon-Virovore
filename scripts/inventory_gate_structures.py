#!/usr/bin/env python3

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.Polypeptide import is_aa

ROOT = Path.cwd()

SEARCH_DIRS = [
    ROOT / "data",
    ROOT / "prototype3/data",
    ROOT / "prototype4/data",
]

EXCLUDED = {
    ".git", ".venv", ".venv310", "__pycache__",
    "backups", "patch_backups", "hybridock-pep",
    "node_modules",
}

EXTENSIONS = {".pdb", ".ent", ".cif", ".mmcif"}
BACKBONE = {"N", "CA", "C", "O"}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_class(path):
    parts = path.parts

    if "PPIKB" in parts:
        return "PPIKB_RAW"

    if "native_peptide_benchmark" in parts:
        return "NATIVE_PEPTIDE_DERIVATIVE"

    if "haddock3" in parts:
        return "HADDOCK_DERIVATIVE"

    if "heteromeric" in parts:
        return "HETEROMERIC_STRUCTURE"

    if "hervk" in parts or "9sya" in path.name.lower():
        return "HERVK_STRUCTURE_OR_DERIVATIVE"

    if "mmcif" in parts:
        return "MMCIF_COLLECTION"

    return "OTHER"


def inspect_structure(path):
    parser = (
        MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True)
        if path.suffix.lower() in {".cif", ".mmcif"}
        else PDBParser(QUIET=True)
    )

    structure = parser.get_structure(path.stem, str(path))
    models = list(structure.get_models())

    if not models:
        raise ValueError("NO_MODELS")

    model = models[0]
    chain_results = []

    for chain in model.get_chains():
        protein_residues = [
            residue
            for residue in chain.get_residues()
            if is_aa(residue, standard=False)
        ]

        if not protein_residues:
            continue

        complete = 0

        for residue in protein_residues:
            atoms = {
                atom.get_name().strip().upper()
                for atom in residue.get_atoms()
            }

            if BACKBONE.issubset(atoms):
                complete += 1

        chain_results.append({
            "chain_id": str(chain.id),
            "protein_residues": len(protein_residues),
            "backbone_complete_residues": complete,
            "backbone_incomplete_residues": (
                len(protein_residues) - complete
            ),
        })

    return {
        "model_count": len(models),
        "protein_chain_count": len(chain_results),
        "chains": chain_results,
        "protein_residue_count": sum(
            item["protein_residues"] for item in chain_results
        ),
    }


def main():
    files = []

    for directory in SEARCH_DIRS:
        if not directory.exists():
            continue

        for path in directory.rglob("*"):
            if not path.is_file():
                continue

            if any(part in EXCLUDED for part in path.parts):
                continue

            if path.suffix.lower() in EXTENSIONS:
                files.append(path.resolve())

    files = sorted(set(files))

    output_dir = ROOT / "results/evidence_gate_structure_inventory_v1"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    hash_groups = defaultdict(list)

    for index, path in enumerate(files, start=1):
        record = {
            "relative_path": str(path.relative_to(ROOT)),
            "filename": path.name,
            "extension": path.suffix.lower(),
            "source_class": source_class(path),
            "file_size_bytes": path.stat().st_size,
        }

        try:
            digest = sha256_file(path)
            record["sha256"] = digest

            result = inspect_structure(path)
            record.update(result)
            record["parse_status"] = "PASS"

            hash_groups[digest].append(record["relative_path"])

        except Exception as exc:
            record["sha256"] = ""
            record["parse_status"] = "FAIL"
            record["parse_error"] = (
                f"{type(exc).__name__}: {exc}"
            )

        rows.append(record)

        if index % 25 == 0:
            print(f"Inspected {index}/{len(files)} files")

    csv_path = output_dir / "structure_inventory.csv"

    fields = [
        "relative_path",
        "filename",
        "extension",
        "source_class",
        "file_size_bytes",
        "sha256",
        "parse_status",
        "parse_error",
        "model_count",
        "protein_chain_count",
        "protein_residue_count",
        "chains",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for row in rows:
            output_row = dict(row)
            output_row["chains"] = json.dumps(
                row.get("chains", []), sort_keys=True
            )
            writer.writerow(output_row)

    exact_duplicate_groups = [
        {
            "sha256": digest,
            "paths": paths,
            "file_count": len(paths),
        }
        for digest, paths in hash_groups.items()
        if len(paths) > 1
    ]

    summary = {
        "total_coordinate_files": len(files),
        "parse_successes": sum(
            row["parse_status"] == "PASS" for row in rows
        ),
        "parse_failures": sum(
            row["parse_status"] == "FAIL" for row in rows
        ),
        "unique_file_hashes": len(hash_groups),
        "exact_duplicate_groups": exact_duplicate_groups,
        "source_class_counts": {},
        "multi_protein_chain_files": sum(
            row.get("protein_chain_count", 0) >= 2
            for row in rows
        ),
        "important_limitation": (
            "Parse success and chain counts do not establish "
            "experimental eligibility, independent biological "
            "sampling, valid mutation mapping, or receipt validity."
        ),
    }

    for row in rows:
        key = row["source_class"]
        summary["source_class_counts"][key] = (
            summary["source_class_counts"].get(key, 0) + 1
        )

    summary_path = output_dir / "inventory_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nINVENTORY COMPLETE")
    print(json.dumps(summary, indent=2))
    print("\nCSV:", csv_path)
    print("SUMMARY:", summary_path)


if __name__ == "__main__":
    main()
