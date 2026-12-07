
import csv
import json
from collections import defaultdict
from pathlib import Path

from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.Polypeptide import is_aa

ROOT = Path.cwd()

SKEMPI = ROOT / "prototype4/data/source/skempi_v2.csv"
INVENTORY = (
    ROOT
    / "results/evidence_gate_structure_inventory_v1/structure_inventory.csv"
)

OUTPUT = (
    ROOT
    / "results/evidence_gate_structure_inventory_v1"
    / "skempi_chain_mapping_audit.csv"
)

with SKEMPI.open(encoding="utf-8-sig", newline="") as handle:
    skempi_rows = list(
        csv.DictReader(handle, delimiter=";")
    )

with INVENTORY.open(encoding="utf-8", newline="") as handle:
    inventory_rows = list(csv.DictReader(handle))

structures = defaultdict(list)

for item in inventory_rows:
    if item["parse_status"] != "PASS":
        continue

    if item["source_class"] not in {
        "PPIKB_RAW",
        "MMCIF_COLLECTION",
        "HETEROMERIC_STRUCTURE",
    }:
        continue

    code = Path(item["filename"]).stem.upper()

    if len(code) == 4:
        structures[code].append(item)


def inspect_chains(path):
    parser = (
        MMCIFParser(QUIET=True, auth_chains=True, auth_residues=True)
        if path.suffix.lower() in {".cif", ".mmcif"}
        else PDBParser(QUIET=True)
    )

    structure = parser.get_structure(path.stem, str(path))
    model = next(structure.get_models())

    result = {}

    for chain in model.get_chains():
        residues = [
            residue
            for residue in chain.get_residues()
            if is_aa(residue, standard=False)
        ]

        if not residues:
            continue

        result[str(chain.id)] = {
            "protein_residue_count": len(residues),
            "first_residue_id": str(residues[0].id),
            "last_residue_id": str(residues[-1].id),
        }

    return result


records_by_pdb = defaultdict(list)

for row in skempi_rows:
    value = str(row.get("#Pdb", "")).strip()
    code = value.split("_")[0][:4].upper()

    if code in structures:
        records_by_pdb[code].append(row)


output_rows = []

for code, records in sorted(records_by_pdb.items()):
    partitions = sorted({
        str(row.get("#Pdb", "")).strip()
        for row in records
    })

    mutation_examples = sorted({
        str(row.get("Mutation(s)_PDB", "")).strip()
        for row in records
        if row.get("Mutation(s)_PDB")
    })

    cleaned_examples = sorted({
        str(row.get("Mutation(s)_cleaned", "")).strip()
        for row in records
        if row.get("Mutation(s)_cleaned")
    })

    for item in structures[code]:
        path = ROOT / item["relative_path"]

        chain_info = inspect_chains(path)

        output_rows.append({
            "pdb_id": code,
            "structure_path": item["relative_path"],
            "structure_sha256": item["sha256"],
            "source_class": item["source_class"],
            "skempi_record_count": len(records),
            "skempi_chain_partitions": json.dumps(partitions),
            "coordinate_protein_chains": json.dumps(
                chain_info, sort_keys=True
            ),
            "mutation_examples": json.dumps(
                mutation_examples[:10]
            ),
            "cleaned_mutation_examples": json.dumps(
                cleaned_examples[:10]
            ),
        })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
    fields = list(output_rows[0].keys())

    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(output_rows)

print("PDB identifiers audited:", len(records_by_pdb))
print("Structure files audited:", len(output_rows))
print("SKEMPI rows represented:", sum(
    len(records) for records in records_by_pdb.values()
))

print("\nSTRUCTURE-LEVEL SUMMARY:")

for code in sorted(records_by_pdb):
    partitions = sorted({
        str(row.get("#Pdb", "")).strip()
        for row in records_by_pdb[code]
    })

    print(
        code,
        "| rows:", len(records_by_pdb[code]),
        "| partitions:", partitions,
        "| files:", len(structures[code]),
    )

print("\nOUTPUT:", OUTPUT)

