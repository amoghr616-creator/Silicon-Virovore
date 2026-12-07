import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path.cwd()

SKEMPI = ROOT / "prototype4/data/source/skempi_v2.csv"
INVENTORY = ROOT / "results/evidence_gate_structure_inventory_v1/structure_inventory.csv"

OUTPUT = ROOT / "results/evidence_gate_structure_inventory_v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

with SKEMPI.open(encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f, delimiter=";")
    skempi_rows = list(reader)

with INVENTORY.open(encoding="utf-8", newline="") as f:
    inventory_rows = list(csv.DictReader(f))


def pdb_id(value):
    return str(value or "").strip().upper().split("_")[0][:4]


# Only original coordinate collections are eligible for
# consideration as primary structures.
primary_classes = {
    "PPIKB_RAW",
    "MMCIF_COLLECTION",
    "HETEROMERIC_STRUCTURE",
}

primary = defaultdict(list)

for item in inventory_rows:
    if item["source_class"] not in primary_classes:
        continue
    if item["parse_status"] != "PASS":
        continue

    code = Path(item["filename"]).stem.upper()

    if len(code) == 4:
        primary[code].append(item)

skempi = defaultdict(list)

for row in skempi_rows:
    code = pdb_id(row.get("#Pdb"))
    skempi[code].append(row)

matched_ids = sorted(set(skempi) & set(primary))
unmatched_ids = sorted(set(skempi) - set(primary))

crosswalk = []

for code in matched_ids:
    structures = primary[code]
    records = skempi[code]

    crosswalk.append({
        "pdb_id": code,
        "skempi_record_count": len(records),
        "chain_partition_count": len({
            row.get("#Pdb", "") for row in records
        }),
        "mutation_notation_count": len({
            row.get("Mutation(s)_PDB", "") for row in records
        }),
        "structure_file_count": len(structures),
        "structure_paths": " | ".join(
            item["relative_path"] for item in structures
        ),
        "structure_hashes": " | ".join(
            item["sha256"] for item in structures
        ),
        "source_classes": " | ".join(sorted({
            item["source_class"] for item in structures
        })),
    })

output_csv = OUTPUT / "skempi_structure_crosswalk.csv"

with output_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(crosswalk[0].keys()) if crosswalk else [
            "pdb_id", "skempi_record_count",
            "chain_partition_count", "mutation_notation_count",
            "structure_file_count", "structure_paths",
            "structure_hashes", "source_classes"
        ],
    )
    writer.writeheader()
    writer.writerows(crosswalk)

unmatched_counts = Counter({
    code: len(skempi[code]) for code in unmatched_ids
})

print("SKEMPI records:", len(skempi_rows))
print("Unique SKEMPI PDB identifiers:", len(skempi))
print("Primary structure files:", sum(map(len, primary.values())))
print("Matched unique PDB identifiers:", len(matched_ids))
print("Unmatched unique PDB identifiers:", len(unmatched_ids))
print("Matched SKEMPI records:", sum(
    len(skempi[code]) for code in matched_ids
))
print("\nMATCHES BY SOURCE:")

source_counts = Counter()
for item in crosswalk:
    for source in item["source_classes"].split(" | "):
        source_counts[source] += 1

for source, count in source_counts.items():
    print(source, count)

print("\nMATCHED PDB IDENTIFIERS:")
print(", ".join(matched_ids))

print("\nFIRST 30 UNMATCHED IDENTIFIERS:")
for code in unmatched_ids[:30]:
    print(code, unmatched_counts[code])

print("\nCROSSWALK:", output_csv)
