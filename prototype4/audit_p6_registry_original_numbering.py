from pathlib import Path
import sqlite3
import json
import hashlib
import re
from collections import Counter

import pandas as pd
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from prototype4.phase5_predictive_extensions import (
    DEFAULT_DB,
    extract_single_mutation_effects,
)

ROOT = Path("prototype4")
STRUCT = ROOT / "data/structures/mmcif"
OUT = ROOT / "results/phase6/numbering_audit_v3"

if OUT.exists() and any(OUT.iterdir()):
    raise RuntimeError(f"Output exists; preserve it: {OUT}")

OUT.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT / "p6_registry_original_numbering_audit.csv"
OUT_JSON = OUT / "p6_registry_original_numbering_manifest.json"

MUT_RE = re.compile(r"^([A-Z])([A-Za-z0-9])(\d+)([A-Z])$")

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_mutation(token):
    if not token:
        return None
    m = MUT_RE.fullmatch(str(token).strip())
    if not m:
        return None

    wt, chain, position, mutant = m.groups()
    return wt, chain, int(position), mutant


def load_author_coordinates(path):
    cif = MMCIF2Dict(str(path))

    keys = [
        "_atom_site.group_PDB",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.auth_comp_id",
    ]

    columns = []
    for key in keys:
        value = cif.get(key, [])
        columns.append(value if isinstance(value, list) else [value])

    if len({len(col) for col in columns}) != 1:
        raise RuntimeError(f"Invalid atom_site columns: {path}")

    residues = {}

    for group, chain, pos, insertion, residue_name in zip(*columns):
        if group != "ATOM":
            continue

        try:
            pos = int(float(str(pos)))
        except (TypeError, ValueError):
            continue

        insertion = (
            "" if str(insertion).strip() in {"", ".", "?"}
            else str(insertion).strip()
        )

        aa = AA3_TO_1.get(str(residue_name).upper())
        if aa is None:
            continue

        residues.setdefault(
            (str(chain).strip(), pos, insertion), set()
        ).add(aa)

    return residues


def coordinate_check(residues, mutation):
    parsed = parse_mutation(mutation)

    if parsed is None:
        return "UNPARSEABLE", ""

    wt, chain, position, mutant = parsed
    observed = residues.get((chain, position, ""), set())

    if wt in observed:
        return "WT_COORDINATE_MATCH", "|".join(sorted(observed))

    if observed:
        return "WT_COORDINATE_MISMATCH", "|".join(sorted(observed))

    insertion_matches = {
        (ins, aa)
        for (ch, pos, ins), aas in residues.items()
        if ch == chain and pos == position
        for aa in aas
    }

    if insertion_matches:
        detail = "|".join(
            f"{ins or '<blank>'}:{aa}"
            for ins, aa in sorted(insertion_matches)
        )
        return "INSERTION_CODE_PRESENT", detail

    return "RESIDUE_NOT_FOUND", ""


# ---------------------------------------------------------
# 1. Load the exact 218-record training cohort.
# ---------------------------------------------------------
train = extract_single_mutation_effects(DEFAULT_DB).copy()

if len(train) != 218:
    raise RuntimeError(f"Expected 218 records; got {len(train)}")

if train["raw_id"].duplicated().any():
    raise RuntimeError("Training raw IDs are not unique.")

# ---------------------------------------------------------
# 2. Retrieve exact original records by raw_id.
# ---------------------------------------------------------
db_path = Path(DEFAULT_DB)

con = sqlite3.connect(
    f"file:{db_path.resolve()}?mode=ro",
    uri=True
)

try:
    raw_ids = train["raw_id"].astype(int).tolist()
    placeholders = ",".join("?" for _ in raw_ids)

    query = f"""
        SELECT
            raw_id,
            source_version,
            source_record_key,
            original_line,
            raw_sha256
        FROM skempi_raw
        WHERE raw_id IN ({placeholders})
    """

    raw_df = pd.read_sql_query(query, con, params=raw_ids)

finally:
    con.close()

if len(raw_df) != 218:
    raise RuntimeError(
        f"Training records mapped to {len(raw_df)} raw rows, expected 218."
    )

if raw_df["raw_id"].duplicated().any():
    raise RuntimeError("Raw ID query returned duplicates.")

raw_index = {
    int(row["raw_id"]): row
    for _, row in raw_df.iterrows()
}

# ---------------------------------------------------------
# 3. Load coordinate structures and compare both notations.
# ---------------------------------------------------------
structure_cache = {}
results = []

for _, row in train.iterrows():
    raw_id = int(row["raw_id"])
    raw = raw_index[raw_id]

    source = json.loads(raw["original_line"])

    pdb = str(source.get("#Pdb", "")).strip()
    training_complex = str(row["complex_id"]).strip()

    cleaned = str(
        source.get("Mutation(s)_cleaned") or ""
    ).replace(" ", "")

    original = str(
        source.get("Mutation(s)_PDB") or ""
    ).replace(" ", "")

    training_mutation = str(row["mutation"]).strip()

    clean_parts = parse_mutation(cleaned)
    original_parts = parse_mutation(original)
    training_parts = parse_mutation(training_mutation)

    record = {
        "raw_id": raw_id,
        "source_version": str(raw["source_version"]),
        "source_record_key": str(raw["source_record_key"]),
        "complex_id": training_complex,
        "source_complex_id": pdb,
        "if30_group": str(row["if30_group"]),
        "training_mutation": training_mutation,
        "cleaned_mutation": cleaned,
        "original_pdb_mutation": original,
        "raw_sha256": str(raw["raw_sha256"]),
    }

    if pdb.upper() != training_complex.upper():
        record["status"] = "COMPLEX_ID_MISMATCH"
        results.append(record)
        continue

    if training_parts is None or clean_parts is None:
        record["status"] = "TRAINING_CLEANED_MUTATION_PARSE_ERROR"
        results.append(record)
        continue

    if training_mutation != cleaned:
        record["status"] = "TRAINING_CLEANED_MUTATION_MISMATCH"
        results.append(record)
        continue

    if (
        training_parts != clean_parts
    ):
        record["status"] = "CLEANED_MUTATION_FIELDS_DISAGREE"
        results.append(record)
        continue

    if original_parts is None:
        record["status"] = "ORIGINAL_PDB_MUTATION_UNPARSEABLE"
        results.append(record)
        continue

    if (
        original_parts[0] != clean_parts[0]
        or original_parts[1] != clean_parts[1]
        or original_parts[3] != clean_parts[3]
    ):
        record["status"] = "BIOLOGICAL_CHANGE_DISAGREEMENT"
        results.append(record)
        continue

    path = STRUCT / f"{pdb[:4].lower()}.cif"

    if not path.exists():
        record["status"] = "STRUCTURE_FILE_MISSING"
        results.append(record)
        continue

    pdb_id = pdb[:4].upper()

    if pdb_id not in structure_cache:
        structure_cache[pdb_id] = load_author_coordinates(path)

    residues = structure_cache[pdb_id]

    clean_status, clean_observed = coordinate_check(
        residues, cleaned
    )
    original_status, original_observed = coordinate_check(
        residues, original
    )

    record.update({
        "cleaned_coordinate_status": clean_status,
        "cleaned_coordinate_observed_aa": clean_observed,
        "original_coordinate_status": original_status,
        "original_coordinate_observed_aa": original_observed,
        "cleaned_position": clean_parts[2],
        "original_pdb_position": original_parts[2],
        "numbering_difference": (
            original_parts[2] - clean_parts[2]
        ),
        "coordinate_mutation": original,
    })

    if original_status == "WT_COORDINATE_MATCH":
        record["status"] = (
            "ORIGINAL_PDB_NUMBERING_CONFIRMED"
        )
    elif clean_status == "WT_COORDINATE_MATCH":
        record["status"] = (
            "CLEANED_NUMBERING_MATCHES_COORDINATES_REVIEW_ORIGINAL"
        )
    else:
        record["status"] = (
            "NO_DIRECT_AUTHOR_COORDINATE_MATCH"
        )

    results.append(record)

result = pd.DataFrame(results)
result.to_csv(OUT_CSV, index=False)

status_counts = result["status"].value_counts().to_dict()

per_complex = {}
for complex_id, group in result.groupby("complex_id"):
    per_complex[complex_id] = {
        "records": len(group),
        "statuses": group["status"].value_counts().to_dict(),
        "source_versions": sorted(
            group["source_version"].unique().tolist()
        ),
    }

version_counts = result["source_version"].value_counts().to_dict()

summary = {
    "status": (
        "PASS"
        if (
            result["status"] == "ORIGINAL_PDB_NUMBERING_CONFIRMED"
        ).all()
        else "REVIEW_REQUIRED"
    ),
    "training_records": len(result),
    "source_version_counts": version_counts,
    "status_counts": status_counts,
    "per_complex": per_complex,
    "training_database": str(db_path.resolve()),
    "training_database_sha256": sha256(db_path),
    "structures_used": {
        pdb: sha256(STRUCT / f"{pdb.lower()}.cif")
        for pdb in sorted(result["complex_id"].str[:4].str.upper().unique())
        if (STRUCT / f"{pdb.lower()}.cif").exists()
    },
    "nm_data_used": False,
    "labels_modified": False,
    "model_fitted": False,
    "output_csv": str(OUT_CSV),
    "output_csv_sha256": sha256(OUT_CSV),
}

OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

print("\n========== REGISTRY ORIGINAL-NUMBERING AUDIT ==========")
print("Training records:", len(result))
print("Source versions:", version_counts)

print("\nSTATUS COUNTS:")
for status, count in status_counts.items():
    print(f"  {status}: {count}")

print("\nPER-COMPLEX RESULTS:")
for complex_id, info in per_complex.items():
    print(f"\n{complex_id}: {info['records']}")
    print("  Source versions:", info["source_versions"])
    for status, count in info["statuses"].items():
        print(f"  {status}: {count}")

print("\nNUMBERING EXAMPLES:")
display_columns = [
    "raw_id", "complex_id", "training_mutation",
    "cleaned_mutation", "original_pdb_mutation",
    "numbering_difference", "cleaned_coordinate_status",
    "original_coordinate_status", "status",
]
available = [c for c in display_columns if c in result.columns]

print(
    result[available]
    .head(40)
    .to_string(index=False)
)

print("\nOUTPUTS:")
print(OUT_CSV)
print(OUT_JSON)
print("\nNo source records modified. No model fitted. No NM data used.")
