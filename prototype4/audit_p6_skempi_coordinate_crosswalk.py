from pathlib import Path
from collections import defaultdict
import json
import re
import hashlib

import pandas as pd
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from prototype4.phase5_predictive_extensions import (
    DEFAULT_DB,
    extract_single_mutation_effects,
)

ROOT = Path("prototype4")
STRUCT = ROOT / "data/structures/mmcif"
SK_PATH = ROOT / "data/source/skempi_v2.csv"
OUT = ROOT / "results/phase6/numbering_audit_v2"

if OUT.exists() and any(OUT.iterdir()):
    raise RuntimeError(f"Output exists; preserve it: {OUT}")

OUT.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT / "p6_skempi_coordinate_crosswalk.csv"
OUT_JSON = OUT / "p6_skempi_coordinate_crosswalk_summary.json"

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
    m = MUT_RE.fullmatch(str(token).strip())
    if not m:
        return None
    wt, chain, position, mutant = m.groups()
    return wt, chain, int(position), mutant


def split_mutations(value):
    return [
        x.strip()
        for x in str(value).split(",")
        if x.strip()
    ]


def values(cif, key):
    x = cif.get(key, [])
    return x if isinstance(x, list) else ([] if x is None else [x])


def parse_int(value):
    try:
        return int(float(str(value).strip()))
    except (ValueError, TypeError):
        return None


def load_author_coordinates(path):
    cif = MMCIF2Dict(str(path))

    columns = [
        values(cif, "_atom_site.group_PDB"),
        values(cif, "_atom_site.auth_asym_id"),
        values(cif, "_atom_site.auth_seq_id"),
        values(cif, "_atom_site.pdbx_PDB_ins_code"),
        values(cif, "_atom_site.auth_comp_id"),
    ]

    if len({len(x) for x in columns}) != 1:
        raise RuntimeError(
            f"Atom-site column lengths disagree: {path}"
        )

    residues = defaultdict(set)

    for group, chain, position, insertion, residue_name in zip(*columns):
        if group != "ATOM":
            continue

        position = parse_int(position)
        if position is None:
            continue

        insertion = (
            "" if str(insertion).strip() in {"", ".", "?"}
            else str(insertion).strip()
        )

        aa = AA3_TO_1.get(str(residue_name).upper())
        if aa:
            residues[(str(chain).strip(), position, insertion)].add(aa)

    return residues


def check_candidate(residues, candidate):
    parsed = parse_mutation(candidate)
    if parsed is None:
        return "CANDIDATE_PARSE_ERROR", ""

    wt, chain, position, mutant = parsed
    exact = residues.get((chain, position, ""), set())

    if wt in exact:
        return "WT_COORDINATE_MATCH", "|".join(sorted(exact))

    if exact:
        return (
            "WT_COORDINATE_MISMATCH",
            "|".join(sorted(exact)),
        )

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
        return "INSERTION_CODE_REQUIRES_REVIEW", detail

    return "COORDINATE_RESIDUE_NOT_FOUND", ""


# ---------------------------------------------------------
# Load exact training cohort.
# ---------------------------------------------------------
train = extract_single_mutation_effects(DEFAULT_DB).copy()

if len(train) != 218:
    raise RuntimeError(f"Expected 218 training records, found {len(train)}")

required_train = {
    "raw_id", "complex_id", "if30_group", "mutation",
    "chain", "position", "wt_aa", "mut_aa",
}
if not required_train.issubset(train.columns):
    raise RuntimeError(
        f"Training fields missing: {required_train - set(train.columns)}"
    )

# ---------------------------------------------------------
# Parse SKEMPI mutation pairs without breaking pair alignment.
# ---------------------------------------------------------
skempi = pd.read_csv(
    SK_PATH,
    sep=";",
    dtype=str,
    keep_default_na=False,
    skipinitialspace=True,
)
skempi.columns = skempi.columns.str.strip()

required_sk = {
    "#Pdb", "Mutation(s)_PDB", "Mutation(s)_cleaned"
}
if not required_sk.issubset(skempi.columns):
    raise RuntimeError(
        f"SKEMPI fields missing: {required_sk - set(skempi.columns)}"
    )

# Key: (PDB, source mutation token)
# Value: candidates in original PDB mutation numbering.
crosswalk = defaultdict(list)
rejected = []

for row_idx, row in skempi.iterrows():
    pdb = row["#Pdb"].strip().upper()

    original_list = split_mutations(row["Mutation(s)_PDB"])
    cleaned_list = split_mutations(row["Mutation(s)_cleaned"])

    if len(original_list) != len(cleaned_list):
        rejected.append({
            "skempi_row": row_idx + 2,
            "pdb": pdb,
            "reason": "MUTATION_LIST_LENGTH_MISMATCH",
        })
        continue

    for original, cleaned in zip(original_list, cleaned_list):
        original_parts = parse_mutation(original)
        cleaned_parts = parse_mutation(cleaned)

        if original_parts is None or cleaned_parts is None:
            rejected.append({
                "skempi_row": row_idx + 2,
                "pdb": pdb,
                "original": original,
                "cleaned": cleaned,
                "reason": "UNPARSEABLE_MUTATION",
            })
            continue

        # Verify that both labels describe the same biological change.
        if (
            original_parts[0],
            original_parts[1],
            original_parts[3],
        ) != (
            cleaned_parts[0],
            cleaned_parts[1],
            cleaned_parts[3],
        ):
            rejected.append({
                "skempi_row": row_idx + 2,
                "pdb": pdb,
                "original": original,
                "cleaned": cleaned,
                "reason": "BIOLOGICAL_MUTATION_MISMATCH",
            })
            continue

        evidence = {
            "skempi_row": row_idx + 2,
            "original_pdb_mutation": original,
            "cleaned_mutation": cleaned,
        }

        # A training token matching original numbering.
        crosswalk[(pdb, original)].append({
            **evidence,
            "source_match_field": "Mutation(s)_PDB",
            "candidate": original,
        })

        # A training token matching cleaned numbering maps to original.
        crosswalk[(pdb, cleaned)].append({
            **evidence,
            "source_match_field": "Mutation(s)_cleaned",
            "candidate": original,
        })


# ---------------------------------------------------------
# Load coordinate files on demand.
# ---------------------------------------------------------
coordinate_cache = {}

def get_coordinates(pdb):
    if pdb not in coordinate_cache:
        path = STRUCT / f"{pdb.lower()}.cif"
        if not path.exists():
            raise FileNotFoundError(path)

        coordinate_cache[pdb] = {
            "residues": load_author_coordinates(path),
            "path": path,
        }
    return coordinate_cache[pdb]


# ---------------------------------------------------------
# Resolve each training mutation.
# ---------------------------------------------------------
results = []

for train_idx, row in train.iterrows():
    complex_id = str(row["complex_id"])
    parts = complex_id.split("_")

    if len(parts) != 3:
        raise RuntimeError(f"Malformed complex identifier: {complex_id}")

    pdb = parts[0].upper()
    partner_chains = set(parts[1] + parts[2])

    token = str(row["mutation"]).strip()
    parsed = parse_mutation(token)

    if parsed is None:
        raise RuntimeError(f"Unparseable training mutation: {token}")

    wt, source_chain, source_position, mutant = parsed

    if (
        wt != str(row["wt_aa"]).strip().upper()
        or mutant != str(row["mut_aa"]).strip().upper()
        or source_chain != str(row["chain"]).strip()
        or source_position != parse_int(row["position"])
    ):
        raise RuntimeError(
            f"Training mutation fields disagree: "
            f"raw_id={row['raw_id']} mutation={token}"
        )

    coordinate_info = get_coordinates(pdb)
    residues = coordinate_info["residues"]

    evidence_entries = crosswalk.get((pdb, token), [])
    candidates = {}

    for evidence in evidence_entries:
        candidate = evidence["candidate"]
        candidate_parts = parse_mutation(candidate)

        if candidate_parts is None:
            continue

        c_wt, c_chain, c_pos, c_mut = candidate_parts

        if (c_wt, c_mut) != (wt, mutant):
            continue

        if c_chain not in partner_chains:
            continue

        candidate_key = candidate
        candidates.setdefault(candidate_key, []).append(evidence)

    candidate_results = []

    for candidate, evidence_list in sorted(candidates.items()):
        coordinate_status, observed = check_candidate(
            residues, candidate
        )

        candidate_results.append({
            "candidate": candidate,
            "coordinate_status": coordinate_status,
            "observed_aa": observed,
            "evidence": evidence_list,
        })

    passing = [
        c for c in candidate_results
        if c["coordinate_status"] == "WT_COORDINATE_MATCH"
    ]

    if len(passing) == 1:
        chosen = passing[0]
        status = "SKEMPI_CROSSWALK_AND_COORDINATE_CONFIRMED"
        mapped = chosen["candidate"]
        match_fields = sorted({
            e["source_match_field"]
            for e in chosen["evidence"]
        })
    elif len(passing) > 1:
        status = "AMBIGUOUS_MULTIPLE_VALID_CROSSWALKS"
        mapped = ""
        match_fields = []
    elif candidate_results:
        status = "SKEMPI_CANDIDATES_FAIL_COORDINATE_CHECK"
        mapped = ""
        match_fields = []
    else:
        # Direct author-coordinate check is informative but is not
        # treated as independent SKEMPI crosswalk evidence.
        direct_status, direct_observed = check_candidate(
            residues, token
        )

        if direct_status == "WT_COORDINATE_MATCH":
            status = "DIRECT_AUTHOR_COORDINATE_MATCH_NO_SKEMPI_PAIR"
            mapped = token
        else:
            status = "NO_EXACT_SKEMPI_PAIR_OR_DIRECT_COORDINATE_MATCH"
            mapped = ""

        match_fields = []

    results.append({
        "training_row_index": int(train_idx),
        "raw_id": str(row["raw_id"]),
        "complex_id": complex_id,
        "pdb_id": pdb,
        "if30_group": str(row["if30_group"]),
        "source_mutation": token,
        "source_chain": source_chain,
        "source_position": source_position,
        "expected_wt": wt,
        "mutant": mutant,
        "skempi_match_fields": "|".join(match_fields),
        "candidate_count": len(candidate_results),
        "candidate_details": json.dumps(candidate_results),
        "mapped_coordinate_mutation": mapped,
        "status": status,
        "structure_file": str(coordinate_info["path"]),
    })

result = pd.DataFrame(results)
result.to_csv(OUT_CSV, index=False)

status_counts = result["status"].value_counts().to_dict()

per_complex = {}
for complex_id, group in result.groupby("complex_id"):
    per_complex[complex_id] = {
        "records": len(group),
        "status_counts": group["status"].value_counts().to_dict(),
    }

summary = {
    "status": (
        "PASS" if (
            result["status"].isin([
                "SKEMPI_CROSSWALK_AND_COORDINATE_CONFIRMED",
                "DIRECT_AUTHOR_COORDINATE_MATCH_NO_SKEMPI_PAIR",
            ]).all()
        ) else "REVIEW_REQUIRED"
    ),
    "training_records": len(result),
    "complexes": int(result["complex_id"].nunique()),
    "if30_groups": int(result["if30_group"].nunique()),
    "status_counts": status_counts,
    "per_complex": per_complex,
    "rejected_skempi_pairs": len(rejected),
    "training_database_sha256": sha256(Path(DEFAULT_DB)),
    "skempi_file_sha256": sha256(SK_PATH),
    "coordinate_file_sha256": {
        str(x["path"]): sha256(x["path"])
        for x in coordinate_cache.values()
    },
    "nm_data_used": False,
    "model_fitted": False,
    "output_csv": str(OUT_CSV),
    "output_csv_sha256": sha256(OUT_CSV),
}

OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

pd.DataFrame(rejected).to_csv(
    OUT / "rejected_skempi_pairs.csv", index=False
)

print("\n========== P6 SKEMPI/COORDINATE CROSSWALK ==========")
print("Records:", len(result))
print("Complexes:", result["complex_id"].nunique())
print("IF30 groups:", result["if30_group"].nunique())

print("\nSTATUS COUNTS:")
for status, count in status_counts.items():
    print(f"  {status}: {count}")

print("\nPER-COMPLEX RESULTS:")
for complex_id, info in per_complex.items():
    print(f"\n{complex_id}: {info['records']}")
    for status, count in info["status_counts"].items():
        print(f"  {status}: {count}")

print("\nUNRESOLVED EXAMPLES:")
unresolved = result[
    ~result["status"].isin([
        "SKEMPI_CROSSWALK_AND_COORDINATE_CONFIRMED",
        "DIRECT_AUTHOR_COORDINATE_MATCH_NO_SKEMPI_PAIR",
    ])
]

cols = [
    "raw_id", "complex_id", "source_mutation",
    "source_chain", "source_position", "status",
    "candidate_details",
]
print(unresolved[cols].head(30).to_string(index=False))

print("\nOUTPUTS:")
print(OUT_CSV)
print(OUT_JSON)
print("\nNo training labels modified. No NM data used. No model fitted.")
