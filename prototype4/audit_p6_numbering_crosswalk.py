from pathlib import Path
from collections import Counter, defaultdict
import json
import hashlib

import pandas as pd
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from prototype4.phase5_predictive_extensions import (
    DEFAULT_DB,
    extract_single_mutation_effects,
)

ROOT = Path("prototype4")
STRUCT = ROOT / "data/structures/mmcif"
OUT = ROOT / "results/phase6/numbering_audit_v1"

if OUT.exists() and any(OUT.iterdir()):
    raise RuntimeError(f"Output exists; preserve it: {OUT}")
OUT.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT / "p6_training_numbering_crosswalk.csv"
OUT_JSON = OUT / "p6_training_numbering_crosswalk_summary.json"

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}

NUMBER_FIELDS = [
    "auth_seq_num",
    "pdb_seq_num",
    "ndb_seq_num",
    "seq_id",
]

CHAIN_FIELDS = ["pdb_strand_id", "asym_id"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def values(cif, key):
    x = cif.get(key, [])
    return x if isinstance(x, list) else ([] if x is None else [x])


def integer(value):
    try:
        return int(float(str(value).strip()))
    except (ValueError, TypeError):
        return None


def chain_aliases(value):
    value = str(value).strip()
    if value in {"", ".", "?"}:
        return set()
    return {x.strip() for x in value.split(",") if x.strip()}


def amino_acids(row):
    result = set()
    for field in ["mon_id", "auth_mon_id", "pdb_mon_id"]:
        value = str(row.get(field, "")).strip().upper()
        if value in AA3_TO_1:
            result.add(AA3_TO_1[value])
    return result


def load_cif_crosswalk(path):
    cif = MMCIF2Dict(str(path))

    scheme_fields = [
        "asym_id",
        "entity_id",
        "seq_id",
        "mon_id",
        "ndb_seq_num",
        "pdb_seq_num",
        "auth_seq_num",
        "pdb_strand_id",
        "pdb_ins_code",
        "auth_mon_id",
        "pdb_mon_id",
    ]

    scheme = {}
    for field in scheme_fields:
        scheme[field] = values(
            cif, f"_pdbx_poly_seq_scheme.{field}"
        )

    lengths = {len(x) for x in scheme.values()}
    if len(lengths) != 1:
        raise RuntimeError(
            f"Polymer scheme column mismatch in {path}: {lengths}"
        )

    scheme_rows = []
    n = next(iter(lengths))

    for i in range(n):
        row = {k: v[i] for k, v in scheme.items()}
        row["_row"] = i
        row["_aa"] = amino_acids(row)
        row["_auth_chains"] = chain_aliases(row["pdb_strand_id"])
        row["_label_chain"] = str(row["asym_id"]).strip()
        row["_auth_position"] = integer(row["auth_seq_num"])
        row["_insertion"] = (
            "" if str(row["pdb_ins_code"]).strip() in {"", ".", "?"}
            else str(row["pdb_ins_code"]).strip()
        )
        scheme_rows.append(row)

    # Actual resolved coordinate residues, indexed by author numbering.
    atom_fields = {
        "group": "_atom_site.group_PDB",
        "chain": "_atom_site.auth_asym_id",
        "position": "_atom_site.auth_seq_id",
        "insertion": "_atom_site.pdbx_PDB_ins_code",
        "resname": "_atom_site.auth_comp_id",
    }

    atom_data = {
        name: values(cif, key)
        for name, key in atom_fields.items()
    }

    atom_lengths = {len(x) for x in atom_data.values()}
    if len(atom_lengths) != 1:
        raise RuntimeError(
            f"Atom-site column mismatch in {path}: {atom_lengths}"
        )

    observed = defaultdict(set)

    for group, chain, position, insertion, resname in zip(
        atom_data["group"],
        atom_data["chain"],
        atom_data["position"],
        atom_data["insertion"],
        atom_data["resname"],
    ):
        if group != "ATOM":
            continue

        pos = integer(position)
        if pos is None:
            continue

        ins = (
            "" if str(insertion).strip() in {"", ".", "?"}
            else str(insertion).strip()
        )

        aa = AA3_TO_1.get(str(resname).upper())
        if aa:
            observed[(str(chain).strip(), pos, ins)].add(aa)

    return scheme_rows, observed


train = extract_single_mutation_effects(DEFAULT_DB).copy()

if len(train) != 218:
    raise RuntimeError(f"Expected 218 records; found {len(train)}")

required = {
    "complex_id", "if30_group", "raw_id",
    "mutation", "chain", "position", "wt_aa", "mut_aa",
}
missing = required - set(train.columns)
if missing:
    raise RuntimeError(f"Missing training columns: {sorted(missing)}")

cache = {}
results = []

for index, row in train.iterrows():
    complex_id = str(row["complex_id"])
    parts = complex_id.split("_")

    if len(parts) != 3:
        raise RuntimeError(f"Malformed complex ID: {complex_id}")

    pdb = parts[0].upper()
    chain = str(row["chain"]).strip()
    position = integer(row["position"])
    expected_wt = str(row["wt_aa"]).strip().upper()

    record = {
        "training_row_id": int(index),
        "raw_id": str(row["raw_id"]),
        "complex_id": complex_id,
        "pdb_id": pdb,
        "if30_group": str(row["if30_group"]),
        "mutation": str(row["mutation"]),
        "source_chain": chain,
        "source_position": position,
        "expected_wt": expected_wt,
    }

    if position is None:
        record["status"] = "INVALID_SOURCE_POSITION"
        results.append(record)
        continue

    path = STRUCT / f"{pdb.lower()}.cif"

    if not path.exists():
        record["status"] = "STRUCTURE_FILE_MISSING"
        results.append(record)
        continue

    if pdb not in cache:
        cache[pdb] = load_cif_crosswalk(path)

    scheme_rows, observed = cache[pdb]

    candidates = []
    chain_was_seen = False
    position_was_seen = False

    for scheme_row in scheme_rows:
        auth_chains = scheme_row["_auth_chains"]
        label_chain = scheme_row["_label_chain"]

        # Source mutation chain may be either author or label ID.
        source_is_author_chain = chain in auth_chains
        source_is_label_chain = chain == label_chain

        if not (source_is_author_chain or source_is_label_chain):
            continue

        chain_was_seen = True

        for number_field in NUMBER_FIELDS:
            scheme_position = integer(scheme_row[number_field])

            if scheme_position != position:
                continue

            position_was_seen = True
            aa_set = scheme_row["_aa"]
            author_position = scheme_row["_auth_position"]

            if source_is_author_chain:
                author_chains = {chain}
                chain_interpretation = "AUTHOR_CHAIN"
            else:
                author_chains = auth_chains
                chain_interpretation = "LABEL_CHAIN"

            for author_chain in sorted(author_chains):
                key = (
                    author_chain,
                    author_position,
                    scheme_row["_insertion"],
                )

                coordinate_aa = observed.get(key, set())

                if expected_wt in aa_set:
                    sequence_status = "WT_MATCH"
                elif aa_set:
                    sequence_status = (
                        "SCHEME_WT_MISMATCH:"
                        + "|".join(sorted(aa_set))
                    )
                else:
                    sequence_status = "UNKNOWN_SCHEME_RESIDUE"

                if expected_wt in coordinate_aa:
                    coordinate_status = "COORDINATE_WT_MATCH"
                elif coordinate_aa:
                    coordinate_status = (
                        "COORDINATE_WT_MISMATCH:"
                        + "|".join(sorted(coordinate_aa))
                    )
                else:
                    coordinate_status = "COORDINATE_UNRESOLVED"

                candidates.append({
                    "numbering_field": number_field,
                    "chain_interpretation": chain_interpretation,
                    "label_chain": label_chain,
                    "author_chain": author_chain,
                    "author_position": author_position,
                    "insertion_code": scheme_row["_insertion"],
                    "scheme_amino_acids": "|".join(sorted(aa_set)),
                    "coordinate_amino_acids": "|".join(
                        sorted(coordinate_aa)
                    ),
                    "sequence_status": sequence_status,
                    "coordinate_status": coordinate_status,
                    "scheme_row": scheme_row["_row"],
                })

    # Keep candidates at the exact input position, but deduplicate
    # candidates that resolve to the same author coordinate.
    candidate_keys = {
        (
            c["author_chain"],
            c["author_position"],
            c["insertion_code"],
        )
        for c in candidates
        if c["author_position"] is not None
    }

    confirmed = {
        key for key in candidate_keys
        if expected_wt in observed.get(key, set())
    }

    sequence_confirmed = {
        (
            c["author_chain"],
            c["author_position"],
            c["insertion_code"],
        )
        for c in candidates
        if c["sequence_status"] == "WT_MATCH"
        and c["author_position"] is not None
    }

    if len(confirmed) == 1:
        mapped_chain, mapped_pos, mapped_ins = next(iter(confirmed))
        status = "MAPPED_WT_AND_COORDINATES"
        mapped_mutation = (
            f"{expected_wt}{mapped_chain}{mapped_pos}"
            f"{row['mut_aa']}"
        )
    elif len(confirmed) > 1:
        status = "AMBIGUOUS_MULTIPLE_COORDINATE_MAPPINGS"
        mapped_chain = ""
        mapped_pos = ""
        mapped_ins = ""
        mapped_mutation = ""
    elif len(sequence_confirmed) == 1:
        mapped_chain, mapped_pos, mapped_ins = next(
            iter(sequence_confirmed)
        )
        status = "POLYMER_WT_MATCH_BUT_COORDINATES_UNRESOLVED"
        mapped_mutation = (
            f"{expected_wt}{mapped_chain}{mapped_pos}"
            f"{row['mut_aa']}"
        )
    elif candidates:
        status = "NUMBERING_CANDIDATES_WITH_WT_MISMATCH"
        mapped_chain = ""
        mapped_pos = ""
        mapped_ins = ""
        mapped_mutation = ""
    elif not chain_was_seen:
        status = "SOURCE_CHAIN_NOT_IN_POLYMER_SCHEME"
        mapped_chain = ""
        mapped_pos = ""
        mapped_ins = ""
        mapped_mutation = ""
    elif not position_was_seen:
        status = "NO_NUMBERING_FIELD_MATCH_AT_SOURCE_POSITION"
        mapped_chain = ""
        mapped_pos = ""
        mapped_ins = ""
        mapped_mutation = ""
    else:
        status = "UNRESOLVED"
        mapped_chain = ""
        mapped_pos = ""
        mapped_ins = ""
        mapped_mutation = ""

    record.update({
        "status": status,
        "mapped_author_chain": mapped_chain,
        "mapped_author_position": mapped_pos,
        "mapped_insertion_code": mapped_ins,
        "mapped_coordinate_mutation": mapped_mutation,
        "candidate_count": len(candidates),
        "candidate_author_coordinates": "|".join(
            sorted({
                f'{c["author_chain"]}:{c["author_position"]}'
                f'{c["insertion_code"]}'
                for c in candidates
            })
        ),
        "candidate_numbering_fields": "|".join(
            sorted({c["numbering_field"] for c in candidates})
        ),
        "candidate_details": json.dumps(candidates),
    })

    results.append(record)

df = pd.DataFrame(results)
df.to_csv(OUT_CSV, index=False)

status_counts = df["status"].value_counts().to_dict()

per_complex = {}
for complex_id, group in df.groupby("complex_id"):
    per_complex[complex_id] = {
        "records": len(group),
        "status_counts": group["status"].value_counts().to_dict(),
    }

field_counts = Counter()
for value in df["candidate_numbering_fields"].fillna(""):
    for field in value.split("|"):
        if field:
            field_counts[field] += 1

summary = {
    "status": (
        "PASS" if (
            status_counts.get("MAPPED_WT_AND_COORDINATES", 0) == 218
        ) else "REVIEW_REQUIRED"
    ),
    "training_records": len(df),
    "complexes": int(df["complex_id"].nunique()),
    "if30_groups": int(df["if30_group"].nunique()),
    "status_counts": status_counts,
    "numbering_fields_producing_candidates": dict(field_counts),
    "per_complex": per_complex,
    "training_database": str(DEFAULT_DB),
    "training_database_sha256": sha256(Path(DEFAULT_DB)),
    "source_structures_used": {
        pdb: sha256(STRUCT / f"{pdb.lower()}.cif")
        for pdb in sorted(df["pdb_id"].unique())
        if (STRUCT / f"{pdb.lower()}.cif").exists()
    },
    "nm_data_used": False,
    "model_fitted": False,
    "output_csv": str(OUT_CSV),
    "output_csv_sha256": sha256(OUT_CSV),
}

OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

print("\n========== P6 TRAINING NUMBERING CROSSWALK ==========")
print("Records:", len(df))
print("Complexes:", df["complex_id"].nunique())
print("IF30 groups:", df["if30_group"].nunique())

print("\nNUMBERING-FIELD CANDIDATE COUNTS:")
for field, count in field_counts.items():
    print(f"  {field}: {count}")

print("\nGLOBAL STATUS:")
for status, count in status_counts.items():
    print(f"  {status}: {count}")

print("\nPER-COMPLEX STATUS:")
for complex_id, info in per_complex.items():
    print(f"\n{complex_id}: {info['records']}")
    for status, count in info["status_counts"].items():
        print(f"  {status}: {count}")

print("\nUNRESOLVED EXAMPLES:")
bad = df[df["status"] != "MAPPED_WT_AND_COORDINATES"]
cols = [
    "raw_id", "complex_id", "mutation", "source_chain",
    "source_position", "expected_wt", "status",
    "candidate_author_coordinates", "candidate_numbering_fields",
]
print(bad[cols].head(50).to_string(index=False))

print("\nOUTPUTS:")
print(OUT_CSV)
print(OUT_JSON)
print("\nNo model fitted. No NM data used. Source database unchanged.")
