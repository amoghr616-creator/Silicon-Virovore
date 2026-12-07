from pathlib import Path
from collections import defaultdict
import hashlib
import json
import re

import pandas as pd
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path("prototype4")
AUDIT = ROOT / "results/phase5/v5h_schema_audit"
STRUCT = ROOT / "data/structures/mmcif"

NM_PATH = AUDIT / "NM_single_chain_normalized.csv"
SK_PATH = ROOT / "data/source/skempi_v2.csv"
CORRECTION_PATH = AUDIT / "NM_single_chain_correction_audit.json"

OUT_DIR = AUDIT / "normalized_v2_rebuild"
OUT_CSV = OUT_DIR / "nm_structure_residue_validation.csv"
OUT_JSON = OUT_DIR / "nm_structure_residue_validation_manifest.json"

if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
    raise RuntimeError(
        f"Output directory is not empty: {OUT_DIR}. "
        "Preserve existing results; choose a fresh output directory."
    )
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
        raise ValueError(f"Invalid mutation notation: {token!r}")
    wt, chain, position, mutant = m.groups()
    return wt, chain, int(position), mutant


def list_value(x):
    return x if isinstance(x, list) else ([] if x is None else [x])


# ---------------------------------------------------------
# 1. Load normalized NM records. Mutation_normalized is
#    the only canonical mutation field used downstream.
# ---------------------------------------------------------
nm = pd.read_csv(NM_PATH, dtype=str, keep_default_na=False)
nm.columns = nm.columns.str.strip()

required_nm = {
    "source_excel_row",
    "Protein",
    "Mutation",
    "Mutation_original",
    "Mutation_normalized",
    "EXP",
}
if not required_nm.issubset(nm.columns):
    raise RuntimeError(
        f"NM columns missing: {required_nm - set(nm.columns)}"
    )

nm["source_mutation_original"] = nm["Mutation_original"]
nm["canonical_mutation"] = nm["Mutation_normalized"].str.strip()

if len(nm) != 242:
    raise RuntimeError(f"Expected 242 NM records; found {len(nm)}")

if nm["canonical_mutation"].eq("").any():
    raise RuntimeError("Empty canonical mutation label.")

if nm.duplicated(["Protein", "canonical_mutation"]).any():
    raise RuntimeError("Canonical mutation keys are not unique.")

for token in nm["canonical_mutation"]:
    parse_mutation(token)

# Independently verify that the five audited corrections exist.
correction_audit = json.loads(CORRECTION_PATH.read_text())

if correction_audit.get("status") != "PASS":
    raise RuntimeError("Prior normalization correction audit did not PASS.")

if correction_audit.get("corrections_applied") != 5:
    raise RuntimeError("Expected five prior chain-label corrections.")

correction_expected = {
    ("1DVF_AB_CD", "YB32A", "YA32A"),
    ("1DVF_AB_CD", "YC49A", "YA49A"),
    ("1VFB_AB_C", "YB32A", "YA32A"),
    ("1VFB_AB_C", "YB32F", "YA32F"),
    ("2DQJ_HL_Y", "YH50F", "YL50F"),
}

correction_observed = set()

for _, row in nm.iterrows():
    original = row["Mutation_original"].strip()
    canonical = row["Mutation_normalized"].strip()
    if original != canonical:
        correction_observed.add(
            (row["Protein"], original, canonical)
        )

if correction_observed != correction_expected:
    raise RuntimeError(
        "The five canonical corrections do not match the audited set.\n"
        f"Observed: {sorted(correction_observed)}"
    )

# ---------------------------------------------------------
# 2. Build pairwise SKEMPI original/cleaned mutation maps.
# ---------------------------------------------------------
sk = pd.read_csv(
    SK_PATH,
    sep=";",
    dtype=str,
    keep_default_na=False,
    skipinitialspace=True,
)
sk.columns = sk.columns.str.strip()

required_sk = {
    "#Pdb", "Mutation(s)_PDB", "Mutation(s)_cleaned"
}
if not required_sk.issubset(sk.columns):
    raise RuntimeError(
        f"SKEMPI columns missing: {required_sk - set(sk.columns)}"
    )


def split_tokens(value):
    return [x.strip() for x in str(value).split(",") if x.strip()]


original_to_clean = defaultdict(set)
clean_to_original = defaultdict(set)
identity_pairs = defaultdict(list)
rejected_pairs = []

usable_pairs = 0

for idx, row in sk.iterrows():
    protein = row["#Pdb"].strip()
    original_tokens = split_tokens(row["Mutation(s)_PDB"])
    cleaned_tokens = split_tokens(row["Mutation(s)_cleaned"])

    if len(original_tokens) != len(cleaned_tokens):
        rejected_pairs.append({
            "source_row": idx + 2,
            "Protein": protein,
            "reason": "MUTATION_LIST_LENGTH_MISMATCH",
        })
        continue

    for original, cleaned in zip(original_tokens, cleaned_tokens):
        try:
            o = parse_mutation(original)
            c = parse_mutation(cleaned)
        except ValueError:
            rejected_pairs.append({
                "source_row": idx + 2,
                "Protein": protein,
                "original": original,
                "cleaned": cleaned,
                "reason": "UNPARSEABLE_MUTATION",
            })
            continue

        if (o[0], o[1], o[3]) != (c[0], c[1], c[3]):
            rejected_pairs.append({
                "source_row": idx + 2,
                "Protein": protein,
                "original": original,
                "cleaned": cleaned,
                "reason": "BIOLOGICAL_MUTATION_MISMATCH",
            })
            continue

        original_to_clean[(protein, original)].add(cleaned)
        clean_to_original[(protein, cleaned)].add(original)

        if original == cleaned:
            identity_pairs[(protein, original)].append(idx + 2)

        usable_pairs += 1

# ---------------------------------------------------------
# 3. Load author-coordinate residues from the relevant CIF.
# ---------------------------------------------------------
structure_cache = {}


def load_structure(path):
    cif = MMCIF2Dict(str(path))

    fields = [
        "_atom_site.group_PDB",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.auth_comp_id",
    ]

    cols = [list_value(cif.get(k)) for k in fields]

    if len({len(x) for x in cols}) != 1:
        raise RuntimeError(
            f"Inconsistent atom_site fields in {path}"
        )

    residues = defaultdict(set)

    for group, chain, pos, insertion, resname in zip(*cols):
        if group != "ATOM":
            continue

        try:
            pos = int(pos)
        except (ValueError, TypeError):
            continue

        insertion = (
            "" if insertion in ("", ".", "?") else str(insertion)
        )
        aa = AA3_TO_1.get(str(resname).upper(), "?")
        residues[(str(chain), pos, insertion)].add(aa)

    return residues


def inspect_coordinate(protein, mutation):
    wt, chain, pos, mutant = parse_mutation(mutation)
    pdb = protein[:4].lower()
    path = STRUCT / f"{pdb}.cif"

    if not path.exists():
        return "STRUCTURE_FILE_MISSING", "", str(path)

    if pdb not in structure_cache:
        structure_cache[pdb] = load_structure(path)

    residues = structure_cache[pdb]
    observed = residues.get((chain, pos, ""), set())

    if not observed:
        insertion_matches = {
            (ins, aa)
            for (ch, p, ins), aas in residues.items()
            if ch == chain and p == pos
            for aa in aas
        }

        if insertion_matches:
            detail = "|".join(
                f"{ins or '<blank>'}:{aa}"
                for ins, aa in sorted(insertion_matches)
            )
            return "POSITION_HAS_INSERTION_CODE", detail, str(path)

        return "RESIDUE_NOT_FOUND", "", str(path)

    observed_text = "|".join(sorted(observed))

    if "?" in observed:
        return "UNRECOGNIZED_RESIDUE", observed_text, str(path)

    if wt not in observed:
        return "WT_RESIDUE_MISMATCH", observed_text, str(path)

    return "WT_RESIDUE_CONFIRMED", observed_text, str(path)


# ---------------------------------------------------------
# 4. Resolve each canonical NM mutation to coordinate form.
# ---------------------------------------------------------
results = []

for _, row in nm.iterrows():
    protein = row["Protein"].strip()
    canonical = row["canonical_mutation"]
    original = row["source_mutation_original"]

    wt, chain, pos, mutant = parse_mutation(canonical)
    key = (protein, canonical)

    candidate = None
    evidence = None

    # Special, independently audited 1BXI source convention.
    if protein == "1BXI_A_B":
        candidate = f"{wt}{chain}{pos + 2}{mutant}"
        evidence = "BENEDIX_PUBLICATION_NUMBERING_PLUS2"

    elif identity_pairs.get(key):
        candidate = canonical
        evidence = "SKEMPI_IDENTITY_PAIR"

    elif clean_to_original.get(key):
        candidates = sorted(clean_to_original[key])

        if len(candidates) != 1:
            results.append({
                **row.to_dict(),
                "coordinate_mutation": "",
                "mapping_evidence": "SKEMPI_CLEANED_TO_ORIGINAL",
                "candidate_count": len(candidates),
                "validation_status": "AMBIGUOUS_SKEMPI_CROSSWALK",
                "observed_structure_residue": "",
                "structure_file": "",
            })
            continue

        candidate = candidates[0]
        evidence = "SKEMPI_CLEANED_TO_ORIGINAL"

    elif original_to_clean.get(key):
        # This NM notation matches original PDB numbering.
        candidate = canonical
        evidence = "SKEMPI_ORIGINAL_PDB_FIELD"

    else:
        candidate = canonical
        evidence = "DIRECT_AUTHOR_COORDINATE_NO_SKEMPI_MATCH"

    try:
        c_wt, c_chain, c_pos, c_mutant = parse_mutation(candidate)
    except ValueError:
        results.append({
            **row.to_dict(),
            "coordinate_mutation": candidate,
            "mapping_evidence": evidence,
            "candidate_count": 1,
            "validation_status": "CANDIDATE_PARSE_ERROR",
            "observed_structure_residue": "",
            "structure_file": "",
        })
        continue

    if (c_wt, c_mutant) != (wt, mutant):
        results.append({
            **row.to_dict(),
            "coordinate_mutation": candidate,
            "mapping_evidence": evidence,
            "candidate_count": 1,
            "validation_status": "CROSSWALK_AMINO_ACID_MISMATCH",
            "observed_structure_residue": "",
            "structure_file": "",
        })
        continue

    status, observed, structure_file = inspect_coordinate(
        protein, candidate
    )

    if status == "WT_RESIDUE_CONFIRMED":
        if evidence == "SKEMPI_IDENTITY_PAIR":
            final_status = "VALIDATED_SKEMPI_IDENTITY_AND_STRUCTURE"
        elif evidence in {
            "SKEMPI_CLEANED_TO_ORIGINAL",
            "SKEMPI_ORIGINAL_PDB_FIELD",
        }:
            final_status = "VALIDATED_SKEMPI_CROSSWALK_AND_STRUCTURE"
        elif evidence == "BENEDIX_PUBLICATION_NUMBERING_PLUS2":
            final_status = (
                "VALIDATED_PUBLISHED_SOURCE_CROSSWALK_AND_STRUCTURE"
            )
        else:
            final_status = (
                "VALIDATED_STRUCTURE_ONLY_NO_SKEMPI_MATCH"
            )
    else:
        final_status = status

    results.append({
        **row.to_dict(),
        "coordinate_mutation": candidate,
        "coordinate_chain": c_chain,
        "coordinate_position": c_pos,
        "mapping_evidence": evidence,
        "candidate_count": 1,
        "validation_status": final_status,
        "observed_structure_residue": observed,
        "structure_file": structure_file,
    })

result = pd.DataFrame(results)

# ---------------------------------------------------------
# 5. Enforce chain-specific uniqueness and create manifest.
# ---------------------------------------------------------
if len(result) != 242:
    raise RuntimeError(
        f"Rebuilt mapping has {len(result)} rows, expected 242."
    )

valid_statuses = {
    "VALIDATED_SKEMPI_IDENTITY_AND_STRUCTURE",
    "VALIDATED_SKEMPI_CROSSWALK_AND_STRUCTURE",
    "VALIDATED_PUBLISHED_SOURCE_CROSSWALK_AND_STRUCTURE",
    "VALIDATED_STRUCTURE_ONLY_NO_SKEMPI_MATCH",
}

counts = result["validation_status"].value_counts().to_dict()
validated = result["validation_status"].isin(valid_statuses)

if result.loc[validated].duplicated(
    ["Protein", "coordinate_mutation"]
).any():
    raise RuntimeError(
        "Repeated coordinate mutation keys remain after normalization."
    )

# Explicitly verify the five corrected source rows survived as
# five distinct, corrected canonical mutation records.
corrected_rows = result[
    result["source_mutation_original"]
    != result["canonical_mutation"]
]

if len(corrected_rows) != 5:
    raise RuntimeError(
        f"Expected five corrected rows; found {len(corrected_rows)}"
    )

corrected_pass = corrected_rows["validation_status"].isin(valid_statuses)

result.to_csv(OUT_CSV, index=False)

manifest = {
    "audit": "NM normalized mutation-to-structure crosswalk rebuild",
    "status": "PASS" if validated.all() else "REVIEW_REQUIRED",
    "record_count": len(result),
    "canonical_mutation_column": "Mutation_normalized",
    "source_mutation_column_preserved": "Mutation_original",
    "source_excel_sha256": correction_audit["source_sha256"],
    "normalized_csv_sha256": sha256(NM_PATH),
    "skempi_sha256": sha256(SK_PATH),
    "structure_files": {
        pdb: sha256(STRUCT / f"{pdb}.cif")
        for pdb in sorted(result["Protein"].str[:4].str.lower().unique())
        if (STRUCT / f"{pdb}.cif").exists()
    },
    "skempi_usable_paired_mutation_records": usable_pairs,
    "skempi_rejected_pairs": len(rejected_pairs),
    "validation_status_counts": counts,
    "validated_records": int(validated.sum()),
    "unvalidated_records": int((~validated).sum()),
    "corrected_chain_rows": int(len(corrected_rows)),
    "corrected_chain_rows_validated": int(corrected_pass.sum()),
    "corrected_chain_mapping": corrected_rows[[
        "source_excel_row",
        "Protein",
        "source_mutation_original",
        "canonical_mutation",
        "coordinate_mutation",
        "validation_status",
    ]].to_dict(orient="records"),
    "source_workbook_modified": False,
    "output_csv": str(OUT_CSV),
    "output_csv_sha256": sha256(OUT_CSV),
}

OUT_JSON.write_text(json.dumps(manifest, indent=2) + "\n")

pd.DataFrame(rejected_pairs).to_csv(
    OUT_DIR / "skempi_rejected_pairs.csv", index=False
)

print("\n========== NORMALIZED MAPPING REBUILD ==========")
print("Canonical field:", "Mutation_normalized")
print("Source records:", len(nm))
print("Unique canonical mutation keys:", len(nm))
print("Corrected source rows:", len(corrected_rows))
print("Corrected rows structurally validated:", int(corrected_pass.sum()))
print("SKEMPI usable paired mutations:", usable_pairs)

print("\nVALIDATION STATUS:")
for status, count in counts.items():
    print(f"  {status}: {count}")

print("\nFIVE CORRECTED ROWS:")
print(
    corrected_rows[[
        "source_excel_row",
        "Protein",
        "source_mutation_original",
        "canonical_mutation",
        "coordinate_mutation",
        "validation_status",
    ]].to_string(index=False)
)

print("\nOVERALL STATUS:", manifest["status"])
print("Validated:", manifest["validated_records"], "/ 242")
print("Unvalidated:", manifest["unvalidated_records"])
print("\nOUTPUTS:")
print(OUT_CSV)
print(OUT_JSON)
print("\nSOURCE DATASETS UNCHANGED")
