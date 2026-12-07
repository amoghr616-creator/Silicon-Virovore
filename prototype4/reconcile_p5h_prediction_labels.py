from pathlib import Path
import hashlib
import json
import re

import pandas as pd

ROOT = Path("prototype4")
AUDIT = ROOT / "results/phase5/v5h_schema_audit"
RESULTS = ROOT / "results/phase5/v5h_nm_external_onepass"

NM_PATH = AUDIT / "NM_single_chain_normalized.csv"
MAP_PATH = (
    AUDIT / "normalized_v2_rebuild/"
    "nm_structure_residue_validation.csv"
)
OLD_PATH = RESULTS / "nm_external_predictions.csv"

OUT_PATH = RESULTS / "nm_external_predictions_mapping_corrected.csv"
MANIFEST_PATH = RESULTS / "nm_external_predictions_mapping_corrected.json"

if OUT_PATH.exists() or MANIFEST_PATH.exists():
    raise RuntimeError(
        "Corrected output already exists. Preserve it; do not overwrite."
    )

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def parse_mutation(token):
    m = re.fullmatch(r"([A-Z])([A-Za-z0-9])(\d+)([A-Z])", str(token))
    if not m:
        raise ValueError(f"Invalid mutation: {token}")
    wt, chain, pos, mutant = m.groups()
    return wt, chain, int(pos), mutant

nm = pd.read_csv(NM_PATH, dtype=str, keep_default_na=False)
mapping = pd.read_csv(MAP_PATH, dtype=str, keep_default_na=False)
old = pd.read_csv(OLD_PATH, dtype=str, keep_default_na=False)

if not (len(nm) == len(mapping) == len(old) == 242):
    raise RuntimeError(
        f"Expected 242 rows in all inputs; got "
        f"NM={len(nm)}, mapping={len(mapping)}, predictions={len(old)}"
    )

# Verify row-by-row provenance. No merge and no duplicate collapse.
for i in range(242):
    expected_protein = nm.iloc[i]["Protein"].strip()
    expected_original = nm.iloc[i]["Mutation"].strip()
    expected_canonical = nm.iloc[i]["Mutation_normalized"].strip()
    expected_row = nm.iloc[i]["source_excel_row"].strip()

    if old.iloc[i]["Protein"].strip() != expected_protein:
        raise RuntimeError(f"Prediction Protein mismatch at row {i}")

    if old.iloc[i]["Mutation"].strip() != expected_original:
        raise RuntimeError(f"Prediction original mutation mismatch at row {i}")

    if mapping.iloc[i]["Protein"].strip() != expected_protein:
        raise RuntimeError(f"Mapping Protein mismatch at row {i}")

    if mapping.iloc[i]["canonical_mutation"].strip() != expected_canonical:
        raise RuntimeError(f"Canonical mutation mismatch at row {i}")

    if mapping.iloc[i]["source_excel_row"].strip() != expected_row:
        raise RuntimeError(f"Source Excel row mismatch at row {i}")

    status = mapping.iloc[i]["validation_status"]
    if not status.startswith("VALIDATED_"):
        raise RuntimeError(
            f"Unvalidated mapping at source row {expected_row}: {status}"
        )

# Verify the normalization did not change the substituted amino acids.
corrections = []

for i in range(242):
    original = nm.iloc[i]["Mutation_original"].strip()
    canonical = nm.iloc[i]["Mutation_normalized"].strip()

    old_parts = parse_mutation(original)
    new_parts = parse_mutation(canonical)

    if (old_parts[0], old_parts[3]) != (new_parts[0], new_parts[3]):
        raise RuntimeError(
            f"Normalization altered WT or mutant identity at row {i + 2}"
        )

    if original != canonical:
        corrections.append({
            "source_excel_row": nm.iloc[i]["source_excel_row"],
            "Protein": nm.iloc[i]["Protein"],
            "original_mutation": original,
            "canonical_mutation": canonical,
            "coordinate_mutation": mapping.iloc[i]["coordinate_mutation"],
        })

# Preserve all existing model and baseline outputs.
corrected = old.copy()

corrected["source_excel_row"] = nm["source_excel_row"].to_numpy()
corrected["Mutation_original"] = nm["Mutation_original"].to_numpy()
corrected["Mutation"] = nm["Mutation_normalized"].to_numpy()
corrected["coordinate_mutation"] = mapping["coordinate_mutation"].to_numpy()
corrected["mapping_evidence"] = mapping["mapping_evidence"].to_numpy()
corrected["mapping_validation_status"] = (
    mapping["validation_status"].to_numpy()
)

# Check that all coordinate identifiers are now unique.
if corrected.duplicated(
    ["Protein", "coordinate_mutation"]
).any():
    raise RuntimeError("Repeated canonical coordinate keys remain.")

# Verify all outcome and predictor columns were preserved exactly.
preserved = [
    "EXP",
    "experimental_high_impact",
    "P5H_probability",
    "Pred1",
    "Pred2",
    "CC/PBSA",
    "BeAtMuSiC",
    "FoldX",
]

for col in preserved:
    if col not in old.columns:
        raise RuntimeError(f"Missing original prediction column: {col}")

    before = pd.to_numeric(old[col], errors="raise").to_numpy(float)
    after = pd.to_numeric(corrected[col], errors="raise").to_numpy(float)

    if not (before == after).all():
        raise RuntimeError(f"Values changed in preserved column {col}")

corrected.to_csv(OUT_PATH, index=False)

manifest = {
    "status": "PASS",
    "records": len(corrected),
    "unique_coordinate_mutation_keys": int(
        corrected[["Protein", "coordinate_mutation"]]
        .drop_duplicates().shape[0]
    ),
    "chain_label_corrections_propagated": len(corrections),
    "corrected_rows": corrections,
    "prediction_values_modified": False,
    "model_retrained": False,
    "experimental_values_modified": False,
    "original_prediction_file_sha256": sha256(OLD_PATH),
    "normalized_nm_file_sha256": sha256(NM_PATH),
    "reconciled_mapping_sha256": sha256(MAP_PATH),
    "corrected_prediction_file_sha256": sha256(OUT_PATH),
    "output": str(OUT_PATH),
}

MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")

print("\n========== P5-H PREDICTION LABEL RECONCILIATION ==========")
print("Status:", manifest["status"])
print("Records preserved:", len(corrected))
print("Unique coordinate keys:", manifest["unique_coordinate_mutation_keys"])
print("Chain corrections propagated:", len(corrections))
print("Prediction values modified:", manifest["prediction_values_modified"])
print("Model retrained:", manifest["model_retrained"])

print("\nCORRECTED ROWS:")
for item in corrections:
    print(item)

print("\nOUTPUTS:")
print(OUT_PATH)
print(MANIFEST_PATH)
