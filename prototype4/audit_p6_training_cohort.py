import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("prototype4/results/phase6")

DATA = ROOT / "integrated_training_v1"
CSV = DATA / "p6_experimental_structural_training_v1.csv"
MANIFEST = DATA / "manifest.json"

OUT = ROOT / "training_cohort_audit_v1"

if OUT.exists():
    raise FileExistsError(f"OUTPUT_ALREADY_EXISTS: {OUT}")

with MANIFEST.open() as f:
    manifest = json.load(f)

if manifest.get("status") != "PASS":
    raise RuntimeError("INTEGRATION_MANIFEST_NOT_PASS")

df = pd.read_csv(CSV)

TARGET = "ddG_mutation_kcal_mol"
GROUP = "if30_group"

FEATURES = [
    "relative_sasa_isolated",
    "relative_sasa_complex",
    "interface_burial_A2",
    "interface_burial_fraction_of_max_asa",
    "min_partner_heavy_atom_distance_A",
    "heavy_atom_contact_pairs_4_5A",
    "partner_residue_contacts_4_5A",
    "polar_NO_atom_pairs_3_5A",
    "min_polar_NO_distance_A",
]

print("\n========== COHORT INTEGRITY ==========")

print("Rows:", len(df))
print("Unique raw IDs:", df.raw_id.nunique())
print("IF30 groups:", df[GROUP].nunique())
print("PDB complexes:", df.pdb_id.nunique())

assert len(df) == 218
assert df.raw_id.nunique() == 218
assert df[GROUP].nunique() == 19
assert df.pdb_id.nunique() == 35
assert df.feature_status.eq("PASS").all()

if df[GROUP].isna().any():
    raise ValueError("MISSING_IF30_GROUPS")

print("\n========== EXPERIMENTAL LABEL ==========")

y = pd.to_numeric(df[TARGET], errors="raise")

if not np.isfinite(y).all():
    raise ValueError("NONFINITE_EXPERIMENTAL_LABELS")

print(y.describe(percentiles=[
    .01, .05, .25, .50, .75, .95, .99
]).to_string())

print("\nPositive ΔΔG:", int((y > 0).sum()))
print("Negative ΔΔG:", int((y < 0).sum()))
print("Zero ΔΔG:", int((y == 0).sum()))

print("\n========== STRUCTURAL FEATURE AUDIT ==========")

for feature in FEATURES:
    values = pd.to_numeric(df[feature], errors="coerce")

    if values.isna().any():
        print(
            f"WARNING {feature}: "
            f"{int(values.isna().sum())} missing"
        )

    if not np.isfinite(values.dropna()).all():
        raise ValueError(f"NONFINITE_FEATURE:{feature}")

    print(
        f"{feature}: "
        f"min={values.min():.4f}, "
        f"median={values.median():.4f}, "
        f"max={values.max():.4f}, "
        f"unique={values.nunique()}"
    )

print("\n========== IF30 GROUP DISTRIBUTION ==========")

group_summary = (
    df.groupby(GROUP)
    .agg(
        records=("raw_id", "size"),
        complexes=("pdb_id", "nunique"),
        median_ddG=(TARGET, "median"),
        min_ddG=(TARGET, "min"),
        max_ddG=(TARGET, "max"),
    )
    .reset_index()
    .sort_values("records", ascending=False)
)

print(group_summary.to_string(index=False))

print("\n========== EXTREME LABEL REVIEW ==========")

review_columns = [
    "raw_id",
    "complex_id",
    "pdb_id",
    GROUP,
    "chain",
    "position",
    "wt_aa",
    "mut_aa",
    TARGET,
    "temperature_K",
]

review_columns = [
    c for c in review_columns if c in df.columns
]

extremes = pd.concat([
    df.nsmallest(10, TARGET),
    df.nlargest(10, TARGET),
]).drop_duplicates("raw_id")

print(extremes[review_columns].to_string(index=False))

# Do not remove or cap extreme experimental labels.
# This audit only identifies records for source review.

OUT.mkdir(parents=True)

group_summary.to_csv(
    OUT / "if30_group_summary.csv",
    index=False,
)

extremes[review_columns].to_csv(
    OUT / "extreme_label_review.csv",
    index=False,
)

audit = {
    "status": "PASS",
    "records": len(df),
    "unique_raw_ids": int(df.raw_id.nunique()),
    "if30_groups": int(df[GROUP].nunique()),
    "pdb_complexes": int(df.pdb_id.nunique()),
    "positive_ddG": int((y > 0).sum()),
    "negative_ddG": int((y < 0).sum()),
    "zero_ddG": int((y == 0).sum()),
    "minimum_ddG": float(y.min()),
    "maximum_ddG": float(y.max()),
    "feature_columns": FEATURES,
    "extreme_records_flagged_for_review": len(extremes),
    "extremes_removed": False,
    "training_performed": False,
    "independent_test_used": False,
}

with (OUT / "audit_manifest.json").open("w") as f:
    json.dump(audit, f, indent=2)

print("\n========== AUDIT RESULT ==========")
print("Status: PASS")
print("Output:", OUT)
print("Model training performed: NO")
print("Extreme observations removed: NO")
