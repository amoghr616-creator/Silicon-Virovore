from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

ROOT = Path("prototype4/results/phase5/v5h_nm_external_onepass")

INPUT = ROOT / "nm_external_predictions.csv"
OUT = ROOT / "duplicate_sensitivity"

OUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 1.0
SEED = 20261120
BOOTSTRAPS = 10000

SCORES = [
    "P5H_probability",
    "Pred1",
    "Pred2",
    "CC/PBSA",
    "BeAtMuSiC",
    "FoldX",
]

df = pd.read_csv(INPUT)

required = {
    "Protein", "coordinate_mutation", "EXP", *SCORES
}

missing = required - set(df.columns)
if missing:
    raise RuntimeError(f"Missing columns: {sorted(missing)}")

df["EXP"] = pd.to_numeric(df["EXP"], errors="raise")

for col in SCORES:
    df[col] = pd.to_numeric(df[col], errors="raise")
    if not np.isfinite(df[col]).all():
        raise RuntimeError(f"Nonfinite score in {col}")

keys = ["Protein", "coordinate_mutation"]

group_counts = df.groupby(keys).size()
duplicate_keys = group_counts[group_counts > 1].index

duplicate_mask = pd.MultiIndex.from_frame(df[keys]).isin(
    duplicate_keys
)

duplicates = df.loc[duplicate_mask].copy()
clean = df.loc[~duplicate_mask].copy()

if len(df) != 242:
    raise RuntimeError(f"Expected 242 records, found {len(df)}")

if len(group_counts) != 237:
    raise RuntimeError(
        f"Expected 237 unique mutation keys, found {len(group_counts)}"
    )

if len(duplicates) != 10 or len(clean) != 232:
    raise RuntimeError(
        f"Unexpected duplicate sensitivity counts: "
        f"duplicate rows={len(duplicates)}, clean rows={len(clean)}"
    )

duplicate_audit = (
    duplicates.groupby(keys)
    .agg(
        source_rows=("EXP", "size"),
        EXP_values=("EXP", lambda x: "|".join(map(str, x))),
        distinct_EXP=("EXP", "nunique"),
    )
    .reset_index()
)

duplicate_audit.to_csv(
    OUT / "five_repeated_mutation_keys.csv",
    index=False
)

# Verify that repeated records share identical predictor scores.
score_consistency = (
    duplicates.groupby(keys)[SCORES]
    .nunique()
    .reset_index()
)

if (score_consistency[SCORES] > 1).any().any():
    print(
        "WARNING: Some repeated mutation keys have different "
        "predictor scores. Inspect the audit before interpreting results."
    )


def evaluate(data, label):
    y = (data["EXP"].to_numpy(float) >= THRESHOLD).astype(int)

    result = {
        "cohort": label,
        "records": len(data),
        "unique_mutation_keys": int(data[keys].drop_duplicates().shape[0]),
        "complexes": int(data["Protein"].nunique()),
        "positive_count": int(y.sum()),
        "positive_prevalence": float(y.mean()),
    }

    pooled = {}

    for score in SCORES:
        pooled[score] = (
            float(average_precision_score(y, data[score]))
            if len(np.unique(y)) == 2 else None
        )

    per_complex = []

    for pdb, group in data.groupby(data["Protein"].str[:4]):
        gy = (group["EXP"].to_numpy(float) >= THRESHOLD).astype(int)

        row = {
            "PDB": pdb,
            "n": len(group),
            "positive_prevalence": float(gy.mean()),
            "both_classes": len(np.unique(gy)) == 2,
        }

        for score in SCORES:
            row[score] = (
                float(average_precision_score(gy, group[score]))
                if len(np.unique(gy)) == 2 else None
            )

        per_complex.append(row)

    per_df = pd.DataFrame(per_complex)
    eligible = per_df[per_df["both_classes"]]

    macro = {
        score: (
            float(eligible[score].mean())
            if len(eligible) else None
        )
        for score in SCORES
    }

    differences = {}

    for baseline in SCORES:
        if baseline == "P5H_probability":
            continue

        common = eligible[
            ["P5H_probability", baseline]
        ].dropna()

        delta = (
            common["P5H_probability"].to_numpy()
            - common[baseline].to_numpy()
        )

        if len(delta) == 0:
            differences[baseline] = None
            continue

        rng = np.random.default_rng(SEED)
        indices = rng.integers(
            0, len(delta), size=(BOOTSTRAPS, len(delta))
        )
        boot = delta[indices].mean(axis=1)

        differences[baseline] = {
            "n_complexes": len(delta),
            "P5H_minus_baseline_macro_AP": float(delta.mean()),
            "bootstrap_CI95": [
                float(np.quantile(boot, .025)),
                float(np.quantile(boot, .975)),
            ],
        }

    result["pooled_AP"] = pooled
    result["macro_complex_AP"] = macro
    result["paired_complex_differences"] = differences

    return result, per_df


all_result, all_complex = evaluate(df, "all_242_source_rows")
clean_result, clean_complex = evaluate(
    clean, "232_rows_excluding_all_repeated_keys"
)

all_complex.to_csv(
    OUT / "per_complex_all_242.csv", index=False
)
clean_complex.to_csv(
    OUT / "per_complex_without_repeated_keys.csv", index=False
)

summary = {
    "status": "COMPLETED",
    "label_threshold_kcal_mol": THRESHOLD,
    "original_records": len(df),
    "unique_mutation_keys": len(group_counts),
    "repeated_mutation_keys": len(duplicate_keys),
    "repeated_source_rows": len(duplicates),
    "rows_in_sensitivity_cohort": len(clean),
    "repeated_records_retained_in_primary_source": True,
    "all_rows": all_result,
    "duplicate_keys_excluded_sensitivity": clean_result,
}

(OUT / "duplicate_sensitivity_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("\n========== P5-H DUPLICATE SENSITIVITY ==========")
print("Original rows:", len(df))
print("Unique mutation keys:", len(group_counts))
print("Repeated keys:", len(duplicate_keys))
print("Repeated rows:", len(duplicates))
print("Sensitivity rows:", len(clean))

for result in [all_result, clean_result]:
    print("\n", result["cohort"])
    print("Pooled AP:")
    for key, value in result["pooled_AP"].items():
        print(f"  {key}: {value}")

    print("Macro-complex AP:")
    for key, value in result["macro_complex_AP"].items():
        print(f"  {key}: {value}")

    print("P5H paired comparisons:")
    print(json.dumps(result["paired_complex_differences"], indent=2))

print("\nOUTPUT:", OUT)
print("No model refitting or source-data changes.")
