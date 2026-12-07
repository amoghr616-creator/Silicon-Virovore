import json
import math
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from prototype4.integrate_p6_training_data import (
    locate_canonical_function,
)

DB = Path("prototype4/data/p4_closed_loop_registry.sqlite")

CSV = Path(
    "prototype4/results/phase6/integrated_training_v1/"
    "p6_experimental_structural_training_v1.csv"
)

OUT = Path(
    "prototype4/results/phase6/"
    "experimental_label_verification_v1"
)

if OUT.exists():
    raise FileExistsError(f"Output already exists: {OUT}")

# Reuse the exact gas constant from the canonical implementation.
function, source_path = locate_canonical_function()
R_KCAL = function.__globals__.get("R_KCAL")

if R_KCAL is None:
    raise RuntimeError("Canonical R_KCAL constant not found")

df = pd.read_csv(CSV)

conn = sqlite3.connect(DB)
conn.row_factory = sqlite3.Row

results = []

for _, row in df.iterrows():

    raw_id = int(row["raw_id"])

    source = conn.execute(
        """
        SELECT original_line, raw_sha256
        FROM skempi_raw
        WHERE raw_id = ?
        """,
        (raw_id,),
    ).fetchone()

    if source is None:
        raise RuntimeError(f"MISSING_SOURCE_RECORD:{raw_id}")

    record = json.loads(source["original_line"])

    def numeric_field(*names):
        for name in names:
            value = record.get(name)
            if value is not None and str(value).strip():
                return float(value)
        raise ValueError(
            f"MISSING_NUMERIC_SOURCE_FIELD:{raw_id}:{names}"
        )

    kd_mut = numeric_field(
        "Affinity_mut_parsed",
        "Affinity_mut (M)",
    )

    kd_wt = numeric_field(
        "Affinity_wt_parsed",
        "Affinity_wt (M)",
    )

    temperature = numeric_field("Temperature")

    if min(kd_mut, kd_wt, temperature) <= 0:
        raise ValueError(f"NONPOSITIVE_SOURCE_VALUE:{raw_id}")

    calculated = (
        R_KCAL
        * temperature
        * math.log(kd_mut / kd_wt)
    )

    recorded = float(row["ddG_mutation_kcal_mol"])

    difference = calculated - recorded

    results.append({
        "raw_id": raw_id,
        "complex_id": row["complex_id"],
        "mutation": row["mutation"],
        "temperature_K_source": temperature,
        "temperature_K_integrated": float(row["temperature_K"]),
        "Kd_mut_M": kd_mut,
        "Kd_wt_M": kd_wt,
        "ddG_source_recalculated": calculated,
        "ddG_integrated": recorded,
        "absolute_difference": abs(difference),
        "source_sha256_matches": (
            source["raw_sha256"] == row["raw_sha256"]
        ),
    })

conn.close()

audit = pd.DataFrame(results)

temperature_mismatch = (
    audit["temperature_K_source"]
    - audit["temperature_K_integrated"]
).abs() > 1e-8

bad = (
    audit["absolute_difference"] > 1e-8
) | temperature_mismatch | ~audit["source_sha256_matches"]

print("\n========== LABEL RECONCILIATION ==========")
print("Records:", len(audit))
print("Recalculated labels:", len(audit))
print("Maximum absolute ΔΔG difference:",
      audit["absolute_difference"].max())
print("Temperature mismatches:", int(temperature_mismatch.sum()))
print("Source SHA mismatches:",
      int((~audit["source_sha256_matches"]).sum()))
print("Label mismatches:", int(bad.sum()))

print("\nLargest absolute ΔΔG differences:")
print(
    audit.nlargest(10, "absolute_difference")[
        ["raw_id", "complex_id", "mutation",
         "ddG_source_recalculated",
         "ddG_integrated", "absolute_difference"]
    ].to_string(index=False)
)

OUT.mkdir(parents=True)

audit.to_csv(
    OUT / "experimental_label_reconciliation.csv",
    index=False,
)

manifest = {
    "status": "PASS" if not bad.any() else "FAIL",
    "records": len(audit),
    "maximum_absolute_ddG_difference": float(
        audit["absolute_difference"].max()
    ),
    "temperature_mismatches": int(temperature_mismatch.sum()),
    "source_sha_mismatches": int(
        (~audit["source_sha256_matches"]).sum()
    ),
    "label_mismatches": int(bad.sum()),
    "canonical_label_function": str(source_path),
    "canonical_R_KCAL": R_KCAL,
    "training_performed": False,
}

with (OUT / "manifest.json").open("w") as f:
    json.dump(manifest, f, indent=2)

print("\nAUDIT STATUS:", manifest["status"])
print("Output:", OUT)

if bad.any():
    sys.exit(2)
