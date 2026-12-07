from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
)

from prototype4.phase5_predictive_extensions import (
    DEFAULT_DB,
    extract_single_mutation_effects,
    hotspot_feature_matrix,
)

ROOT = Path("prototype4")
AUDIT = ROOT / "results/phase5/v5h_schema_audit"
OUT = ROOT / "results/phase5/v5h_nm_external_onepass"

NM_PATH = AUDIT / "NM_single_chain_normalized.csv"
MAP_PATH = AUDIT / "nm_structure_residue_validation_reconciled.csv"
MODEL_SOURCE = ROOT / "phase5_predictive_extensions.py"

C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
THRESHOLD = 1.0
SEED = 20261120
BOOTSTRAPS = 10000

PREDICTOR_COLUMNS = [
    "Pred1", "Pred2", "CC/PBSA", "BeAtMuSiC", "FoldX"
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_model(X_train, y_train, C):
    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )
    A = imputer.fit_transform(X_train)

    scaler = StandardScaler()
    A = scaler.fit_transform(A)

    clf = LogisticRegression(
        C=float(C),
        class_weight="balanced",
        solver="liblinear",
        max_iter=10000,
        random_state=SEED,
    )
    clf.fit(A, y_train)

    return imputer, scaler, clf


def predict_model(model, X):
    imputer, scaler, clf = model
    X = imputer.transform(X)
    X = scaler.transform(X)
    return clf.predict_proba(X)[:, 1]


def choose_C_by_training_groups(X, y, groups):
    """Select C using only grouped SKEMPI training folds."""
    unique_groups = np.unique(groups)

    if len(unique_groups) < 3:
        raise RuntimeError("Fewer than three training groups remain.")

    cv = GroupKFold(n_splits=min(3, len(unique_groups)))
    results = {}

    for C in C_GRID:
        group_aps = []

        for tr, dev in cv.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue

            model = fit_model(X[tr], y[tr], C)
            probs = predict_model(model, X[dev])

            for group in np.unique(groups[dev]):
                ix = groups[dev] == group

                if len(np.unique(y[dev][ix])) == 2:
                    group_aps.append(
                        average_precision_score(
                            y[dev][ix], probs[ix]
                        )
                    )

        results[str(C)] = {
            "macro_inner_group_AP": (
                float(np.mean(group_aps)) if group_aps else None
            ),
            "eligible_validation_groups": len(group_aps),
        }

    valid = [
        (float(C), v["macro_inner_group_AP"])
        for C, v in results.items()
        if v["macro_inner_group_AP"] is not None
    ]

    if not valid:
        raise RuntimeError(
            "No valid inner validation groups. "
            "Do not evaluate the external cohort with this setup."
        )

    # Highest macro AP; smaller C wins an exact tie.
    best_C, best_score = max(
        valid, key=lambda item: (item[1], -item[0])
    )

    return best_C, best_score, results


def score_metrics(y, scores):
    result = {
        "average_precision": float(
            average_precision_score(y, scores)
        ),
    }

    if len(np.unique(y)) == 2:
        result["roc_auc"] = float(roc_auc_score(y, scores))
    else:
        result["roc_auc"] = None

    return result


def bootstrap_group_difference(group_differences):
    """Paired bootstrap over independent NM complexes."""
    values = np.asarray(group_differences, dtype=float)

    if len(values) < 3:
        return {
            "n_complexes": len(values),
            "mean_difference": (
                float(values.mean()) if len(values) else None
            ),
            "ci95": None,
            "warning": "Fewer than three eligible complexes.",
        }

    rng = np.random.default_rng(SEED)
    indices = rng.integers(
        0, len(values),
        size=(BOOTSTRAPS, len(values))
    )
    boot = values[indices].mean(axis=1)

    return {
        "n_complexes": len(values),
        "mean_difference": float(values.mean()),
        "ci95": [
            float(np.quantile(boot, 0.025)),
            float(np.quantile(boot, 0.975)),
        ],
        "fraction_bootstrap_positive": float(np.mean(boot > 0)),
    }


def main():
    # Prevent accidental overwriting or repeated use of the same test set.
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(
            f"Output directory already contains files: {OUT}\n"
            "Do not rerun this external evaluation on the same cohort."
        )

    for p in [NM_PATH, MAP_PATH, MODEL_SOURCE, Path(DEFAULT_DB)]:
        if not p.exists():
            raise FileNotFoundError(p)

    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Load and validate the independently mapped NM cohort.
    # ---------------------------------------------------------
    nm = pd.read_csv(NM_PATH, dtype=str, keep_default_na=False)
    mapping = pd.read_csv(
        MAP_PATH, dtype=str, keep_default_na=False
    )

    required_mapping = {
        "Protein",
        "NM_Mutation",
        "coordinate_mutation",
        "reconciled_validation_status",
    }

    if not required_mapping.issubset(mapping.columns):
        raise RuntimeError(
            f"Missing mapping fields: "
            f"{required_mapping - set(mapping.columns)}"
        )

    # The reconciled mapping was generated row-by-row from the
    # normalized NM file. Preserve repeated records; do not use
    # a many-to-many merge on mutation labels.
    nm = nm.reset_index(drop=True).copy()
    mapping = mapping.reset_index(drop=True).copy()

    if len(nm) != 242 or len(mapping) != len(nm):
        raise RuntimeError(
            f"Record-count mismatch: NM={len(nm)}, mapping={len(mapping)}"
        )

    nm_keys = (
        nm["Protein"].astype(str).str.strip()
        + "\\x1f"
        + nm["Mutation"].astype(str).str.strip()
    )

    mapping_keys = (
        mapping["Protein"].astype(str).str.strip()
        + "\\x1f"
        + mapping["NM_Mutation"].astype(str).str.strip()
    )

    mismatches = [
        i for i, (a, b) in enumerate(zip(nm_keys, mapping_keys))
        if a != b
    ]

    if mismatches:
        examples = [
            {
                "row": i,
                "NM": nm.loc[i, ["Protein", "Mutation"]].to_dict(),
                "mapping": mapping.loc[
                    i, ["Protein", "NM_Mutation"]
                ].to_dict(),
            }
            for i in mismatches[:10]
        ]
        raise RuntimeError(
            "NM and mapping row order does not match. "
            f"First mismatches: {examples}"
        )

    duplicate_nm = nm.duplicated(
        ["Protein", "Mutation"], keep=False
    )
    duplicate_mapping = mapping.duplicated(
        ["Protein", "NM_Mutation"], keep=False
    )

    print(
        "[AUDIT] Repeated NM mutation-key rows preserved:",
        int(duplicate_nm.sum())
    )
    print(
        "[AUDIT] Repeated mapping-key rows preserved:",
        int(duplicate_mapping.sum())
    )
    print("[AUDIT] Row-by-row NM/mapping correspondence: PASS")

    if duplicate_nm.any():
        print("\\nREPEATED NM RECORDS:")
        cols = ["Protein", "Mutation"]
        if "EXP" in nm.columns:
            cols.append("EXP")
        print(
            nm.loc[duplicate_nm, cols]
            .sort_values(cols[:2])
            .to_string(index=False)
        )

    test = nm.copy()
    test["coordinate_mutation"] = (
        mapping["coordinate_mutation"].to_numpy()
    )
    test["reconciled_validation_status"] = (
        mapping["reconciled_validation_status"].to_numpy()
    )
    test["NM_Mutation"] = mapping["NM_Mutation"].to_numpy()

    if len(test) != 242 or len(test) != len(nm):
        raise RuntimeError(
            f"Expected 242 one-to-one mapped records; "
            f"found {len(test)}."
        )

    if not test["reconciled_validation_status"].str.startswith(
        "VALIDATED_"
    ).all():
        raise RuntimeError("Unvalidated residue mapping detected.")

    if test["coordinate_mutation"].eq("").any():
        raise RuntimeError("Missing coordinate mutation.")

    # Preserve every original NM source row. Repeated mutation keys
    # may carry distinct reported EXP and predictor values. They are
    # not assumed to be independent biological replicates.
    duplicate_audit = (
        test.groupby(
            ["Protein", "coordinate_mutation"],
            dropna=False
        )
        .agg(
            source_rows=("Mutation", "size"),
            original_mutation_labels=(
                "Mutation",
                lambda x: "|".join(x.astype(str))
            ),
            EXP_values=(
                "EXP",
                lambda x: "|".join(x.astype(str))
            ),
            distinct_EXP_values=("EXP", "nunique"),
        )
        .reset_index()
    )

    duplicate_audit = duplicate_audit[
        duplicate_audit["source_rows"] > 1
    ].copy()

    duplicate_audit_path = (
        OUT / "nm_duplicate_coordinate_key_audit.csv"
    )
    duplicate_audit.to_csv(duplicate_audit_path, index=False)

    unique_mutation_keys = test[
        ["Protein", "coordinate_mutation"]
    ].drop_duplicates()

    print("\\n[DATA INTEGRITY]")
    print("Source records retained:", len(test))
    print("Unique coordinate mutation keys:", len(unique_mutation_keys))
    print("Repeated mutation keys:", len(duplicate_audit))
    print(
        "Rows belonging to repeated keys:",
        int(duplicate_audit["source_rows"].sum())
    )
    print(
        "Repeated keys with conflicting EXP values:",
        int((duplicate_audit["distinct_EXP_values"] > 1).sum())
    )
    print("Duplicate audit:", duplicate_audit_path)

    test["pdb_id"] = (
        test["Protein"].str[:4].str.upper()
    )

    test_pdbs = sorted(test["pdb_id"].unique())

    # ---------------------------------------------------------
    # 2. Load exact P5-H training cohort and enforce whole-PDB
    #    holdout. No NM observations enter model training.
    # ---------------------------------------------------------
    train_all = extract_single_mutation_effects(DEFAULT_DB).copy()

    train_all["pdb_id"] = (
        train_all["complex_id"].astype(str).str[:4].str.upper()
    )

    overlapping_pdbs = sorted(
        set(train_all["pdb_id"]) & set(test_pdbs)
    )

    train = train_all[
        ~train_all["pdb_id"].isin(test_pdbs)
    ].copy()

    if len(train) < 100 or train["if30_group"].nunique() < 8:
        raise RuntimeError(
            "Insufficient SKEMPI training data remain after "
            "whole-PDB exclusion. No external predictions made.\n"
            f"Remaining records: {len(train)}; "
            f"IF30 groups: {train['if30_group'].nunique()}."
        )

    # ---------------------------------------------------------
    # 3. Build the frozen substitution-only feature branch.
    #    Location is intentionally excluded: NM does not
    #    supply compatible COR/RIM/SUP/SUR/INT labels.
    # ---------------------------------------------------------
    X_train, _, _, train_ddg, train_groups = (
        hotspot_feature_matrix(train)
    )

    y_train = (train_ddg >= THRESHOLD).astype(int)

    if len(np.unique(y_train)) != 2:
        raise RuntimeError(
            "Training set does not contain both outcome classes."
        )

    # Build test features WITHOUT reading EXP or predictor labels.
    coordinate_mutations = test["coordinate_mutation"].tolist()

    wt = [m[0] for m in coordinate_mutations]
    mutant = [m[-1] for m in coordinate_mutations]

    allowed = set("ACDEFGHIKLMNPQRSTVWY")

    if any(a not in allowed for a in wt + mutant):
        raise RuntimeError("Noncanonical amino acid in test mutations.")

    test_features = pd.DataFrame({
        "wt_aa": wt,
        "mut_aa": mutant,
        "location": ["UNKNOWN"] * len(test),
        "ddG_mutation_kcal_mol": [0.0] * len(test),
        "if30_group": test["Protein"].astype(str).to_numpy(),
    })

    X_test, _, _, _, _ = hotspot_feature_matrix(test_features)

    if X_train.shape[1] != X_test.shape[1]:
        raise RuntimeError("Training/test feature dimensions differ.")

    if X_train.shape[1] != 388:
        raise RuntimeError(
            f"Unexpected substitution feature count: {X_train.shape[1]}"
        )

    # ---------------------------------------------------------
    # 4. Select hyperparameters on SKEMPI only; fit final model.
    # ---------------------------------------------------------
    best_C, inner_score, inner_results = choose_C_by_training_groups(
        X_train,
        y_train,
        np.asarray(train_groups).astype(str),
    )

    final_model = fit_model(X_train, y_train, best_C)
    p5h_probability = predict_model(final_model, X_test)

    # Only now reveal/use the experimental NM outcomes.
    y_exp = pd.to_numeric(test["EXP"], errors="coerce").to_numpy(float)

    if not np.isfinite(y_exp).all():
        raise RuntimeError("Invalid experimental EXP values.")

    y_test = (y_exp >= THRESHOLD).astype(int)

    if len(np.unique(y_test)) != 2:
        raise RuntimeError(
            "NM test set does not contain both high- and low-impact classes."
        )

    # ---------------------------------------------------------
    # 5. Compare P5-H with published prediction columns.
    # ---------------------------------------------------------
    predictor_scores = {
        "P5H_substitution_only": p5h_probability,
    }

    for col in PREDICTOR_COLUMNS:
        if col not in test.columns:
            continue

        values = pd.to_numeric(test[col], errors="coerce").to_numpy(float)

        if not np.isfinite(values).all():
            raise RuntimeError(
                f"{col} contains missing/nonfinite values. "
                "Resolve before comparing on a shared cohort."
            )

        predictor_scores[col] = values

    # Constant training-prevalence reference.
    predictor_scores["SKEMPI_training_prevalence"] = np.full(
        len(test), y_train.mean()
    )

    pooled_metrics = {
        name: score_metrics(y_test, scores)
        for name, scores in predictor_scores.items()
    }

    pooled_metrics["P5H_substitution_only"]["brier_score"] = float(
        brier_score_loss(y_test, p5h_probability)
    )

    # ---------------------------------------------------------
    # 6. Evaluate by independent complex, not just pooled rows.
    # ---------------------------------------------------------
    per_complex = []

    for pdb in test_pdbs:
        ix = test["pdb_id"].to_numpy() == pdb
        y_group = y_test[ix]

        row = {
            "PDB": pdb,
            "n": int(ix.sum()),
            "positive_n": int(y_group.sum()),
            "positive_prevalence": float(y_group.mean()),
            "both_classes_present": len(np.unique(y_group)) == 2,
        }

        for name, scores in predictor_scores.items():
            if len(np.unique(y_group)) == 2:
                row[name + "_AP"] = float(
                    average_precision_score(y_group, scores[ix])
                )
                row[name + "_ROC_AUC"] = float(
                    roc_auc_score(y_group, scores[ix])
                )
            else:
                row[name + "_AP"] = None
                row[name + "_ROC_AUC"] = None

        per_complex.append(row)

    complex_df = pd.DataFrame(per_complex)

    eligible = complex_df[
        complex_df["both_classes_present"]
    ].copy()

    if len(eligible):
        macro_ap = {
            name: float(eligible[name + "_AP"].mean())
            for name in predictor_scores
        }
    else:
        macro_ap = {
            name: None for name in predictor_scores
        }

    # Paired complex-level comparisons against published methods.
    paired_comparisons = {}

    if "P5H_substitution_only_AP" in eligible:
        for baseline in PREDICTOR_COLUMNS:
            col = baseline + "_AP"

            if col not in eligible:
                continue

            common = eligible[
                ["P5H_substitution_only_AP", col]
            ].dropna()

            differences = (
                common["P5H_substitution_only_AP"].to_numpy(float)
                - common[col].to_numpy(float)
            )

            paired_comparisons[
                "P5H_vs_" + baseline
            ] = bootstrap_group_difference(differences)

    # ---------------------------------------------------------
    # 7. Save predictions, metrics, and provenance.
    # ---------------------------------------------------------
    pred_out = test[[
        "Protein",
        "Mutation",
        "coordinate_mutation",
        "EXP",
    ]].copy()

    pred_out["experimental_high_impact"] = y_test
    pred_out["P5H_probability"] = p5h_probability

    for col in PREDICTOR_COLUMNS:
        if col in test.columns:
            pred_out[col] = test[col]

    pred_path = OUT / "nm_external_predictions.csv"
    complex_path = OUT / "nm_external_complex_metrics.csv"
    summary_path = OUT / "nm_external_summary.json"

    pred_out.to_csv(pred_path, index=False)
    complex_df.to_csv(complex_path, index=False)

    summary = {
        "status": "COMPLETED",
        "experiment": (
            "P5-H substitution-only transfer to NM single-mutation cohort"
        ),
        "test_dataset": "Bockmann/Li NM_single",
        "test_records": int(len(test)),
        "test_complexes": int(test["Protein"].nunique()),
        "test_pdb_ids": test_pdbs,
        "experimental_endpoint": (
            "EXP = deltaG_mutant - deltaG_wild_type, kcal/mol"
        ),
        "positive_class": (
            f"EXP >= {THRESHOLD} kcal/mol; operational high-impact proxy"
        ),
        "training": {
            "database": str(DEFAULT_DB),
            "records_before_PDB_exclusion": int(len(train_all)),
            "records_after_PDB_exclusion": int(len(train)),
            "complexes_after_PDB_exclusion": int(
                train["complex_id"].nunique()
            ),
            "IF30_groups_after_PDB_exclusion": int(
                train["if30_group"].nunique()
            ),
            "excluded_test_PDBs_from_training": overlapping_pdbs,
            "training_positive_prevalence": float(y_train.mean()),
        },
        "model": {
            "feature_branch": "substitution_only",
            "feature_count": int(X_train.shape[1]),
            "feature_description": (
                "380 WT-to-mutant substitution indicators + "
                "8 physicochemical property differences"
            ),
            "location_features_used": False,
            "location_reason": (
                "NM does not supply compatible SKEMPI location labels."
            ),
            "algorithm": "LogisticRegression",
            "class_weight": "balanced",
            "C_grid": C_GRID,
            "selected_C": float(best_C),
            "inner_group_macro_AP": float(inner_score),
            "inner_training_group_results": inner_results,
            "test_labels_used_for_model_selection": False,
        },
        "test": {
            "positive_count": int(y_test.sum()),
            "negative_count": int((y_test == 0).sum()),
            "positive_prevalence": float(y_test.mean()),
            "pooled_metrics": pooled_metrics,
            "macro_complex_AP": macro_ap,
            "complexes_with_both_classes": int(len(eligible)),
            "paired_complex_bootstrap": paired_comparisons,
        },
        "interpretation_boundary": (
            "This evaluates the substitution-only branch on held-out PDB "
            "complexes. It does not evaluate the full location-aware model, "
            "does not guarantee sequence-family independence, and does not "
            "establish HERV-K Env binding or peptide activity."
        ),
        "input_sha256": {
            str(NM_PATH): sha256(NM_PATH),
            str(MAP_PATH): sha256(MAP_PATH),
            str(DEFAULT_DB): sha256(DEFAULT_DB),
            str(MODEL_SOURCE): sha256(MODEL_SOURCE),
        },
        "output_files": [
            str(pred_path),
            str(complex_path),
            str(summary_path),
        ],
    }

    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n========== P5-H INDEPENDENT NM EVALUATION ==========")
    print("Status:", summary["status"])
    print("NM records:", len(test))
    print("NM complexes:", test["Protein"].nunique())
    print("PDB IDs excluded from training:", overlapping_pdbs)
    print("SKEMPI training records retained:", len(train))
    print("Training IF30 groups:", train["if30_group"].nunique())
    print("Selected C:", best_C)
    print("NM positive prevalence:", round(y_test.mean(), 4))

    print("\nPOOLED RESULTS:")
    print(pd.DataFrame(pooled_metrics).T.to_string())

    print("\nMACRO COMPLEX AP:")
    for name, value in macro_ap.items():
        print(f"  {name}: {value}")

    print("\nCOMPLEX-LEVEL PAIRED COMPARISONS:")
    print(json.dumps(paired_comparisons, indent=2))

    print("\nPER-COMPLEX RESULTS:")
    print(complex_df.to_string(index=False))

    print("\nOUTPUTS:")
    print(pred_path)
    print(complex_path)
    print(summary_path)

    print("\nTEST LABELS WERE NOT USED FOR MODEL SELECTION.")


if __name__ == "__main__":
    main()
