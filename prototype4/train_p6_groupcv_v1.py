#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import inspect
import json
import sys

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)


ROOT = Path("prototype4/results/phase6")

DATA_DIR = ROOT / "integrated_training_v1"
FEATURE_DIR = ROOT / "structural_feature_v3_pair_sasa"
LABEL_AUDIT_DIR = ROOT / "experimental_label_verification_v1"
COHORT_AUDIT_DIR = ROOT / "training_cohort_audit_v1"

DATA_CSV = (
    DATA_DIR
    / "p6_experimental_structural_training_v1.csv"
)

OUTPUT_DIR = ROOT / "model_evaluation_v1"

TARGET = "ddG_mutation_kcal_mol"
GROUP = "if30_group"

CATEGORICAL_FEATURES = [
    "wt_aa",
    "mut_aa",
    "substitution",
]

# Deliberately exclude algebraically redundant burial variables.
# Relative SASA in the isolated chain and complex captures
# exposure differences without adding the same difference again.
STRUCTURAL_FEATURES = [
    "relative_sasa_isolated",
    "relative_sasa_complex",
    "min_partner_heavy_atom_distance_A",
    "heavy_atom_contact_pairs_4_5A",
    "partner_residue_contacts_4_5A",
    "polar_NO_atom_pairs_3_5A",
    "min_polar_NO_distance_A",
]

ALPHAS = np.logspace(-3, 3, 13)

OUTER_SPLITS = 5
INNER_SPLITS = 4

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20261125


# ================================================================
# UTILITIES
# ================================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def require_pass(path: Path, label: str):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open() as f:
        manifest = json.load(f)

    if manifest.get("status") != "PASS":
        raise RuntimeError(
            f"{label}_MANIFEST_NOT_PASS:"
            f"{manifest.get('status')}"
        )

    return manifest


def macro_group_mae(
    y_true,
    y_pred,
    groups,
) -> float:

    frame = pd.DataFrame({
        "group": np.asarray(groups),
        "absolute_error": np.abs(
            np.asarray(y_true) - np.asarray(y_pred)
        ),
    })

    per_group = (
        frame.groupby("group")["absolute_error"]
        .mean()
    )

    return float(per_group.mean())


def regression_metrics(
    y_true,
    y_pred,
    groups,
) -> dict:

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    pooled_mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred,
        )
    )

    if (
        np.std(y_true) > 0
        and np.std(y_pred) > 0
    ):
        pearson = float(
            pearsonr(y_true, y_pred)[0]
        )

        spearman = float(
            spearmanr(y_true, y_pred)[0]
        )
    else:
        pearson = None
        spearman = None

    return {
        "pooled_MAE_kcal_mol": float(pooled_mae),
        "macro_IF30_MAE_kcal_mol": macro_group_mae(
            y_true,
            y_pred,
            groups,
        ),
        "RMSE_kcal_mol": float(rmse),
        "Pearson_r": pearson,
        "Spearman_rho": spearman,
    }


# ================================================================
# MODEL PIPELINE
# ================================================================

def make_model(
    use_structural: bool,
    alpha: float,
):

    encoder_kwargs = {
        "handle_unknown": "ignore",
    }

    # Maintain compatibility with older and newer sklearn.
    if "sparse_output" in inspect.signature(
        OneHotEncoder
    ).parameters:
        encoder_kwargs["sparse_output"] = True
    else:
        encoder_kwargs["sparse"] = True

    encoder = OneHotEncoder(
        **encoder_kwargs
    )

    transformers = [
        (
            "amino_acid_identity",
            encoder,
            CATEGORICAL_FEATURES,
        ),
    ]

    if use_structural:

        transformers.append(
            (
                "structural_context",
                StandardScaler(),
                STRUCTURAL_FEATURES,
            )
        )

    preprocessing = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        (
            "ridge",
            Ridge(
                alpha=float(alpha),
                solver="lsqr",
            ),
        ),
    ])


# ================================================================
# INNER GROUP-AWARE HYPERPARAMETER SELECTION
# ================================================================

def select_alpha(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    use_structural: bool,
    context: str,
):

    if len(np.unique(groups)) < INNER_SPLITS:
        raise RuntimeError(
            f"INSUFFICIENT_INNER_GROUPS:{context}"
        )

    cv = GroupKFold(
        n_splits=INNER_SPLITS
    )

    results = []

    for alpha in ALPHAS:

        inner_predictions = np.full(
            len(y),
            np.nan,
            dtype=float,
        )

        for train_idx, valid_idx in cv.split(
            X,
            y,
            groups,
        ):

            model = make_model(
                use_structural,
                alpha,
            )

            model.fit(
                X.iloc[train_idx],
                y[train_idx],
            )

            inner_predictions[valid_idx] = (
                model.predict(
                    X.iloc[valid_idx]
                )
            )

        if not np.isfinite(
            inner_predictions
        ).all():
            raise RuntimeError(
                f"INCOMPLETE_INNER_PREDICTIONS:{context}"
            )

        score = macro_group_mae(
            y,
            inner_predictions,
            groups,
        )

        results.append({
            "context": context,
            "alpha": float(alpha),
            "inner_macro_MAE": float(score),
        })

    result_df = pd.DataFrame(results)

    best = result_df.sort_values(
        ["inner_macro_MAE", "alpha"]
    ).iloc[0]

    return (
        float(best["alpha"]),
        result_df,
    )


# ================================================================
# LOAD AND VALIDATE ALL INPUTS
# ================================================================

def main() -> int:

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"OUTPUT_DIRECTORY_ALREADY_EXISTS:{OUTPUT_DIR}"
        )

    integration_manifest = require_pass(
        DATA_DIR / "manifest.json",
        "INTEGRATION",
    )

    feature_manifest = require_pass(
        FEATURE_DIR / "manifest.json",
        "STRUCTURAL_FEATURE",
    )

    label_manifest = require_pass(
        LABEL_AUDIT_DIR / "manifest.json",
        "EXPERIMENTAL_LABEL",
    )

    cohort_manifest = require_pass(
        COHORT_AUDIT_DIR / "audit_manifest.json",
        "COHORT",
    )

    print("[PASS] All four upstream manifests")

    if not DATA_CSV.is_file():
        raise FileNotFoundError(DATA_CSV)

    actual_hash = sha256_file(DATA_CSV)

    expected_hash = integration_manifest.get(
        "output_csv_sha256"
    )

    if (
        expected_hash
        and actual_hash != expected_hash
    ):
        raise RuntimeError(
            "INTEGRATED_DATASET_HASH_MISMATCH"
        )

    df = pd.read_csv(DATA_CSV)

    # Derive substitution identity before validating model inputs.
    if not {"wt_aa", "mut_aa"}.issubset(df.columns):
        raise RuntimeError(
            "MISSING_WILD_TYPE_OR_MUTANT_AMINO_ACID_COLUMNS"
        )

    df["substitution"] = (
        df["wt_aa"].astype(str).str.strip().str.upper()
        + ">"
        + df["mut_aa"].astype(str).str.strip().str.upper()
    )

    required_columns = (
        CATEGORICAL_FEATURES
        + STRUCTURAL_FEATURES
        + [
            "raw_id",
            "pdb_id",
            "complex_id",
            GROUP,
            TARGET,
            "feature_status",
        ]
    )

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise RuntimeError(
            f"DATASET_MISSING_COLUMNS:{sorted(missing)}"
        )

    if len(df) != 218:
        raise RuntimeError(
            f"UNEXPECTED_RECORD_COUNT:{len(df)}"
        )

    if df.raw_id.duplicated().any():
        raise RuntimeError(
            "DUPLICATE_RAW_IDS"
        )

    if df[GROUP].isna().any():
        raise RuntimeError(
            "MISSING_IF30_GROUPS"
        )

    if df.feature_status.ne("PASS").any():
        raise RuntimeError(
            "NONPASSING_FEATURE_ROWS"
        )

    if df[GROUP].nunique() != 19:
        raise RuntimeError(
            f"UNEXPECTED_IF30_GROUP_COUNT:{df[GROUP].nunique()}"
        )

    for col in CATEGORICAL_FEATURES:
        if df[col].isna().any():
            raise RuntimeError(
                f"MISSING_CATEGORICAL_FEATURE:{col}"
            )

        df[col] = df[col].astype(str)

    # A substitution descriptor is intentionally independent
    # of chain, position, PDB, and IF30 identity.
    df["substitution"] = (
        df["wt_aa"]
        + ">"
        + df["mut_aa"]
    )

    for col in STRUCTURAL_FEATURES + [TARGET]:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise",
        )

        if not np.isfinite(
            df[col].to_numpy(dtype=float)
        ).all():
            raise RuntimeError(
                f"NONFINITE_VALUES:{col}"
            )

    X = df[
        CATEGORICAL_FEATURES
        + STRUCTURAL_FEATURES
    ].copy()

    y = df[TARGET].to_numpy(
        dtype=float
    )

    groups = df[GROUP].astype(str).to_numpy()

    print("\n========== P6 TRAINING COHORT ==========")
    print("Records:", len(df))
    print("IF30 groups:", len(np.unique(groups)))
    print("PDB complexes:", df.pdb_id.nunique())
    print("Unique substitution types:", df.substitution.nunique())
    print("Structural features:", len(STRUCTURAL_FEATURES))
    print("Target: experimental mutation ΔΔG")
    print("Independent NM test set used: NO")


    # ============================================================
    # OUTER NESTED GROUP CV
    # ============================================================

    outer_cv = GroupKFold(
        n_splits=OUTER_SPLITS
    )

    outer_splits = list(
        outer_cv.split(
            X,
            y,
            groups,
        )
    )

    predictions = {
        "substitution_baseline": np.full(
            len(df),
            np.nan,
        ),
        "P6_structural": np.full(
            len(df),
            np.nan,
        ),
    }

    fold_assignments = np.full(
        len(df),
        -1,
        dtype=int,
    )

    fold_metrics = []
    tuning_records = []

    print("\n========== NESTED GROUP VALIDATION ==========")

    for fold_number, (
        train_idx,
        test_idx,
    ) in enumerate(
        outer_splits,
        start=1,
    ):

        X_train = X.iloc[train_idx]
        y_train = y[train_idx]
        group_train = groups[train_idx]

        X_test = X.iloc[test_idx]
        y_test = y[test_idx]
        group_test = groups[test_idx]

        fold_assignments[test_idx] = fold_number

        print(
            f"\n[OUTER FOLD {fold_number}] "
            f"train={len(train_idx)} "
            f"test={len(test_idx)} "
            f"train_groups={len(np.unique(group_train))} "
            f"test_groups={len(np.unique(group_test))}"
        )

        for model_name, use_structural in [
            ("substitution_baseline", False),
            ("P6_structural", True),
        ]:

            context = (
                f"outer_fold_{fold_number}_{model_name}"
            )

            best_alpha, tuning_df = select_alpha(
                X_train,
                y_train,
                group_train,
                use_structural,
                context,
            )

            tuning_records.extend(
                tuning_df.to_dict("records")
            )

            model = make_model(
                use_structural,
                best_alpha,
            )

            model.fit(
                X_train,
                y_train,
            )

            pred = model.predict(
                X_test
            )

            predictions[model_name][test_idx] = pred

            metrics = regression_metrics(
                y_test,
                pred,
                group_test,
            )

            fold_metrics.append({
                "fold": fold_number,
                "model": model_name,
                "selected_alpha": best_alpha,
                "train_records": len(train_idx),
                "test_records": len(test_idx),
                "train_groups": len(
                    np.unique(group_train)
                ),
                "test_groups": len(
                    np.unique(group_test)
                ),
                **metrics,
            })

            print(
                f"[{model_name}] "
                f"alpha={best_alpha:.5g} "
                f"MAE={metrics['pooled_MAE_kcal_mol']:.4f} "
                f"MacroMAE={metrics['macro_IF30_MAE_kcal_mol']:.4f}"
            )

    for name, pred in predictions.items():

        if not np.isfinite(pred).all():
            raise RuntimeError(
                f"INCOMPLETE_OUTER_PREDICTIONS:{name}"
            )

    if np.any(fold_assignments < 1):
        raise RuntimeError(
            "SOME_RECORDS_NOT_OUTER_VALIDATED"
        )


    # ============================================================
    # OUT-OF-FOLD METRICS
    # ============================================================

    baseline_pred = predictions[
        "substitution_baseline"
    ]

    p6_pred = predictions[
        "P6_structural"
    ]

    baseline_metrics = regression_metrics(
        y,
        baseline_pred,
        groups,
    )

    p6_metrics = regression_metrics(
        y,
        p6_pred,
        groups,
    )

    print("\n========== OUTER OOF RESULTS ==========")

    print("\nSUBSTITUTION-ONLY BASELINE")
    print(json.dumps(
        baseline_metrics,
        indent=2,
    ))

    print("\nP6 STRUCTURAL MODEL")
    print(json.dumps(
        p6_metrics,
        indent=2,
    ))


    # ============================================================
    # PAIRED GROUP-LEVEL COMPARISON
    # ============================================================

    comparison = pd.DataFrame({
        "if30_group": groups,
        "actual": y,
        "baseline_prediction": baseline_pred,
        "p6_prediction": p6_pred,
    })

    comparison["baseline_absolute_error"] = (
        np.abs(
            comparison.actual
            - comparison.baseline_prediction
        )
    )

    comparison["p6_absolute_error"] = (
        np.abs(
            comparison.actual
            - comparison.p6_prediction
        )
    )

    group_metrics = (
        comparison.groupby("if30_group")
        .agg(
            records=("actual", "size"),
            baseline_MAE=("baseline_absolute_error", "mean"),
            P6_MAE=("p6_absolute_error", "mean"),
        )
        .reset_index()
    )

    group_metrics["P6_improvement"] = (
        group_metrics.baseline_MAE
        - group_metrics.P6_MAE
    )

    # Positive improvement means P6 has lower group-level MAE.
    improvement = group_metrics[
        "P6_improvement"
    ].to_numpy(dtype=float)

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    bootstrap_indices = rng.integers(
        0,
        len(improvement),
        size=(
            BOOTSTRAP_REPLICATES,
            len(improvement),
        ),
    )

    bootstrap_means = (
        improvement[bootstrap_indices].mean(axis=1)
    )

    ci_low, ci_high = np.quantile(
        bootstrap_means,
        [0.025, 0.975],
    )

    paired_summary = {
        "macro_group_MAE_improvement": float(
            improvement.mean()
        ),
        "ci95_lower": float(ci_low),
        "ci95_upper": float(ci_high),
        "groups_P6_better": int(
            np.sum(improvement > 0)
        ),
        "groups_tied": int(
            np.sum(np.isclose(improvement, 0))
        ),
        "groups_baseline_better": int(
            np.sum(improvement < 0)
        ),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "interpretation": (
            "Positive values favor P6. "
            "Interval is a paired bootstrap across IF30 groups."
        ),
    }

    print("\n========== PAIRED GROUP COMPARISON ==========")
    print(json.dumps(
        paired_summary,
        indent=2,
    ))


    # ============================================================
    # SELECT FINAL HYPERPARAMETERS USING DEVELOPMENT DATA
    # ============================================================

    final_tuning = {}

    final_models = {}

    for model_name, use_structural in [
        ("substitution_baseline", False),
        ("P6_structural", True),
    ]:

        context = f"final_full_development_{model_name}"

        best_alpha, tuning_df = select_alpha(
            X,
            y,
            groups,
            use_structural,
            context,
        )

        tuning_records.extend(
            tuning_df.to_dict("records")
        )

        final_model = make_model(
            use_structural,
            best_alpha,
        )

        final_model.fit(
            X,
            y,
        )

        final_models[model_name] = final_model

        final_tuning[model_name] = {
            "selected_alpha": best_alpha,
            "selection": (
                "Four-fold IF30 GroupKFold "
                "on the complete development cohort"
            ),
        }


    # ============================================================
    # OUTPUT ARTIFACTS
    # ============================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    oof = df[
        [
            "raw_id",
            "complex_id",
            "pdb_id",
            "if30_group",
            "wt_aa",
            "mut_aa",
            "substitution",
            TARGET,
        ]
    ].copy()

    oof["outer_fold"] = fold_assignments

    oof["baseline_prediction"] = baseline_pred
    oof["P6_prediction"] = p6_pred

    oof["baseline_absolute_error"] = (
        np.abs(y - baseline_pred)
    )

    oof["P6_absolute_error"] = (
        np.abs(y - p6_pred)
    )

    oof.to_csv(
        OUTPUT_DIR / "outer_oof_predictions.csv",
        index=False,
    )

    group_metrics.to_csv(
        OUTPUT_DIR / "per_IF30_group_metrics.csv",
        index=False,
    )

    pd.DataFrame(
        fold_metrics
    ).to_csv(
        OUTPUT_DIR / "outer_fold_metrics.csv",
        index=False,
    )

    pd.DataFrame(
        tuning_records
    ).to_csv(
        OUTPUT_DIR / "alpha_tuning_results.csv",
        index=False,
    )

    joblib.dump(
        final_models["substitution_baseline"],
        OUTPUT_DIR / "substitution_baseline_ridge.joblib",
    )

    joblib.dump(
        final_models["P6_structural"],
        OUTPUT_DIR / "p6_structural_ridge.joblib",
    )

    summary = {

        "status": "PASS",

        "development_records": len(df),

        "IF30_groups": int(
            df[GROUP].nunique()
        ),

        "PDB_complexes": int(
            df.pdb_id.nunique()
        ),

        "outer_validation": (
            "5-fold GroupKFold by IF30 group"
        ),

        "inner_validation": (
            "4-fold GroupKFold by IF30 group"
        ),

        "primary_metric": (
            "Macro-averaged MAE across IF30 groups"
        ),

        "secondary_metrics": [
            "Pooled MAE",
            "RMSE",
            "Pearson correlation",
            "Spearman correlation",
        ],

        "substitution_baseline": baseline_metrics,

        "P6_structural_model": p6_metrics,

        "paired_group_bootstrap": paired_summary,

        "final_full_development_model_selection": (
            final_tuning
        ),

        "structural_features": STRUCTURAL_FEATURES,

        "categorical_features": CATEGORICAL_FEATURES,

        "target": TARGET,

        "group": GROUP,

        "input_dataset_sha256": actual_hash,

        "independent_NM_test_used": False,

        "hotspot_prediction_evaluated": False,

        "HERVK_peptide_binding_experimental_validation": False,

        "interpretation_limit": (
            "This evaluates generalization of mutation-effect "
            "prediction to held-out IF30 groups in the development "
            "dataset. It does not establish HERV-K peptide binding, "
            "hotspot superiority, or independent external accuracy."
        ),

        "training_predictions_are_not_validation_predictions": True,

        "final_models_fit_on_all_development_records": True,
    }

    with (
        OUTPUT_DIR / "model_evaluation_summary.json"
    ).open("w") as f:

        json.dump(
            summary,
            f,
            indent=2,
            allow_nan=False,
        )

    print("\n========== P6 MODEL EVALUATION COMPLETE ==========")

    print("Output directory:", OUTPUT_DIR)

    print("Baseline macro MAE:",
          baseline_metrics["macro_IF30_MAE_kcal_mol"])

    print("P6 macro MAE:",
          p6_metrics["macro_IF30_MAE_kcal_mol"])

    print("Macro MAE improvement:",
          paired_summary["macro_group_MAE_improvement"])

    print("Paired bootstrap CI:",
          (ci_low, ci_high))

    print("Groups where P6 improved:",
          paired_summary["groups_P6_better"])

    print("Independent NM test used: NO")
    print("Hotspot superiority established: NO")

    print("===================================================")

    return 0


if __name__ == "__main__":

    try:
        sys.exit(main())

    except Exception as exc:

        print(
            f"[FATAL] {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)
