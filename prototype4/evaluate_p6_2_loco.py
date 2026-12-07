
#!/usr/bin/env python3
"""
P6.2 five-fold reproduction and 19-component LOCO sensitivity analysis.

Uses the canonical implementation in train_p6_2.py.
Reads, but never overwrites, the frozen component manifest or original
P6.2 outputs.

Run from repository root:
    .venv/bin/python prototype4/evaluate_p6_2_loco.py
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn

# The script is located in prototype4, so the canonical implementation
# can be imported directly.
import train_p6_2 as p


# ---------------------------------------------------------------------
# PATHS AND MODEL CONFIGURATION
# ---------------------------------------------------------------------

BASE = p.BASE
SOURCE = p.INPUT

FROZEN = p.OUTPUT / "frozen_component_splits.json"
OLD_OOF = p.OUTPUT / "outer_oof_predictions.csv"
OLD_METRICS = p.OUTPUT / "outer_fold_metrics.csv"
OLD_SUMMARY = p.OUTPUT / "p6_2_summary.json"

OUTPUT = BASE / "p6_2_loco_sensitivity_v1"

MODELS = ("M2_chemistry", "M3_structure")

PARITY_TOLERANCE = 1e-8
ALPHA_TOLERANCE = 1e-10


# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}")


def fail(message: str) -> None:
    raise RuntimeError(message)


def group_error_table(
    groups: np.ndarray,
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    frame = pd.DataFrame({"if30_group": groups})

    for name in MODELS:
        frame[name] = np.abs(y - predictions[name])

    return (
        frame.groupby("if30_group", as_index=False)[list(MODELS)]
        .mean()
        .sort_values("if30_group")
        .reset_index(drop=True)
    )


def paired_bootstrap(
    errors: pd.DataFrame,
    context: str,
) -> dict:
    result = p.paired_group_bootstrap(
        errors,
        "M2_chemistry",
        "M3_structure",
        seed=p.BOOTSTRAP_SEED,
    )
    result["context"] = context
    result["bootstrap_replicates"] = p.BOOTSTRAP_REPLICATES
    result["bootstrap_seed"] = p.BOOTSTRAP_SEED
    result["resampling_unit"] = "connected component / IF30 group"
    return result


def fit_and_predict(
    df: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    feature_names: list[str],
    context: str,
):
    """Use the exact original P6.2 inner tuning and Ridge fitting."""

    X_train = df.iloc[train_idx]
    X_test = df.iloc[test_idx]

    y_train = y[train_idx]
    group_train = groups[train_idx]

    best_alpha, tuning_df = p.select_alpha(
        X_train,
        y_train,
        group_train,
        feature_names,
        context,
    )

    weights = p.group_balanced_weights(group_train)

    model = p.make_model(feature_names, best_alpha)

    model.fit(
        X_train[feature_names],
        y_train,
        ridge__sample_weight=weights,
    )

    prediction = model.predict(X_test[feature_names])

    if not np.isfinite(prediction).all():
        fail(f"NONFINITE_PREDICTIONS: {context}")

    return float(best_alpha), prediction, tuning_df


# ---------------------------------------------------------------------
# INPUT AND PROVENANCE VALIDATION
# ---------------------------------------------------------------------

def main() -> None:
    for path in (SOURCE, FROZEN, OLD_OOF, OLD_METRICS, OLD_SUMMARY):
        require_file(path)

    if OUTPUT.exists():
        fail(
            f"Output directory already exists; refusing to overwrite: "
            f"{OUTPUT}"
        )

    source_hash = sha256_file(SOURCE)
    frozen_hash = sha256_file(FROZEN)
    old_oof_hash = sha256_file(OLD_OOF)
    old_metrics_hash = sha256_file(OLD_METRICS)
    old_summary_hash = sha256_file(OLD_SUMMARY)
    implementation_hash = sha256_file(Path(p.__file__))

    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    old_summary = json.loads(OLD_SUMMARY.read_text(encoding="utf-8"))

    if frozen.get("source_sha256") != source_hash:
        fail("FROZEN_SOURCE_HASH_MISMATCH")

    if frozen.get("oof_predictions_sha256") != old_oof_hash:
        fail("FROZEN_OOF_HASH_MISMATCH")

    if old_summary.get("input_sha256") != source_hash:
        fail("P6_2_SUMMARY_SOURCE_HASH_MISMATCH")

    if frozen.get("records") != p.EXPECTED_RECORDS:
        fail("FROZEN_RECORD_COUNT_MISMATCH")

    if frozen.get("connected_components") != p.EXPECTED_GROUPS:
        fail("FROZEN_COMPONENT_COUNT_MISMATCH")

    if frozen.get("status") != "PRIMARY_SPLIT_FROZEN_LOCO_PENDING":
        fail(
            "UNEXPECTED_FROZEN_MANIFEST_STATUS: "
            + str(frozen.get("status"))
        )

    if OUTPUT.exists():
        fail(f"Output directory already exists: {OUTPUT}")

    print("SOURCE HASH:", source_hash)
    print("FROZEN MANIFEST HASH:", frozen_hash)
    print("ORIGINAL OOF HASH:", old_oof_hash)
    print("P6.2 IMPLEMENTATION HASH:", implementation_hash)

    # Preserve raw IDs as strings for exact joins.
    df = pd.read_csv(SOURCE, dtype={"raw_id": str})
    old_oof = pd.read_csv(OLD_OOF, dtype={"raw_id": str})
    old_metrics = pd.read_csv(OLD_METRICS)

    if len(df) != p.EXPECTED_RECORDS:
        fail(f"EXPECTED_218_ROWS_GOT_{len(df)}")

    if df["raw_id"].duplicated().any():
        fail("DUPLICATE_SOURCE_RAW_IDS")

    if len(old_oof) != len(df):
        fail("SOURCE_AND_SAVED_OOF_ROW_COUNTS_DIFFER")

    if old_oof["raw_id"].duplicated().any():
        fail("DUPLICATE_SAVED_OOF_RAW_IDS")

    if not set(df["raw_id"]) == set(old_oof["raw_id"]):
        fail("SOURCE_AND_SAVED_OOF_RAW_IDS_DIFFER")

    if not df["feature_status"].eq("PASS").all():
        fail("NONPASSING_STRUCTURAL_FEATURE_ROWS")

    # Run the canonical feature engineering functions.
    df = p.add_chemistry_features(df)
    df = p.add_context_interactions(df)

    y = pd.to_numeric(
        df[p.TARGET],
        errors="raise",
    ).to_numpy(dtype=float)

    groups = df[p.GROUP].astype(str).to_numpy()

    if not np.isfinite(y).all():
        fail("NONFINITE_TARGET_VALUES")

    if pd.isna(groups).any():
        fail("MISSING_GROUP_IDENTIFIERS")

    for model_name in MODELS:
        features = p.MODEL_BLOCKS[model_name]

        if df[features].isna().any().any():
            fail(f"MISSING_MODEL_FEATURES: {model_name}")

        numeric = [c for c in features if c != "substitution"]
        numeric_values = df[numeric].to_numpy(dtype=float)

        if not np.isfinite(numeric_values).all():
            fail(f"NONFINITE_MODEL_FEATURES: {model_name}")

    if len(np.unique(groups)) != p.EXPECTED_GROUPS:
        fail("UNEXPECTED_IF30_GROUP_COUNT")

    # -----------------------------------------------------------------
    # VALIDATE FROZEN COMPONENT ASSIGNMENTS
    # -----------------------------------------------------------------

    assignments = frozen.get("row_assignments", {})

    if len(assignments) != len(df):
        fail("FROZEN_ROW_ASSIGNMENT_COUNT_MISMATCH")

    component_ids = []
    frozen_folds = []
    component_to_group = {}
    group_to_component = {}

    for _, row in df.iterrows():
        rid = str(row["raw_id"])

        if rid not in assignments:
            fail(f"RAW_ID_MISSING_FROM_FROZEN_MANIFEST: {rid}")

        record = assignments[rid]

        component = str(record["component_id"])
        assigned_group = str(record["if30_group"])
        fold = int(record["outer_fold"])

        if assigned_group != str(row[p.GROUP]):
            fail(f"FROZEN_IF30_MISMATCH: {rid}")

        if component in component_to_group:
            if component_to_group[component] != assigned_group:
                fail(f"COMPONENT_CONTAINS_MULTIPLE_IF30_GROUPS: {component}")
        else:
            component_to_group[component] = assigned_group

        if assigned_group in group_to_component:
            if group_to_component[assigned_group] != component:
                fail(f"IF30_GROUP_MAPS_TO_MULTIPLE_COMPONENTS: {assigned_group}")
        else:
            group_to_component[assigned_group] = component

        component_ids.append(component)
        frozen_folds.append(fold)

    component_ids = np.asarray(component_ids, dtype=str)
    frozen_folds = np.asarray(frozen_folds, dtype=int)

    if len(set(component_ids)) != p.EXPECTED_GROUPS:
        fail("UNEXPECTED_COMPONENT_COUNT")

    if set(frozen_folds) != set(range(1, p.OUTER_FOLDS + 1)):
        fail("UNEXPECTED_FROZEN_OUTER_FOLD_IDS")

    if len(component_to_group) != len(group_to_component):
        fail("COMPONENT_IF30_MAPPING_NOT_ONE_TO_ONE")

    # Verify the saved component records agree with row assignments.
    frozen_components = frozen.get("components", [])

    if len(frozen_components) != p.EXPECTED_GROUPS:
        fail("FROZEN_COMPONENT_RECORD_COUNT_MISMATCH")

    component_records = {
        str(record["component_id"]): record
        for record in frozen_components
    }

    for component, group in component_to_group.items():
        if component not in component_records:
            fail(f"COMPONENT_RECORD_MISSING: {component}")

        if str(component_records[component]["if30_group"]) != group:
            fail(f"COMPONENT_RECORD_GROUP_MISMATCH: {component}")

    # -----------------------------------------------------------------
    # FIVE-FOLD REPRODUCTION
    # -----------------------------------------------------------------

    print("\n========== FIVE-FOLD REPRODUCTION ==========")

    outer_cv = p.GroupKFold(n_splits=p.OUTER_FOLDS)

    fivefold_predictions = {
        name: np.full(len(df), np.nan)
        for name in MODELS
    }

    computed_fold_ids = np.full(len(df), -1, dtype=int)
    selected_alphas = {}
    fivefold_metric_rows = []

    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(df, y, groups),
        start=1,
    ):
        # The recalculated GroupKFold assignments must match the
        # already-frozen assignments exactly.
        if not np.array_equal(
            np.sort(np.unique(frozen_folds[test_idx])),
            np.asarray([fold]),
        ):
            fail(f"FROZEN_FOLD_ASSIGNMENT_MISMATCH: fold {fold}")

        expected_test_ids = set(
            df.iloc[np.where(frozen_folds == fold)[0]]["raw_id"]
        )
        actual_test_ids = set(df.iloc[test_idx]["raw_id"])

        if actual_test_ids != expected_test_ids:
            fail(f"GROUPKFOLD_TEST_ROWS_DIFFER_FROM_FREEZE: fold {fold}")

        computed_fold_ids[test_idx] = fold

        for model_name in MODELS:
            features = p.MODEL_BLOCKS[model_name]
            context = f"fivefold_fold_{fold}_{model_name}"

            alpha, prediction, _ = fit_and_predict(
                df,
                y,
                groups,
                train_idx,
                test_idx,
                features,
                context,
            )

            fivefold_predictions[model_name][test_idx] = prediction
            selected_alphas[(fold, model_name)] = alpha

            metrics = p.calculate_metrics(
                y[test_idx],
                prediction,
                groups[test_idx],
            )

            fivefold_metric_rows.append({
                "scope": "outer_fold",
                "fold": fold,
                "model": model_name,
                "train_records": len(train_idx),
                "test_records": len(test_idx),
                "train_components": len(set(component_ids[train_idx])),
                "test_components": len(set(component_ids[test_idx])),
                "selected_alpha": alpha,
                **metrics,
            })

        print(
            f"Fold {fold}: train={len(train_idx)}, "
            f"test={len(test_idx)}, "
            f"components={len(set(component_ids[test_idx]))}"
        )

    if not np.array_equal(computed_fold_ids, frozen_folds):
        fail("REPRODUCED_FOLD_IDS_DO_NOT_MATCH_FROZEN_ASSIGNMENTS")

    for name in MODELS:
        if not np.isfinite(fivefold_predictions[name]).all():
            fail(f"INCOMPLETE_FIVEFOLD_OOF: {name}")

    # Compare predictions by raw_id, not row position.
    reproduced = pd.DataFrame({
        "raw_id": df["raw_id"].astype(str),
        "component_id": component_ids,
        "outer_fold": computed_fold_ids,
        "M2_chemistry_prediction": fivefold_predictions["M2_chemistry"],
        "M3_structure_prediction": fivefold_predictions["M3_structure"],
    })

    saved = old_oof.copy()
    saved["raw_id"] = saved["raw_id"].astype(str)

    joined = reproduced.merge(
        saved,
        on="raw_id",
        how="inner",
        validate="one_to_one",
        suffixes=("_new", "_saved"),
    )

    if len(joined) != len(df):
        fail("FIVEFOLD_PARITY_JOIN_INCOMPLETE")

    if not np.array_equal(
        joined["outer_fold_new"].to_numpy(dtype=int),
        joined["outer_fold_saved"].to_numpy(dtype=int),
    ):
        fail("SAVED_AND_REPRODUCED_OUTER_FOLD_IDS_DIFFER")

    parity = {
        "rows_joined_by_raw_id": len(joined),
        "outer_fold_assignments_match": True,
    }

    for model_name, column in (
        ("M2_chemistry", "M2_chemistry_prediction"),
        ("M3_structure", "M3_structure_prediction"),
    ):
        saved_column = f"{column}_saved"

        differences = np.abs(
            joined[f"{column}_new"].to_numpy(dtype=float)
            - joined[saved_column].to_numpy(dtype=float)
        )

        maximum = float(differences.max())

        parity[model_name] = {
            "max_absolute_prediction_difference": maximum,
            "tolerance": PARITY_TOLERANCE,
            "passed": maximum <= PARITY_TOLERANCE,
        }

        if maximum > PARITY_TOLERANCE:
            fail(f"FIVEFOLD_PREDICTION_PARITY_FAILED: {model_name}")

    # Compare the selected alpha values against saved P6.2 fold metrics.
    alpha_lookup = {}
    for _, row in old_metrics.iterrows():
        if str(row["model"]) in MODELS:
            alpha_lookup[(int(row["fold"]), str(row["model"]))] = float(
                row["alpha"]
            )

    alpha_checks = []

    for key, new_alpha in selected_alphas.items():
        if key not in alpha_lookup:
            fail(f"SAVED_ALPHA_MISSING: {key}")

        old_alpha = alpha_lookup[key]
        passed = abs(new_alpha - old_alpha) <= ALPHA_TOLERANCE

        alpha_checks.append({
            "fold": key[0],
            "model": key[1],
            "reproduced_alpha": new_alpha,
            "saved_alpha": old_alpha,
            "passed": passed,
        })

        if not passed:
            fail(f"FIVEFOLD_ALPHA_PARITY_FAILED: {key}")

    parity["selected_alpha_checks"] = alpha_checks
    parity["selected_alpha_all_match"] = True
    parity["overall_status"] = "PASS"

    print("FIVE-FOLD PREDICTION PARITY: PASS")
    print("FIVE-FOLD ALPHA PARITY: PASS")

    # Overall five-fold metrics.
    for model_name in MODELS:
        metrics = p.calculate_metrics(
            y,
            fivefold_predictions[model_name],
            groups,
        )

        fivefold_metric_rows.append({
            "scope": "all_outer_oof_predictions",
            "fold": "ALL",
            "model": model_name,
            "train_records": None,
            "test_records": len(df),
            "train_components": None,
            "test_components": len(set(component_ids)),
            "selected_alpha": None,
            **metrics,
        })

    fivefold_metrics = pd.DataFrame(fivefold_metric_rows)

    # Recompute the paired group bootstrap using original P6.2 settings.
    fivefold_errors = group_error_table(
        groups,
        y,
        fivefold_predictions,
    )

    fivefold_bootstrap = paired_bootstrap(
        fivefold_errors,
        "five_fold_groupkfold",
    )

    # Compare the recomputed bootstrap against the saved summary.
    saved_comparison = next(
        (
            item
            for item in old_summary.get("feature_block_comparisons", [])
            if item.get("comparison") == "M2_chemistry vs M3_structure"
        ),
        None,
    )

    if saved_comparison is None:
        fail("ORIGINAL_M2_M3_BOOTSTRAP_SUMMARY_NOT_FOUND")

    bootstrap_summary_match = all([
        abs(
            fivefold_bootstrap["mean_macro_MAE_improvement"]
            - float(saved_comparison["mean_macro_MAE_improvement"])
        ) <= 1e-8,
        abs(
            fivefold_bootstrap["ci95_lower"]
            - float(saved_comparison["ci95_lower"])
        ) <= 1e-8,
        abs(
            fivefold_bootstrap["ci95_upper"]
            - float(saved_comparison["ci95_upper"])
        ) <= 1e-8,
    ])

    if not bootstrap_summary_match:
        fail("FIVEFOLD_BOOTSTRAP_DOES_NOT_REPRODUCE_P6_2_SUMMARY")

    print("FIVE-FOLD BOOTSTRAP PARITY: PASS")
    print(
        "Five-fold M2-M3 improvement:",
        fivefold_bootstrap["mean_macro_MAE_improvement"],
    )
    print(
        "Five-fold 95% CI:",
        fivefold_bootstrap["ci95_lower"],
        fivefold_bootstrap["ci95_upper"],
    )

    # -----------------------------------------------------------------
    # NINETEEN-FOLD LEAVE-ONE-COMPONENT-OUT
    # -----------------------------------------------------------------

    print("\n========== NINETEEN-FOLD LOCO ==========")

    loco_prediction_rows = []
    loco_component_rows = []
    loco_alpha_rows = []
    loco_oov_rows = []

    loco_prediction_arrays = {
        name: np.full(len(df), np.nan)
        for name in MODELS
    }

    for component_record in frozen_components:
        component = str(component_record["component_id"])
        held_group = str(component_record["if30_group"])

        test_idx = np.flatnonzero(groups == held_group)
        train_idx = np.flatnonzero(groups != held_group)

        if len(test_idx) == 0 or len(train_idx) == 0:
            fail(f"EMPTY_LOCO_PARTITION: {component}")

        if len(set(component_ids[test_idx])) != 1:
            fail(f"LOCO_TEST_SET_HAS_MULTIPLE_COMPONENTS: {component}")

        expected_ids = set(str(x) for x in component_record["raw_ids"])
        actual_ids = set(df.iloc[test_idx]["raw_id"].astype(str))

        if expected_ids != actual_ids:
            fail(f"LOCO_COMPONENT_ROWS_DO_NOT_MATCH_FREEZE: {component}")

        component_alphas = {}

        for model_name in MODELS:
            features = p.MODEL_BLOCKS[model_name]
            context = f"loco_{component}_{model_name}"

            alpha, prediction, tuning_df = fit_and_predict(
                df,
                y,
                groups,
                train_idx,
                test_idx,
                features,
                context,
            )

            component_alphas[model_name] = alpha
            loco_prediction_arrays[model_name][test_idx] = prediction

            tuning_df = tuning_df.copy()
            tuning_df["component_id"] = component
            tuning_df["heldout_if30_group"] = held_group
            tuning_df["model"] = model_name
            tuning_df["selected"] = np.isclose(
                tuning_df["alpha"].astype(float),
                alpha,
            )
            loco_alpha_rows.extend(tuning_df.to_dict("records"))

        y_test = y[test_idx]

        m2_pred = loco_prediction_arrays["M2_chemistry"][test_idx]
        m3_pred = loco_prediction_arrays["M3_structure"][test_idx]

        m2_error = np.abs(y_test - m2_pred)
        m3_error = np.abs(y_test - m3_pred)

        m2_mae = float(m2_error.mean())
        m3_mae = float(m3_error.mean())
        improvement = m2_mae - m3_mae

        train_substitutions = set(
            df.iloc[train_idx]["substitution"].astype(str)
        )
        test_substitutions = set(
            df.iloc[test_idx]["substitution"].astype(str)
        )

        oov_categories = sorted(
            test_substitutions - train_substitutions
        )

        oov_records = int(
            df.iloc[test_idx]["substitution"]
            .astype(str)
            .isin(oov_categories)
            .sum()
        )

        loco_component_rows.append({
            "component_id": component,
            "if30_group": held_group,
            "pdb_ids": ";".join(
                sorted({str(x) for x in df.iloc[test_idx]["pdb_id"]})
            ),
            "records": len(test_idx),
            "M2_selected_alpha": component_alphas["M2_chemistry"],
            "M3_selected_alpha": component_alphas["M3_structure"],
            "M2_MAE": m2_mae,
            "M3_MAE": m3_mae,
            "D_i_M2_minus_M3": improvement,
            "positive_favors_M3": improvement > 0,
        })

        loco_oov_rows.append({
            "component_id": component,
            "if30_group": held_group,
            "heldout_records": len(test_idx),
            "training_substitution_categories": len(train_substitutions),
            "test_substitution_categories": len(test_substitutions),
            "OOV_substitution_categories": len(oov_categories),
            "OOV_category_names": ";".join(oov_categories),
            "OOV_records": oov_records,
            "OOV_record_fraction": oov_records / len(test_idx),
        })

        # Per-record paired predictions for this held-out component.
        for local_j, global_i in enumerate(test_idx):
            row = df.iloc[global_i]

            loco_prediction_rows.append({
                "raw_id": str(row["raw_id"]),
                "component_id": component,
                "if30_group": held_group,
                "pdb_id": str(row["pdb_id"]),
                "wt_aa": str(row["wt_aa"]),
                "mut_aa": str(row["mut_aa"]),
                "substitution": str(row["substitution"]),
                "ddG_mutation_kcal_mol": float(y[global_i]),
                "M2_selected_alpha": component_alphas["M2_chemistry"],
                "M3_selected_alpha": component_alphas["M3_structure"],
                "M2_chemistry_prediction": float(m2_pred[local_j]),
                "M3_structure_prediction": float(m3_pred[local_j]),
                "M2_chemistry_absolute_error": float(m2_error[local_j]),
                "M3_structure_absolute_error": float(m3_error[local_j]),
            })

        print(
            f"{component}: records={len(test_idx)}, "
            f"M2_MAE={m2_mae:.4f}, "
            f"M3_MAE={m3_mae:.4f}, "
            f"D_i={improvement:+.4f}"
        )

    for model_name in MODELS:
        if not np.isfinite(loco_prediction_arrays[model_name]).all():
            fail(f"INCOMPLETE_LOCO_PREDICTIONS: {model_name}")

    loco_predictions = (
        pd.DataFrame(loco_prediction_rows)
        .sort_values("raw_id", key=lambda s: s.astype(int))
        .reset_index(drop=True)
    )

    loco_components = (
        pd.DataFrame(loco_component_rows)
        .sort_values("component_id")
        .reset_index(drop=True)
    )

    loco_alpha = pd.DataFrame(loco_alpha_rows)
    loco_oov = (
        pd.DataFrame(loco_oov_rows)
        .sort_values("component_id")
        .reset_index(drop=True)
    )

    if len(loco_predictions) != len(df):
        fail("LOCO_PREDICTION_ROW_COUNT_MISMATCH")

    if loco_components["component_id"].nunique() != p.EXPECTED_GROUPS:
        fail("LOCO_COMPONENT_COUNT_MISMATCH")

    loco_differences = loco_components[
        [
            "component_id",
            "if30_group",
            "records",
            "M2_MAE",
            "M3_MAE",
            "D_i_M2_minus_M3",
            "positive_favors_M3",
        ]
    ].copy()

    # Resample paired component-level differences, not individual mutations.
    loco_bootstrap_input = pd.DataFrame({
        "component_id": loco_components["component_id"],
        "M2_chemistry": loco_components["M2_MAE"],
        "M3_structure": loco_components["M3_MAE"],
    })

    loco_bootstrap = paired_bootstrap(
        loco_bootstrap_input,
        "leave_one_component_out",
    )

    print("\nLOCO M2-M3 IMPROVEMENT:")
    print(loco_bootstrap["mean_macro_MAE_improvement"])
    print(
        "LOCO COMPONENT-BOOTSTRAP 95% CI:",
        loco_bootstrap["ci95_lower"],
        loco_bootstrap["ci95_upper"],
    )
    print(
        "Components favoring M3:",
        loco_bootstrap["groups_advanced_model_better"],
    )
    print(
        "Components favoring M2:",
        loco_bootstrap["groups_reference_better"],
    )

    # -----------------------------------------------------------------
    # WRITE EIGHT NON-OVERWRITING AUDIT ARTIFACTS
    # -----------------------------------------------------------------

    OUTPUT.mkdir(parents=True, exist_ok=False)

    reproduced.to_csv(
        OUTPUT / "fivefold_reproduction_predictions.csv",
        index=False,
    )
    fivefold_metrics.to_csv(
        OUTPUT / "fivefold_reproduction_metrics.csv",
        index=False,
    )
    loco_predictions.to_csv(
        OUTPUT / "loco_predictions.csv",
        index=False,
    )
    loco_components.to_csv(
        OUTPUT / "loco_component_metrics.csv",
        index=False,
    )
    loco_differences.to_csv(
        OUTPUT / "loco_paired_differences.csv",
        index=False,
    )
    loco_alpha.to_csv(
        OUTPUT / "loco_alpha_selection.csv",
        index=False,
    )
    loco_oov.to_csv(
        OUTPUT / "loco_oov_diagnostics.csv",
        index=False,
    )

    csv_artifacts = [
        "fivefold_reproduction_predictions.csv",
        "fivefold_reproduction_metrics.csv",
        "loco_predictions.csv",
        "loco_component_metrics.csv",
        "loco_paired_differences.csv",
        "loco_alpha_selection.csv",
        "loco_oov_diagnostics.csv",
    ]

    artifact_hashes = {
        name: sha256_file(OUTPUT / name)
        for name in csv_artifacts
    }

    manifest = {
        "project": "Silicon Virovore",
        "phase": "P6.2",
        "analysis": "Five-fold reproduction and LOCO sensitivity",
        "status": "COMPLETED",
        "created_utc": datetime.now(timezone.utc).isoformat(),

        "source": {
            "path": str(SOURCE),
            "sha256": source_hash,
            "records": len(df),
            "target": p.TARGET,
            "group_column": p.GROUP,
        },

        "implementation": {
            "path": str(Path(p.__file__)),
            "sha256": implementation_hash,
            "model_blocks": {
                name: list(p.MODEL_BLOCKS[name])
                for name in MODELS
            },
            "categorical_encoder": "OneHotEncoder(handle_unknown='ignore')",
            "numeric_preprocessing": "StandardScaler within training pipeline",
            "regressor": "Ridge(solver='lsqr')",
            "group_weighting": "Equal total training weight per IF30 group; normalized to mean 1",
            "inner_alpha_selection": "4-fold GroupKFold; select minimum macro-IF30 MAE",
            "alpha_grid": [float(x) for x in p.ALPHAS],
            "bootstrap_replicates": int(p.BOOTSTRAP_REPLICATES),
            "bootstrap_seed": int(p.BOOTSTRAP_SEED),
        },

        "frozen_split": {
            "path": str(FROZEN),
            "sha256": frozen_hash,
            "records_assigned": len(assignments),
            "connected_components": len(component_records),
            "fivefold_grouping": "Verified against frozen component assignments",
            "loco_rule": "Hold out one complete connected component per iteration",
        },

        "fivefold_reproduction": {
            "status": "PASS",
            "prediction_parity": parity,
            "bootstrap_summary_matches_original_p6_2": bootstrap_summary_match,
            "paired_component_bootstrap": fivefold_bootstrap,
        },

        "loco_sensitivity": {
            "status": "COMPLETED",
            "outer_iterations": len(loco_components),
            "heldout_components": len(loco_components),
            "training_components_per_iteration": p.EXPECTED_GROUPS - 1,
            "inner_folds": int(p.INNER_FOLDS),
            "prediction_records": len(loco_predictions),
            "paired_component_bootstrap": loco_bootstrap,
            "OOV_record_count": int(loco_oov["OOV_records"].sum()),
            "OOV_component_count": int(
                (loco_oov["OOV_records"] > 0).sum()
            ),
            "components_favoring_M3": int(
                loco_bootstrap["groups_advanced_model_better"]
            ),
            "components_favoring_M2": int(
                loco_bootstrap["groups_reference_better"]
            ),
        },

        "original_artifacts": {
            "oof_predictions_sha256": old_oof_hash,
            "outer_fold_metrics_sha256": old_metrics_hash,
            "summary_sha256": old_summary_hash,
            "overwritten": False,
        },

        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },

        "output_artifacts": artifact_hashes,
    }

    manifest_path = OUTPUT / "analysis_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n========== COMPLETE ==========")
    print("OUTPUT DIRECTORY:", OUTPUT)
    print("FIVE-FOLD PREDICTION PARITY: PASS")
    print("FIVE-FOLD ALPHA PARITY: PASS")
    print("FIVE-FOLD BOOTSTRAP PARITY: PASS")
    print("LOCO ITERATIONS:", len(loco_components))
    print("LOCO PREDICTIONS:", len(loco_predictions))
    print("ARTIFACTS WRITTEN:", len(csv_artifacts) + 1)
    print("MANIFEST:", manifest_path)


if __name__ == "__main__":
    main()

