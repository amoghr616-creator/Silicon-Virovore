#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)

# ================================================================
# CONFIGURATION
# ================================================================

BASE = Path("prototype4/results/phase6")

INPUT = (
    BASE
    / "integrated_training_v1"
    / "p6_experimental_structural_training_v1.csv"
)

OUTPUT = BASE / "p6_2_model_development_v1"

TARGET = "ddG_mutation_kcal_mol"
GROUP = "if30_group"

OUTER_FOLDS = 5
INNER_FOLDS = 4

ALPHAS = np.logspace(-3, 3, 13)

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20261125

EXPECTED_RECORDS = 218
EXPECTED_GROUPS = 19

# ================================================================
# FIXED AMINO-ACID PROPERTY SCALES
# ================================================================

# Kyte-Doolittle hydropathy scale.
HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5,
    "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
    "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
    "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
    "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Approximate side-chain volume scale, Å^3.
SIDECHAIN_VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1,
    "C": 108.5, "Q": 143.8, "E": 138.4, "G": 60.1,
    "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6,
    "M": 162.9, "F": 189.9, "P": 112.7, "S": 89.0,
    "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}

# Approximate integer side-chain charge at reference pH 7.
# Histidine is assigned neutral here; titration is not modeled.
FORMAL_CHARGE = {
    aa: 0 for aa in HYDROPATHY
}
FORMAL_CHARGE.update({
    "R": 1,
    "K": 1,
    "D": -1,
    "E": -1,
})

POLAR = set("RKNDEQHSTYC")
AROMATIC = set("FWHY")

# Simplified side-chain donor/acceptor propensity indicators.
# These are descriptors, not explicit hydrogen-bond assignments.
HBOND_DONOR = set("RKNQHWYST")
HBOND_ACCEPTOR = set("NDEQHSTY")

# ================================================================
# FEATURE DEFINITIONS
# ================================================================

CATEGORICAL = [
    "substitution",
]

CHEMISTRY = [
    "delta_hydropathy",
    "delta_sidechain_volume",
    "delta_formal_charge",
    "delta_polarity",
    "delta_aromaticity",
    "delta_hbond_donor",
    "delta_hbond_acceptor",
    "absolute_delta_volume",
    "charge_reversal",
    "charge_magnitude_change",
]

STRUCTURAL = [
    "relative_sasa_isolated",
    "relative_sasa_complex",
    "min_partner_heavy_atom_distance_A",
    "log_heavy_atom_contact_pairs",
    "log_partner_residue_contacts",
    "polar_NO_atom_pairs_3_5A",
    "min_polar_NO_distance_A",
]

INTERACTIONS = [
    "charge_change_x_burial",
    "hydropathy_change_x_burial",
    "volume_change_x_contact_density",
    "polarity_change_x_polar_contacts",
    "donor_change_x_polar_contacts",
    "acceptor_change_x_polar_contacts",
    "aromaticity_change_x_burial",
]

MODEL_BLOCKS = {
    "M1_substitution": (
        CATEGORICAL
    ),

    "M2_chemistry": (
        CATEGORICAL
        + CHEMISTRY
    ),

    "M3_structure": (
        CATEGORICAL
        + CHEMISTRY
        + STRUCTURAL
    ),

    "M4_context_interactions": (
        CATEGORICAL
        + CHEMISTRY
        + STRUCTURAL
        + INTERACTIONS
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ================================================================
# ENGINEER MUTATION-CHEMISTRY FEATURES
# ================================================================

def add_chemistry_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    wt = df["wt_aa"].astype(str).str.upper().str.strip()
    mut = df["mut_aa"].astype(str).str.upper().str.strip()

    valid = set(HYDROPATHY)

    invalid = (
        ~wt.isin(valid)
        | ~mut.isin(valid)
    )

    if invalid.any():
        raise ValueError(
            "UNSUPPORTED_AMINO_ACID_IDENTITIES:\n"
            + df.loc[
                invalid,
                ["raw_id", "wt_aa", "mut_aa"],
            ].head(10).to_string(index=False)
        )

    df["substitution"] = wt + ">" + mut

    def delta(table):
        return (
            mut.map(table).astype(float)
            - wt.map(table).astype(float)
        )

    df["delta_hydropathy"] = delta(HYDROPATHY)

    df["delta_sidechain_volume"] = delta(
        SIDECHAIN_VOLUME
    )

    df["delta_formal_charge"] = delta(
        FORMAL_CHARGE
    )

    polarity_scale = {
        aa: int(aa in POLAR)
        for aa in valid
    }

    aromatic_scale = {
        aa: int(aa in AROMATIC)
        for aa in valid
    }

    donor_scale = {
        aa: int(aa in HBOND_DONOR)
        for aa in valid
    }

    acceptor_scale = {
        aa: int(aa in HBOND_ACCEPTOR)
        for aa in valid
    }

    df["delta_polarity"] = delta(
        polarity_scale
    )

    df["delta_aromaticity"] = delta(
        aromatic_scale
    )

    df["delta_hbond_donor"] = delta(
        donor_scale
    )

    df["delta_hbond_acceptor"] = delta(
        acceptor_scale
    )

    df["absolute_delta_volume"] = (
        df["delta_sidechain_volume"].abs()
    )

    q_wt = wt.map(FORMAL_CHARGE)
    q_mut = mut.map(FORMAL_CHARGE)

    df["charge_reversal"] = (
        (q_wt * q_mut) < 0
    ).astype(float)

    df["charge_magnitude_change"] = (
        q_mut.abs() - q_wt.abs()
    )

    return df


# ================================================================
# STRUCTURE-CHEMISTRY INTERACTIONS
# ================================================================

def add_context_interactions(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    # This is the normalized fraction of maximum residue ASA
    # buried at the opposing protein interface.
    burial = (
        df["relative_sasa_isolated"]
        - df["relative_sasa_complex"]
    ).clip(lower=0)

    contacts = np.log1p(
        df["heavy_atom_contact_pairs_4_5A"]
    )

    polar_contacts = df[
        "polar_NO_atom_pairs_3_5A"
    ]

    df["charge_change_x_burial"] = (
        df["delta_formal_charge"] * burial
    )

    df["hydropathy_change_x_burial"] = (
        df["delta_hydropathy"] * burial
    )

    df["volume_change_x_contact_density"] = (
        df["absolute_delta_volume"] * contacts
    )

    df["polarity_change_x_polar_contacts"] = (
        df["delta_polarity"] * polar_contacts
    )

    df["donor_change_x_polar_contacts"] = (
        df["delta_hbond_donor"] * polar_contacts
    )

    df["acceptor_change_x_polar_contacts"] = (
        df["delta_hbond_acceptor"] * polar_contacts
    )

    df["aromaticity_change_x_burial"] = (
        df["delta_aromaticity"] * burial
    )

    # Log-transform right-skewed contact-count descriptors.
    df["log_heavy_atom_contact_pairs"] = contacts

    df["log_partner_residue_contacts"] = np.log1p(
        df["partner_residue_contacts_4_5A"]
    )

    return df


# ================================================================
# GROUP-BALANCED SAMPLE WEIGHTS
# ================================================================

def group_balanced_weights(groups: np.ndarray) -> np.ndarray:
    """
    Give each training IF30 group equal total weight.
    Normalize weights to mean 1.
    """

    groups = np.asarray(groups)

    unique, counts = np.unique(
        groups,
        return_counts=True,
    )

    count_map = dict(
        zip(unique, counts)
    )

    weights = np.array([
        1.0 / count_map[group]
        for group in groups
    ])

    weights *= (
        len(weights) / weights.sum()
    )

    return weights


# ================================================================
# MODEL
# ================================================================

def make_one_hot():

    import inspect

    kwargs = {
        "handle_unknown": "ignore",
    }

    if "sparse_output" in inspect.signature(
        OneHotEncoder
    ).parameters:
        kwargs["sparse_output"] = True
    else:
        kwargs["sparse"] = True

    return OneHotEncoder(**kwargs)


def make_model(
    feature_names: list[str],
    alpha: float,
):

    numeric = [
        name
        for name in feature_names
        if name != "substitution"
    ]

    transformers = [
        (
            "substitution",
            make_one_hot(),
            ["substitution"],
        ),
    ]

    if numeric:

        transformers.append(
            (
                "numeric",
                StandardScaler(),
                numeric,
            )
        )

    preprocess = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return Pipeline([
        ("preprocess", preprocess),
        (
            "ridge",
            Ridge(
                alpha=float(alpha),
                solver="lsqr",
            ),
        ),
    ])


# ================================================================
# METRICS
# ================================================================

def macro_mae(
    y_true,
    y_pred,
    groups,
):
    frame = pd.DataFrame({
        "group": np.asarray(groups),
        "error": np.abs(
            np.asarray(y_true)
            - np.asarray(y_pred)
        ),
    })

    return float(
        frame.groupby("group")["error"]
        .mean()
        .mean()
    )


def calculate_metrics(
    y_true,
    y_pred,
    groups,
):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    pearson = (
        float(pearsonr(y_true, y_pred)[0])
        if np.std(y_true) > 0 and np.std(y_pred) > 0
        else None
    )

    spearman = (
        float(spearmanr(y_true, y_pred)[0])
        if np.std(y_true) > 0 and np.std(y_pred) > 0
        else None
    )

    return {
        "pooled_MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "macro_IF30_MAE": macro_mae(
            y_true,
            y_pred,
            groups,
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "Pearson_r": pearson,
        "Spearman_rho": spearman,
    }


# ================================================================
# INNER GROUP-AWARE ALPHA SELECTION
# ================================================================

def select_alpha(
    X,
    y,
    groups,
    feature_names,
    context,
):

    cv = GroupKFold(
        n_splits=INNER_FOLDS
    )

    scores = []

    for alpha in ALPHAS:

        predictions = np.full(
            len(y),
            np.nan,
        )

        for train_idx, valid_idx in cv.split(
            X,
            y,
            groups,
        ):

            X_train = X.iloc[train_idx][feature_names]
            X_valid = X.iloc[valid_idx][feature_names]

            y_train = y[train_idx]
            group_train = groups[train_idx]

            weights = group_balanced_weights(
                group_train
            )

            model = make_model(
                feature_names,
                alpha,
            )

            model.fit(
                X_train,
                y_train,
                ridge__sample_weight=weights,
            )

            predictions[valid_idx] = model.predict(
                X_valid
            )

        if not np.isfinite(predictions).all():
            raise RuntimeError(
                f"INCOMPLETE_INNER_PREDICTIONS:{context}"
            )

        score = macro_mae(
            y,
            predictions,
            groups,
        )

        scores.append({
            "context": context,
            "alpha": float(alpha),
            "inner_macro_MAE": score,
        })

    score_df = pd.DataFrame(scores)

    best = score_df.sort_values(
        ["inner_macro_MAE", "alpha"]
    ).iloc[0]

    return float(best["alpha"]), score_df


# ================================================================
# PAIRED GROUP BOOTSTRAP
# ================================================================

def paired_group_bootstrap(
    group_errors,
    reference,
    advanced,
    seed,
):

    improvement = (
        group_errors[reference].to_numpy()
        - group_errors[advanced].to_numpy()
    )

    # Positive = advanced model has lower MAE.
    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0,
        len(improvement),
        size=(
            BOOTSTRAP_REPLICATES,
            len(improvement),
        ),
    )

    samples = improvement[indices].mean(axis=1)

    low, high = np.quantile(
        samples,
        [0.025, 0.975],
    )

    return {
        "comparison": f"{reference} vs {advanced}",
        "mean_macro_MAE_improvement": float(
            improvement.mean()
        ),
        "ci95_lower": float(low),
        "ci95_upper": float(high),
        "groups_advanced_model_better": int(
            np.sum(improvement > 0)
        ),
        "groups_tied": int(
            np.sum(np.isclose(improvement, 0))
        ),
        "groups_reference_better": int(
            np.sum(improvement < 0)
        ),
        "positive_favors_advanced_model": True,
    }


# ================================================================
# MAIN
# ================================================================

def main():

    if OUTPUT.exists():
        raise FileExistsError(
            f"OUTPUT_ALREADY_EXISTS:{OUTPUT}"
        )

    df = pd.read_csv(INPUT)

    if len(df) != EXPECTED_RECORDS:
        raise RuntimeError(
            f"EXPECTED_{EXPECTED_RECORDS}_ROWS_GOT_{len(df)}"
        )

    if df.raw_id.duplicated().any():
        raise RuntimeError("DUPLICATE_RAW_IDS")

    if df[GROUP].nunique() != EXPECTED_GROUPS:
        raise RuntimeError(
            f"EXPECTED_{EXPECTED_GROUPS}_GROUPS_GOT_{df[GROUP].nunique()}"
        )

    if not df.feature_status.eq("PASS").all():
        raise RuntimeError("NONPASSING_STRUCTURAL_ROWS")

    # ------------------------------------------------------------
    # FEATURE ENGINEERING
    # ------------------------------------------------------------

    df = add_chemistry_features(df)

    df = add_context_interactions(df)

    y = pd.to_numeric(
        df[TARGET],
        errors="raise",
    ).to_numpy(dtype=float)

    groups = df[GROUP].astype(str).to_numpy()

    models = list(MODEL_BLOCKS)

    # Preserve the same fixed outer splits for every model.
    outer_cv = GroupKFold(
        n_splits=OUTER_FOLDS
    )

    splits = list(
        outer_cv.split(
            df,
            y,
            groups,
        )
    )

    oof_predictions = {
        name: np.full(
            len(df),
            np.nan,
        )
        for name in models
    }

    fold_ids = np.full(
        len(df),
        -1,
        dtype=int,
    )

    fold_results = []
    tuning_results = []

    fitted_final_models = {}
    final_alpha_results = {}

    print("\n========== P6.2 NESTED GROUP VALIDATION ==========")

    for fold, (
        train_idx,
        test_idx,
    ) in enumerate(
        splits,
        start=1,
    ):

        group_train = groups[train_idx]
        group_test = groups[test_idx]

        fold_ids[test_idx] = fold

        print(
            f"\nOUTER FOLD {fold}: "
            f"train={len(train_idx)}, "
            f"test={len(test_idx)}, "
            f"train_groups={len(np.unique(group_train))}, "
            f"test_groups={len(np.unique(group_test))}"
        )

        for name, feature_names in MODEL_BLOCKS.items():

            context = f"fold_{fold}_{name}"

            best_alpha, tuning_df = select_alpha(
                df.iloc[train_idx],
                y[train_idx],
                group_train,
                feature_names,
                context,
            )

            tuning_results.extend(
                tuning_df.to_dict("records")
            )

            weights = group_balanced_weights(
                group_train
            )

            model = make_model(
                feature_names,
                best_alpha,
            )

            model.fit(
                df.iloc[train_idx][feature_names],
                y[train_idx],
                ridge__sample_weight=weights,
            )

            pred = model.predict(
                df.iloc[test_idx][feature_names]
            )

            oof_predictions[name][test_idx] = pred

            fold_metric = calculate_metrics(
                y[test_idx],
                pred,
                group_test,
            )

            fold_results.append({
                "fold": fold,
                "model": name,
                "alpha": best_alpha,
                **fold_metric,
            })

            print(
                f"  {name}: "
                f"alpha={best_alpha:.5g}, "
                f"macro_MAE={fold_metric['macro_IF30_MAE']:.4f}"
            )

    for name, pred in oof_predictions.items():
        if not np.isfinite(pred).all():
            raise RuntimeError(
                f"INCOMPLETE_OOF_PREDICTIONS:{name}"
            )

    # ------------------------------------------------------------
    # OUTER OUT-OF-FOLD RESULTS
    # ------------------------------------------------------------

    summary_metrics = {}

    for name in models:

        summary_metrics[name] = calculate_metrics(
            y,
            oof_predictions[name],
            groups,
        )

    print("\n========== OUT-OF-FOLD MODEL COMPARISON ==========")

    for name in models:

        metrics = summary_metrics[name]

        print(
            f"{name:28s} "
            f"Macro MAE={metrics['macro_IF30_MAE']:.5f} "
            f"Pooled MAE={metrics['pooled_MAE']:.5f} "
            f"RMSE={metrics['RMSE']:.5f}"
        )

    # ------------------------------------------------------------
    # PER-GROUP ERRORS
    # ------------------------------------------------------------

    error_frame = pd.DataFrame({
        "if30_group": groups,
    })

    group_error_columns = {}

    for name in models:

        error_frame[f"{name}_absolute_error"] = (
            np.abs(
                y - oof_predictions[name]
            )
        )

        group_error_columns[name] = (
            f"{name}_absolute_error"
        )

    group_errors = (
        error_frame.groupby("if30_group")
        .mean(numeric_only=True)
        .rename(columns={
            value: key
            for key, value in group_error_columns.items()
        })
        .reset_index()
    )

    # ------------------------------------------------------------
    # FEATURE BLOCK CONTRIBUTION
    # ------------------------------------------------------------

    comparisons = [
        ("M1_substitution", "M2_chemistry"),
        ("M2_chemistry", "M3_structure"),
        ("M3_structure", "M4_context_interactions"),
        ("M2_chemistry", "M4_context_interactions"),
        ("M1_substitution", "M4_context_interactions"),
    ]

    comparison_results = []

    for reference, advanced in comparisons:

        result = paired_group_bootstrap(
            group_errors,
            reference,
            advanced,
            BOOTSTRAP_SEED,
        )

        comparison_results.append(result)

    print("\n========== FEATURE BLOCK CONTRIBUTION ==========")

    for result in comparison_results:

        print(
            f"\n{result['comparison']}"
        )

        print(
            "Macro MAE improvement:",
            round(
                result["mean_macro_MAE_improvement"],
                6,
            ),
        )

        print(
            "95% CI:",
            (
                round(result["ci95_lower"], 6),
                round(result["ci95_upper"], 6),
            ),
        )

        print(
            "Groups favoring advanced model:",
            result["groups_advanced_model_better"],
        )

    # ------------------------------------------------------------
    # FINAL DEVELOPMENT MODELS
    # ------------------------------------------------------------

    for name, feature_names in MODEL_BLOCKS.items():

        best_alpha, tuning_df = select_alpha(
            df,
            y,
            groups,
            feature_names,
            f"full_development_{name}",
        )

        tuning_results.extend(
            tuning_df.to_dict("records")
        )

        weights = group_balanced_weights(
            groups
        )

        model = make_model(
            feature_names,
            best_alpha,
        )

        model.fit(
            df[feature_names],
            y,
            ridge__sample_weight=weights,
        )

        fitted_final_models[name] = model

        final_alpha_results[name] = best_alpha

    # ------------------------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------------------------

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    oof = df[
        [
            "raw_id",
            "complex_id",
            "pdb_id",
            GROUP,
            "wt_aa",
            "mut_aa",
            TARGET,
        ]
    ].copy()

    oof["substitution"] = df["substitution"]
    oof["outer_fold"] = fold_ids

    for name in models:

        oof[f"{name}_prediction"] = (
            oof_predictions[name]
        )

        oof[f"{name}_absolute_error"] = (
            np.abs(
                y - oof_predictions[name]
            )
        )

    oof.to_csv(
        OUTPUT / "outer_oof_predictions.csv",
        index=False,
    )

    group_errors.to_csv(
        OUTPUT / "per_IF30_group_errors.csv",
        index=False,
    )

    pd.DataFrame(
        fold_results
    ).to_csv(
        OUTPUT / "outer_fold_metrics.csv",
        index=False,
    )

    pd.DataFrame(
        tuning_results
    ).to_csv(
        OUTPUT / "inner_alpha_tuning.csv",
        index=False,
    )

    pd.DataFrame(
        comparison_results
    ).to_csv(
        OUTPUT / "feature_block_comparisons.csv",
        index=False,
    )

    for name, model in fitted_final_models.items():

        joblib.dump(
            model,
            OUTPUT / f"{name}.joblib",
        )

    summary = {

        "project": "Silicon Virovore",
        "phase": "P6.2",

        "status": "COMPLETED",

        "development_records": len(df),

        "IF30_groups": int(
            df[GROUP].nunique()
        ),

        "PDB_complexes": int(
            df.pdb_id.nunique()
        ),

        "outer_validation": (
            "Five-fold GroupKFold by IF30 group"
        ),

        "inner_validation": (
            "Four-fold GroupKFold by IF30 group"
        ),

        "fitting_weights": (
            "Equal total training weight per IF30 group"
        ),

        "regressor": "Ridge",

        "alpha_grid": ALPHAS.tolist(),

        "models": summary_metrics,

        "feature_block_comparisons": comparison_results,

        "final_development_alphas": final_alpha_results,

        "features": {
            name: feature_list
            for name, feature_list in MODEL_BLOCKS.items()
        },

        "input_sha256": sha256_file(INPUT),

        "independent_NM_test_used": False,

        "independent_external_validation": False,

        "HERVK_experimental_binding_validated": False,

        "hotspot_superiority_established": False,

        "interpretation": (
            "Outer-fold predictions estimate internal generalization "
            "to held-out IF30 groups. Positive paired MAE improvement "
            "favors the advanced feature block. A confidence interval "
            "that excludes zero supports an internal improvement. "
            "No external or HERV-K experimental claim is established."
        ),
    }

    with (
        OUTPUT / "p6_2_summary.json"
    ).open("w") as f:

        json.dump(
            summary,
            f,
            indent=2,
            allow_nan=False,
        )

    print("\n========== P6.2 COMPLETE ==========")

    print("Results:", OUTPUT)

    print("\nFinal feature comparison:")

    print(
        "M2 chemistry MAE:",
        summary_metrics["M2_chemistry"]["macro_IF30_MAE"],
    )

    print(
        "M3 structure MAE:",
        summary_metrics["M3_structure"]["macro_IF30_MAE"],
    )

    print(
        "M4 interaction MAE:",
        summary_metrics["M4_context_interactions"]["macro_IF30_MAE"],
    )

    print("\nExternal NM test used: NO")
    print("===================================")


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            f"[FATAL] {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)
