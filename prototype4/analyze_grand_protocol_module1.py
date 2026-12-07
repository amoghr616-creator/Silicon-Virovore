#!/usr/bin/env python3
"""AmphiMize Grand Protocol v1, Module 1.

This module analyzes already-saved P6.2 LOCO predictions.  It does not fit
models, alter the P6.2 inputs, or make experimental or therapeutic claims.
All rankings are retrospective analyses of the supplied predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


EXPECTED_RECORDS = 218
EXPECTED_COMPONENTS = 19
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261125
MAE_TOLERANCE = 1e-10
OUTCOME = "ddG_mutation_kcal_mol"
M2_PREDICTION = "M2_chemistry_prediction"
M3_PREDICTION = "M3_structure_prediction"
GROUP = "if30_group"
COMPONENT = "component_id"
RAW_ID = "raw_id"

MODULE_ROOT = Path(__file__).resolve().parent
P6_2_ROOT = MODULE_ROOT / "results" / "phase6" / "p6_2_loco_sensitivity_v1"
DEFAULT_PREDICTIONS = P6_2_ROOT / "loco_predictions.csv"
DEFAULT_COMPONENT_METRICS = P6_2_ROOT / "loco_component_metrics.csv"
DEFAULT_INPUT_MANIFEST = P6_2_ROOT / "analysis_manifest.json"
DEFAULT_OUTPUT = (
    MODULE_ROOT
    / "results"
    / "phase6"
    / "grand_protocol_v1"
    / "module1_ranking_enrichment"
)

EXPECTED_INPUT_SHA256 = {
    "predictions": "0f1cd58f67a33ac446785fd5598c9964c29c570d1c83343106142e417ee59a90",
    "component_metrics": "5c7fedb9db6b90e710850c1783c94ae1ba7edbd7fea0c85c0f5ef682ec5cb366",
    "analysis_manifest": "f58c5e6f68af6b1eb8027af679d722a29e2bcca6ee0c33c9aa504324335acbee",
}

SELECTION_FRACTIONS = (0.10, 0.20)
MODEL_COLUMNS = {
    "M2_chemistry": M2_PREDICTION,
    "M3_structure": M3_PREDICTION,
}

PREDICTION_COLUMNS = {
    RAW_ID,
    COMPONENT,
    GROUP,
    OUTCOME,
    M2_PREDICTION,
    M3_PREDICTION,
}
COMPONENT_METRIC_COLUMNS = {
    COMPONENT,
    GROUP,
    "records",
    "M2_MAE",
    "M3_MAE",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _absolute(path: str | Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _finite_numeric(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"NONFINITE_VALUES:{label}:{column}")
        frame[column] = values.astype(float)


def _require_nonempty_identifiers(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    for column in columns:
        values = frame[column]
        if values.isna().any() or values.astype(str).str.strip().eq("").any():
            raise ValueError(f"MISSING_IDENTIFIERS:{label}:{column}")


def _assert_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise ValueError(f"INPUT_FILE_MISSING:{label}:{path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(
            f"INPUT_HASH_MISMATCH:{label}:expected={expected}:observed={observed}"
        )
    return observed


def _validate_component_mappings(predictions: pd.DataFrame, metrics: pd.DataFrame) -> None:
    prediction_group_components = predictions.groupby(GROUP)[COMPONENT].nunique()
    if not (prediction_group_components == 1).all():
        raise ValueError("IF30_GROUP_TO_COMPONENT_MAPPING_INVALID")

    prediction_component_groups = predictions.groupby(COMPONENT)[GROUP].nunique()
    if not (prediction_component_groups == 1).all():
        raise ValueError("COMPONENT_TO_IF30_GROUP_MAPPING_INVALID")

    metric_group_components = metrics.groupby(GROUP)[COMPONENT].nunique()
    if not (metric_group_components == 1).all():
        raise ValueError("COMPONENT_METRICS_IF30_GROUP_MAPPING_INVALID")

    metric_component_groups = metrics.groupby(COMPONENT)[GROUP].nunique()
    if not (metric_component_groups == 1).all():
        raise ValueError("COMPONENT_METRICS_COMPONENT_MAPPING_INVALID")

    prediction_mapping = (
        predictions[[COMPONENT, GROUP]]
        .drop_duplicates()
        .sort_values([COMPONENT, GROUP])
        .reset_index(drop=True)
    )
    metric_mapping = (
        metrics[[COMPONENT, GROUP]]
        .drop_duplicates()
        .sort_values([COMPONENT, GROUP])
        .reset_index(drop=True)
    )
    if not prediction_mapping.equals(metric_mapping):
        raise ValueError("PREDICTION_COMPONENT_MAPPING_MISMATCH")


def _verify_component_mae(predictions: pd.DataFrame, metrics: pd.DataFrame) -> None:
    for row in metrics.itertuples(index=False):
        group = predictions[predictions[GROUP].eq(getattr(row, GROUP))]
        if len(group) != int(getattr(row, "records")):
            raise ValueError(
                f"COMPONENT_RECORD_COUNT_MISMATCH:{getattr(row, COMPONENT)}"
            )
        m2_mae = float(np.mean(np.abs(group[OUTCOME] - group[M2_PREDICTION])))
        m3_mae = float(np.mean(np.abs(group[OUTCOME] - group[M3_PREDICTION])))
        if not np.isclose(m2_mae, float(getattr(row, "M2_MAE")), atol=MAE_TOLERANCE, rtol=0):
            raise ValueError(
                f"COMPONENT_MAE_MISMATCH:{getattr(row, COMPONENT)}:M2"
            )
        if not np.isclose(m3_mae, float(getattr(row, "M3_MAE")), atol=MAE_TOLERANCE, rtol=0):
            raise ValueError(
                f"COMPONENT_MAE_MISMATCH:{getattr(row, COMPONENT)}:M3"
            )


def load_and_validate_inputs(
    predictions_path: str | Path = DEFAULT_PREDICTIONS,
    component_metrics_path: str | Path = DEFAULT_COMPONENT_METRICS,
    input_manifest_path: str | Path = DEFAULT_INPUT_MANIFEST,
    expected_hashes: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Load the immutable P6.2 artifacts after validating their provenance."""
    predictions_path = _absolute(predictions_path)
    component_metrics_path = _absolute(component_metrics_path)
    input_manifest_path = _absolute(input_manifest_path)
    expected = expected_hashes or EXPECTED_INPUT_SHA256

    hashes = {
        "predictions": _assert_hash(predictions_path, expected["predictions"], "predictions"),
        "component_metrics": _assert_hash(
            component_metrics_path,
            expected["component_metrics"],
            "component_metrics",
        ),
        "analysis_manifest": _assert_hash(
            input_manifest_path,
            expected["analysis_manifest"],
            "analysis_manifest",
        ),
    }

    try:
        predictions = pd.read_csv(
            predictions_path,
            dtype={RAW_ID: str, COMPONENT: str, GROUP: str},
        )
        metrics = pd.read_csv(
            component_metrics_path,
            dtype={COMPONENT: str, GROUP: str},
        )
        json.loads(input_manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"INPUT_READ_FAILED:{type(exc).__name__}:{exc}") from exc

    missing_prediction_columns = sorted(PREDICTION_COLUMNS - set(predictions.columns))
    if missing_prediction_columns:
        raise ValueError(f"MISSING_PREDICTION_COLUMNS:{missing_prediction_columns}")
    missing_metric_columns = sorted(COMPONENT_METRIC_COLUMNS - set(metrics.columns))
    if missing_metric_columns:
        raise ValueError(f"MISSING_COMPONENT_METRIC_COLUMNS:{missing_metric_columns}")

    if len(predictions) != EXPECTED_RECORDS:
        raise ValueError(f"EXPECTED_{EXPECTED_RECORDS}_PREDICTIONS_GOT_{len(predictions)}")
    if predictions[RAW_ID].duplicated().any():
        raise ValueError("DUPLICATE_RAW_IDS")
    if predictions[GROUP].nunique() != EXPECTED_COMPONENTS:
        raise ValueError(
            f"EXPECTED_{EXPECTED_COMPONENTS}_IF30_GROUPS_GOT_{predictions[GROUP].nunique()}"
        )
    if len(metrics) != EXPECTED_COMPONENTS:
        raise ValueError(f"EXPECTED_{EXPECTED_COMPONENTS}_COMPONENT_METRICS_GOT_{len(metrics)}")
    if metrics[COMPONENT].duplicated().any() or metrics[GROUP].duplicated().any():
        raise ValueError("DUPLICATE_COMPONENT_METRICS_IDENTIFIERS")

    _require_nonempty_identifiers(predictions, [RAW_ID, COMPONENT, GROUP], "predictions")
    _require_nonempty_identifiers(metrics, [COMPONENT, GROUP], "component_metrics")
    _finite_numeric(predictions, [OUTCOME, M2_PREDICTION, M3_PREDICTION], "predictions")
    _finite_numeric(metrics, ["records", "M2_MAE", "M3_MAE"], "component_metrics")

    if not np.all(metrics["records"].to_numpy(dtype=float) % 1 == 0):
        raise ValueError("NONINTEGER_COMPONENT_RECORD_COUNTS")

    _validate_component_mappings(predictions, metrics)
    _verify_component_mae(predictions, metrics)
    return predictions, metrics, hashes


def _correlation(y: pd.Series | np.ndarray, prediction: pd.Series | np.ndarray, method: str) -> float | None:
    y_values = np.asarray(y, dtype=float)
    prediction_values = np.asarray(prediction, dtype=float)
    if len(y_values) < 2 or np.unique(y_values).size < 2 or np.unique(prediction_values).size < 2:
        return None
    if method == "spearman":
        value = spearmanr(y_values, prediction_values).statistic
    else:
        value = pearsonr(y_values, prediction_values).statistic
    return float(value) if np.isfinite(value) else None


def _pooled_mae(predictions: pd.DataFrame, prediction_column: str) -> float:
    return float(np.mean(np.abs(predictions[OUTCOME] - predictions[prediction_column])))


def _macro_component_mae(predictions: pd.DataFrame, prediction_column: str) -> float:
    values = (
        predictions.assign(
            _absolute_error=np.abs(predictions[OUTCOME] - predictions[prediction_column])
        )
        .groupby(COMPONENT)["_absolute_error"]
        .mean()
    )
    return float(values.mean())


def compute_ranking_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "outcome": OUTCOME,
        "record_count": int(len(predictions)),
        "component_count": int(predictions[COMPONENT].nunique()),
        "models": {},
        "paired_differences": {},
    }
    for model, prediction_column in MODEL_COLUMNS.items():
        metrics["models"][model] = {
            "prediction_column": prediction_column,
            "global_spearman_rho": _correlation(predictions[OUTCOME], predictions[prediction_column], "spearman"),
            "global_pearson_r": _correlation(predictions[OUTCOME], predictions[prediction_column], "pearson"),
            "pooled_mae_kcal_mol": _pooled_mae(predictions, prediction_column),
            "macro_component_mae_kcal_mol": _macro_component_mae(predictions, prediction_column),
        }

    m2 = metrics["models"]["M2_chemistry"]
    m3 = metrics["models"]["M3_structure"]
    metrics["paired_differences"] = {
        "delta_spearman_M3_minus_M2": (
            None
            if m2["global_spearman_rho"] is None or m3["global_spearman_rho"] is None
            else m3["global_spearman_rho"] - m2["global_spearman_rho"]
        ),
        "delta_pearson_M3_minus_M2": (
            None
            if m2["global_pearson_r"] is None or m3["global_pearson_r"] is None
            else m3["global_pearson_r"] - m2["global_pearson_r"]
        ),
        "delta_MAE_M2_minus_M3": (
            m2["pooled_mae_kcal_mol"] - m3["pooled_mae_kcal_mol"]
        ),
    }
    return metrics


def compute_within_component_correlations(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = []
    for component_id, group in predictions.groupby(COMPONENT, sort=True):
        reasons = []
        if len(group) < 5:
            reasons.append("fewer_than_5_records")
        if group[OUTCOME].nunique() < 2:
            reasons.append("experimental_target_constant")
        if group[M2_PREDICTION].nunique() < 2:
            reasons.append("M2_prediction_constant")
        if group[M3_PREDICTION].nunique() < 2:
            reasons.append("M3_prediction_constant")

        eligible = not reasons
        m2_rho = _correlation(group[OUTCOME], group[M2_PREDICTION], "spearman") if eligible else None
        m3_rho = _correlation(group[OUTCOME], group[M3_PREDICTION], "spearman") if eligible else None
        rows.append({
            "component_id": component_id,
            "if30_group": group[GROUP].iloc[0],
            "record_count": int(len(group)),
            "m2_spearman_rho": m2_rho,
            "m3_spearman_rho": m3_rho,
            "paired_difference_m3_minus_m2": (
                None if m2_rho is None or m3_rho is None else m3_rho - m2_rho
            ),
            "eligible": bool(eligible),
            "exclusion_reason": ";".join(reasons),
        })

    table = pd.DataFrame(rows).sort_values("component_id").reset_index(drop=True)
    eligible_rows = table[table["eligible"]]
    summary = {
        "eligible_component_count": int(len(eligible_rows)),
        "ineligible_component_count": int(len(table) - len(eligible_rows)),
        "m2_mean_rho": float(eligible_rows["m2_spearman_rho"].mean()) if len(eligible_rows) else None,
        "m2_median_rho": float(eligible_rows["m2_spearman_rho"].median()) if len(eligible_rows) else None,
        "m3_mean_rho": float(eligible_rows["m3_spearman_rho"].mean()) if len(eligible_rows) else None,
        "m3_median_rho": float(eligible_rows["m3_spearman_rho"].median()) if len(eligible_rows) else None,
        "mean_paired_improvement": float(eligible_rows["paired_difference_m3_minus_m2"].mean()) if len(eligible_rows) else None,
        "median_paired_improvement": float(eligible_rows["paired_difference_m3_minus_m2"].median()) if len(eligible_rows) else None,
    }
    return table, summary


def draw_component_indices(
    component_count: int,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    if component_count <= 0 or replicates <= 0:
        raise ValueError("BOOTSTRAP_COUNTS_MUST_BE_POSITIVE")
    rng = np.random.default_rng(seed)
    return rng.integers(0, component_count, size=(replicates, component_count))


def _sample_components(
    predictions: pd.DataFrame,
    component_ids: list[str],
    draw: np.ndarray,
) -> pd.DataFrame:
    parts = []
    for copy_number, component_index in enumerate(draw):
        component_id = component_ids[int(component_index)]
        part = predictions[predictions[COMPONENT].eq(component_id)].copy()
        part["_bootstrap_component_copy"] = copy_number
        part["_bootstrap_row_order"] = np.arange(len(part))
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _top_count(record_count: int, fraction: float) -> int:
    return int(math.ceil(record_count * fraction))


def select_top_candidates(
    predictions: pd.DataFrame,
    model: str,
    ranking_method: str,
    fraction: float,
) -> pd.DataFrame:
    if model not in MODEL_COLUMNS:
        raise ValueError(f"UNKNOWN_MODEL:{model}")
    if ranking_method not in {"pooled_raw_prediction", "within_component_percentile"}:
        raise ValueError(f"UNKNOWN_RANKING_METHOD:{ranking_method}")

    prediction_column = MODEL_COLUMNS[model]
    ranked = predictions.copy()
    ranked["_raw_id_sort"] = ranked[RAW_ID].astype(str)
    if ranking_method == "pooled_raw_prediction":
        ranked["_ranking_score"] = ranked[prediction_column]
    else:
        group_key = (
            "_bootstrap_component_copy"
            if "_bootstrap_component_copy" in ranked
            else COMPONENT
        )
        ranked["_ranking_score"] = ranked.groupby(group_key)[prediction_column].rank(
            method="average",
            ascending=True,
            pct=True,
        )

    sort_columns = ["_ranking_score", "_raw_id_sort"]
    if "_bootstrap_row_order" in ranked:
        sort_columns.append("_bootstrap_row_order")
    ranked = ranked.sort_values(sort_columns, kind="mergesort").head(_top_count(len(ranked), fraction))
    return ranked.drop(columns=[column for column in ["_raw_id_sort", "_ranking_score"] if column in ranked])


def _enrichment_summary(
    selected: pd.DataFrame,
    baseline_mean: float,
    baseline_non_destabilizing_fraction: float,
) -> dict[str, Any]:
    mean_ddg = float(selected[OUTCOME].mean())
    non_destabilizing_fraction = float((selected[OUTCOME] <= 0).mean())
    return {
        "number_selected": int(len(selected)),
        "mean_experimental_ddG_kcal_mol": mean_ddg,
        "median_experimental_ddG_kcal_mol": float(selected[OUTCOME].median()),
        "non_destabilizing_fraction": non_destabilizing_fraction,
        "distinct_components": int(selected[COMPONENT].nunique()),
        "mean_ddG_improvement_vs_full_cohort": baseline_mean - mean_ddg,
        "non_destabilizing_fraction_improvement_vs_full_cohort": (
            non_destabilizing_fraction - baseline_non_destabilizing_fraction
        ),
    }


def compute_top_candidate_enrichment(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline_mean = float(predictions[OUTCOME].mean())
    baseline_non_destabilizing_fraction = float((predictions[OUTCOME] <= 0).mean())
    enrichment_rows = [{
        "row_type": "FULL_COHORT_BASELINE",
        "selection_fraction": "full_cohort",
        "selection_size": int(len(predictions)),
        "model": "FULL_COHORT",
        "ranking_method": "full_cohort_baseline",
        "prediction_column": "",
        **_enrichment_summary(predictions, baseline_mean, baseline_non_destabilizing_fraction),
        "paired_M2_mean_experimental_ddG_kcal_mol": None,
        "paired_M3_mean_experimental_ddG_kcal_mol": None,
        "paired_M3_minus_M2_mean_experimental_ddG_kcal_mol": None,
        "paired_M2_non_destabilizing_fraction": None,
        "paired_M3_non_destabilizing_fraction": None,
        "paired_M3_minus_M2_non_destabilizing_fraction": None,
    }]
    selected_rows = []

    for fraction in SELECTION_FRACTIONS:
        selection_size = _top_count(len(predictions), fraction)
        for ranking_method in ("pooled_raw_prediction", "within_component_percentile"):
            by_model = {}
            for model, prediction_column in MODEL_COLUMNS.items():
                selected = select_top_candidates(predictions, model, ranking_method, fraction)
                by_model[model] = selected
                summary = _enrichment_summary(
                    selected,
                    baseline_mean,
                    baseline_non_destabilizing_fraction,
                )
                enrichment_rows.append({
                    "row_type": "MODEL",
                    "selection_fraction": fraction,
                    "selection_size": selection_size,
                    "model": model,
                    "ranking_method": ranking_method,
                    "prediction_column": prediction_column,
                    **summary,
                    "paired_M2_mean_experimental_ddG_kcal_mol": None,
                    "paired_M3_mean_experimental_ddG_kcal_mol": None,
                    "paired_M3_minus_M2_mean_experimental_ddG_kcal_mol": None,
                    "paired_M2_non_destabilizing_fraction": None,
                    "paired_M3_non_destabilizing_fraction": None,
                    "paired_M3_minus_M2_non_destabilizing_fraction": None,
                })
                for rank, (_, row) in enumerate(selected.iterrows(), start=1):
                    selected_rows.append({
                        "selection_fraction": fraction,
                        "selection_size": selection_size,
                        "model": model,
                        "ranking_method": ranking_method,
                        "rank": rank,
                        RAW_ID: row[RAW_ID],
                        COMPONENT: row[COMPONENT],
                        GROUP: row[GROUP],
                        "predicted_ddG_kcal_mol": float(row[prediction_column]),
                        OUTCOME: float(row[OUTCOME]),
                        "non_destabilizing": bool(row[OUTCOME] <= 0),
                    })

            m2_summary = _enrichment_summary(by_model["M2_chemistry"], baseline_mean, baseline_non_destabilizing_fraction)
            m3_summary = _enrichment_summary(by_model["M3_structure"], baseline_mean, baseline_non_destabilizing_fraction)
            enrichment_rows.append({
                "row_type": "PAIRED_M2_VS_M3",
                "selection_fraction": fraction,
                "selection_size": selection_size,
                "model": "M2_vs_M3",
                "ranking_method": ranking_method,
                "prediction_column": "",
                "number_selected": selection_size,
                "mean_experimental_ddG_kcal_mol": None,
                "median_experimental_ddG_kcal_mol": None,
                "non_destabilizing_fraction": None,
                "distinct_components": None,
                "mean_ddG_improvement_vs_full_cohort": None,
                "non_destabilizing_fraction_improvement_vs_full_cohort": None,
                "paired_M2_mean_experimental_ddG_kcal_mol": m2_summary["mean_experimental_ddG_kcal_mol"],
                "paired_M3_mean_experimental_ddG_kcal_mol": m3_summary["mean_experimental_ddG_kcal_mol"],
                "paired_M3_minus_M2_mean_experimental_ddG_kcal_mol": (
                    m3_summary["mean_experimental_ddG_kcal_mol"]
                    - m2_summary["mean_experimental_ddG_kcal_mol"]
                ),
                "paired_M2_non_destabilizing_fraction": m2_summary["non_destabilizing_fraction"],
                "paired_M3_non_destabilizing_fraction": m3_summary["non_destabilizing_fraction"],
                "paired_M3_minus_M2_non_destabilizing_fraction": (
                    m3_summary["non_destabilizing_fraction"]
                    - m2_summary["non_destabilizing_fraction"]
                ),
            })

    return pd.DataFrame(enrichment_rows), pd.DataFrame(selected_rows)


def _percentile_interval(values: list[float]) -> list[float] | None:
    if not values:
        return None
    low, high = np.quantile(np.asarray(values, dtype=float), [0.025, 0.975])
    return [float(low), float(high)]


def compute_component_bootstrap_intervals(
    predictions: pd.DataFrame,
    within_component: pd.DataFrame,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    draws = draw_component_indices(predictions[COMPONENT].nunique(), replicates, seed)
    component_ids = sorted(predictions[COMPONENT].unique())
    grouped_within = within_component.set_index("component_id")
    component_frames = {
        component_id: predictions[predictions[COMPONENT].eq(component_id)]
        for component_id in component_ids
    }

    samples: dict[str, list[float]] = {}
    undefined: dict[str, int] = {}

    def add_sample(key: str, value: float | None) -> None:
        if value is None or not np.isfinite(value):
            undefined[key] = undefined.get(key, 0) + 1
        else:
            samples.setdefault(key, []).append(float(value))

    for draw in draws:
        sampled_parts = []
        for copy_number, component_index in enumerate(draw):
            part = component_frames[component_ids[int(component_index)]].copy()
            part["_bootstrap_component_copy"] = copy_number
            part["_bootstrap_row_order"] = np.arange(len(part))
            sampled_parts.append(part)
        sample = pd.concat(sampled_parts, ignore_index=True)

        m2_spearman = _correlation(sample[OUTCOME], sample[M2_PREDICTION], "spearman")
        m3_spearman = _correlation(sample[OUTCOME], sample[M3_PREDICTION], "spearman")
        m2_pearson = _correlation(sample[OUTCOME], sample[M2_PREDICTION], "pearson")
        m3_pearson = _correlation(sample[OUTCOME], sample[M3_PREDICTION], "pearson")
        add_sample("global_spearman_M2", m2_spearman)
        add_sample("global_spearman_M3", m3_spearman)
        add_sample("global_pearson_M2", m2_pearson)
        add_sample("global_pearson_M3", m3_pearson)
        add_sample(
            "paired_global_spearman_M3_minus_M2",
            None if m2_spearman is None or m3_spearman is None else m3_spearman - m2_spearman,
        )
        add_sample(
            "paired_global_pearson_M3_minus_M2",
            None if m2_pearson is None or m3_pearson is None else m3_pearson - m2_pearson,
        )

        within_differences = []
        within_m2 = []
        within_m3 = []
        for component_index in draw:
            row = grouped_within.loc[component_ids[int(component_index)]]
            if bool(row["eligible"]):
                within_m2.append(float(row["m2_spearman_rho"]))
                within_m3.append(float(row["m3_spearman_rho"]))
                within_differences.append(float(row["paired_difference_m3_minus_m2"]))
        add_sample("within_component_mean_spearman_M2", float(np.mean(within_m2)) if within_m2 else None)
        add_sample("within_component_mean_spearman_M3", float(np.mean(within_m3)) if within_m3 else None)
        add_sample(
            "paired_within_component_spearman_M3_minus_M2",
            float(np.mean(within_differences)) if within_differences else None,
        )

        for fraction in SELECTION_FRACTIONS:
            for ranking_method in ("pooled_raw_prediction", "within_component_percentile"):
                for model in MODEL_COLUMNS:
                    selected = select_top_candidates(sample, model, ranking_method, fraction)
                    key_prefix = f"selection_{int(fraction * 100)}_{ranking_method}_{model}"
                    add_sample(f"{key_prefix}_mean_experimental_ddG", float(selected[OUTCOME].mean()))
                    add_sample(f"{key_prefix}_non_destabilizing_fraction", float((selected[OUTCOME] <= 0).mean()))

    interval_keys = sorted(samples)
    intervals = {
        key: _percentile_interval(samples[key])
        for key in interval_keys
    }
    valid_replicates = {
        key: len(samples.get(key, []))
        for key in sorted(set(samples) | set(undefined))
    }
    return {
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": int(seed),
        "resampling_unit": "connected IF30 component; complete component retained per draw",
        "repeated_component_draws_preserved": True,
        "valid_replicates": valid_replicates,
        "undefined_replicates": {key: int(undefined.get(key, 0)) for key in sorted(undefined)},
        "intervals_95_percentile": intervals,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(file_descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(file_descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_json(path: Path, value: Any) -> None:
    _atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def run_module1(
    predictions_path: str | Path = DEFAULT_PREDICTIONS,
    component_metrics_path: str | Path = DEFAULT_COMPONENT_METRICS,
    input_manifest_path: str | Path = DEFAULT_INPUT_MANIFEST,
    output_dir: str | Path = DEFAULT_OUTPUT,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    expected_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run Module 1 and atomically publish a previously absent output directory."""
    output_dir = _absolute(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")

    predictions, component_metrics, input_hashes = load_and_validate_inputs(
        predictions_path,
        component_metrics_path,
        input_manifest_path,
        expected_hashes,
    )
    ranking_metrics = compute_ranking_metrics(predictions)
    within_table, within_summary = compute_within_component_correlations(predictions)
    enrichment_table, selected_table = compute_top_candidate_enrichment(predictions)
    bootstrap = compute_component_bootstrap_intervals(
        predictions,
        within_table,
        bootstrap_replicates,
        seed,
    )

    output_parent = output_dir.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=".module1_ranking_enrichment.", dir=output_parent))
    try:
        ranking_path = temporary_dir / "ranking_metrics.json"
        within_path = temporary_dir / "within_component_correlations.csv"
        enrichment_path = temporary_dir / "top_candidate_enrichment.csv"
        selected_path = temporary_dir / "selected_candidates.csv"
        bootstrap_path = temporary_dir / "component_bootstrap_intervals.json"
        manifest_path = temporary_dir / "module1_manifest.json"

        _write_json(ranking_path, ranking_metrics)
        _write_csv(within_path, within_table)
        _write_csv(enrichment_path, enrichment_table)
        _write_csv(selected_path, selected_table)
        _write_json(bootstrap_path, bootstrap)

        artifact_paths = {
            path.name: path
            for path in (ranking_path, within_path, enrichment_path, selected_path, bootstrap_path)
        }
        output_hashes = {
            name: sha256_file(path)
            for name, path in artifact_paths.items()
        }
        analysis_script = _absolute(__file__)
        manifest = {
            "protocol": "AmphiMize Grand Protocol v1",
            "module": "Module 1: Score-to-Experiment Ranking and Enrichment",
            "status": "COMPLETED",
            "input_paths": {
                "predictions": str(_absolute(predictions_path)),
                "component_metrics": str(_absolute(component_metrics_path)),
                "analysis_manifest": str(_absolute(input_manifest_path)),
            },
            "input_sha256": input_hashes,
            "analysis_script_path": str(analysis_script),
            "analysis_script_sha256": sha256_file(analysis_script),
            "record_count": int(len(predictions)),
            "component_count": int(predictions[COMPONENT].nunique()),
            "bootstrap_replicates": int(bootstrap_replicates),
            "bootstrap_seed": int(seed),
            "ranking_methodology": {
                "pooled_raw_prediction": "Ascending prediction; exact ties broken by raw_id.",
                "within_component_percentile": "Ascending percentile within IF30 component; global exact ties broken by raw_id.",
                "selection_sizes": {
                    "top_10_percent": _top_count(len(predictions), 0.10),
                    "top_20_percent": _top_count(len(predictions), 0.20),
                },
                "non_destabilizing_definition": "Experimental ddG <= 0 kcal/mol.",
                "bootstrap_unit": "Complete IF30 component, sampled with replacement; repeated draws retained as separate copies.",
            },
            "within_component_summary": within_summary,
            "output_sha256": output_hashes,
            "limitations": [
                "Global raw-score rankings are exploratory because LOCO predictions came from separately fitted models.",
                "Within-component Spearman and within-component-normalized selection are the more relevant cross-interface evidence.",
                "Correlation is descriptive and is not interpreted as causation.",
                "Non-destabilizing means ddG <= 0 and does not by itself establish stabilization.",
                "This analysis does not establish HERV-K Env peptide-binding accuracy, therapeutic efficacy, mutation generalization, or experimentally validated peptide discovery.",
                "module1_manifest.json is excluded from output_sha256 to avoid a self-referential hash.",
            ],
        }
        _write_json(manifest_path, manifest)

        if output_dir.exists():
            raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
        os.replace(temporary_dir, output_dir)
        return manifest
    except Exception:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AmphiMize Grand Protocol v1 Module 1")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--component-metrics", type=Path, default=DEFAULT_COMPONENT_METRICS)
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT_INPUT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    manifest = run_module1(
        args.predictions,
        args.component_metrics,
        args.input_manifest,
        args.output_dir,
        args.bootstrap_replicates,
        args.seed,
    )
    print(json.dumps({
        "status": manifest["status"],
        "output_dir": str(_absolute(args.output_dir)),
        "record_count": manifest["record_count"],
        "component_count": manifest["component_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
