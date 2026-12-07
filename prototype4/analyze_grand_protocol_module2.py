#!/usr/bin/env python3
"""Grand Protocol v1, Module 2: interface burial and OOV generalization."""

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
OUTCOME = "ddG_mutation_kcal_mol"
M2 = "M2_chemistry_prediction"
M3 = "M3_structure_prediction"
GROUP = "if30_group"
COMPONENT = "component_id"
RAW_ID = "raw_id"
BURIAL = "interface_burial_A2"
BURIAL_FRACTION = "interface_burial_fraction_of_max_asa"
STRUCTURE_GROUP = "heldout_group"

ROOT = Path(__file__).resolve().parent
P6_ROOT = ROOT / "results" / "phase6" / "p6_2_loco_sensitivity_v1"
STRUCTURE_PATH = ROOT / "results" / "phase6" / "structural_feature_v3_hardened_repro" / "p6_training_structural_features_v3.csv"
DEFAULT_OUTPUT = ROOT / "results" / "phase6" / "grand_protocol_v1" / "module2_interface_burial_oov"
DEFAULT_INPUTS = {
    "predictions": P6_ROOT / "loco_predictions.csv",
    "component_metrics": P6_ROOT / "loco_component_metrics.csv",
    "oov_diagnostics": P6_ROOT / "loco_oov_diagnostics.csv",
    "structural_features": STRUCTURE_PATH,
    "module1_metrics": ROOT / "results" / "phase6" / "grand_protocol_v1" / "module1_ranking_enrichment" / "ranking_metrics.json",
    "module1_bootstrap": ROOT / "results" / "phase6" / "grand_protocol_v1" / "module1_ranking_enrichment" / "component_bootstrap_intervals.json",
}
EXPECTED_HASHES = {
    "predictions": "0f1cd58f67a33ac446785fd5598c9964c29c570d1c83343106142e417ee59a90",
    "component_metrics": "5c7fedb9db6b90e710850c1783c94ae1ba7edbd7fea0c85c0f5ef682ec5cb366",
    "oov_diagnostics": "3233510d1bc2d8e6ed948dfe549213ab9fdfcec56a7f08d3a753fa11e1e51ac4",
    "structural_features": "e1113d9ba9eda42c0b7015923ff345a0d130bb3f53ca7b4bf7442206c34e0fef",
    "module1_metrics": "35a73be5bdc2a16de753b4e6303147f1af7f4aa0822c4ae05ffa9d600437f622",
    "module1_bootstrap": "d78bbdc7acdc4325491dbd6c28c934f68f1ad38c77af6efa8e12ad4373289247",
}

STRUCTURAL_NUMERIC = [
    BURIAL,
    BURIAL_FRACTION,
    "relative_sasa_isolated",
    "relative_sasa_complex",
    "min_partner_heavy_atom_distance_A",
    "heavy_atom_contact_pairs_4_5A",
    "polar_NO_atom_pairs_3_5A",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _abs(path: str | Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _hash_inputs(paths: dict[str, Path], expected: dict[str, str]) -> dict[str, str]:
    observed = {}
    for label, path in paths.items():
        if label not in expected:
            continue
        if not path.is_file():
            raise ValueError(f"INPUT_FILE_MISSING:{label}:{path}")
        digest = sha256_file(path)
        observed[label] = digest
        if digest != expected[label]:
            raise ValueError(f"INPUT_HASH_MISMATCH:{label}:expected={expected[label]}:observed={digest}")
    return observed


def _finite(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(float)).all():
            raise ValueError(f"NONFINITE_VALUES:{label}:{column}")
        frame[column] = values.astype(float)


def _corr(y: pd.Series, x: pd.Series, method: str) -> float | None:
    if len(y) < 2 or y.nunique() < 2 or x.nunique() < 2:
        return None
    value = spearmanr(y, x).statistic if method == "spearman" else pearsonr(y, x).statistic
    return float(value) if np.isfinite(value) else None


def load_module2_inputs(paths: dict[str, str | Path] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    configured = {key: _abs(value) for key, value in (paths or DEFAULT_INPUTS).items()}
    hashes = _hash_inputs(configured, EXPECTED_HASHES)
    for label in ("module1_metrics", "module1_bootstrap"):
        if not configured[label].is_file():
            raise ValueError(f"MODULE1_INPUT_MISSING:{label}:{configured[label]}")
        hashes[label] = sha256_file(configured[label])
        if hashes[label] != EXPECTED_HASHES[label]:
            raise ValueError(f"INPUT_HASH_MISMATCH:{label}:expected={EXPECTED_HASHES[label]}:observed={hashes[label]}")

    predictions = pd.read_csv(configured["predictions"], dtype={RAW_ID: str, COMPONENT: str, GROUP: str})
    structural = pd.read_csv(configured["structural_features"], dtype={RAW_ID: str, STRUCTURE_GROUP: str})
    oov = pd.read_csv(configured["oov_diagnostics"], dtype={COMPONENT: str, GROUP: str})
    pd.read_csv(configured["component_metrics"], dtype={COMPONENT: str, GROUP: str})
    json.loads(configured["module1_metrics"].read_text(encoding="utf-8"))
    json.loads(configured["module1_bootstrap"].read_text(encoding="utf-8"))

    required_prediction = {RAW_ID, COMPONENT, GROUP, OUTCOME, M2, M3, "substitution"}
    missing = sorted(required_prediction - set(predictions.columns))
    if missing:
        raise ValueError(f"MISSING_PREDICTION_COLUMNS:{missing}")
    required_structural = {RAW_ID, STRUCTURE_GROUP, "feature_status", *STRUCTURAL_NUMERIC}
    missing = sorted(required_structural - set(structural.columns))
    if missing:
        raise ValueError(f"MISSING_STRUCTURAL_COLUMNS:{missing}")
    required_oov = {COMPONENT, GROUP, "heldout_records", "OOV_substitution_categories", "OOV_category_names", "OOV_records"}
    missing = sorted(required_oov - set(oov.columns))
    if missing:
        raise ValueError(f"MISSING_OOV_COLUMNS:{missing}")

    if len(predictions) != EXPECTED_RECORDS or predictions[RAW_ID].duplicated().any():
        raise ValueError("PREDICTION_RECORD_INTEGRITY_FAILED")
    if predictions[GROUP].nunique() != EXPECTED_COMPONENTS:
        raise ValueError("PREDICTION_COMPONENT_COUNT_FAILED")
    if len(structural) != EXPECTED_RECORDS or structural[RAW_ID].duplicated().any():
        raise ValueError("STRUCTURAL_RECORD_INTEGRITY_FAILED")
    if not structural["feature_status"].eq("PASS").all():
        raise ValueError("NONPASS_STRUCTURAL_RECORD")
    if len(oov) != EXPECTED_COMPONENTS or oov[COMPONENT].duplicated().any() or oov[GROUP].duplicated().any():
        raise ValueError("OOV_COMPONENT_INTEGRITY_FAILED")

    for frame, columns, label in (
        (predictions, [OUTCOME, M2, M3], "predictions"),
        (structural, STRUCTURAL_NUMERIC, "structural_features"),
        (oov, ["heldout_records", "OOV_substitution_categories", "OOV_records"], "oov_diagnostics"),
    ):
        _finite(frame, columns, label)

    joined = predictions.merge(structural[[RAW_ID, STRUCTURE_GROUP]], on=RAW_ID, how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all() or not joined[GROUP].eq(joined[STRUCTURE_GROUP]).all():
        raise ValueError("STRUCTURE_GROUP_JOIN_MISMATCH")
    return predictions, structural, {**hashes, "oov_diagnostics": hashes["oov_diagnostics"]}


def _attach_structural_errors(predictions: pd.DataFrame, structural: pd.DataFrame) -> pd.DataFrame:
    merged = predictions.merge(structural, on=RAW_ID, how="inner", validate="one_to_one", suffixes=("", "_structure"))
    merged["M2_absolute_error"] = np.abs(merged[OUTCOME] - merged[M2])
    merged["M3_absolute_error"] = np.abs(merged[OUTCOME] - merged[M3])
    merged["paired_error_improvement_M2_minus_M3"] = merged["M2_absolute_error"] - merged["M3_absolute_error"]
    return merged


def reconstruct_oov_status(predictions: pd.DataFrame, diagnostics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for component_id, group in predictions.groupby(COMPONENT, sort=True):
        heldout_group = group[GROUP].iloc[0]
        training_categories = set(predictions.loc[~predictions[GROUP].eq(heldout_group), "substitution"])
        test_categories = set(group["substitution"])
        oov_categories = sorted(test_categories - training_categories)
        expected = diagnostics[diagnostics[COMPONENT].eq(component_id)]
        if len(expected) != 1:
            raise ValueError(f"OOV_DIAGNOSTIC_COMPONENT_MISSING:{component_id}")
        expected_row = expected.iloc[0]
        raw_names = expected_row["OOV_category_names"]
        expected_names = "" if pd.isna(raw_names) else str(raw_names)
        expected_names_set = set(filter(None, expected_names.split(";")))
        if expected_names_set != set(oov_categories):
            raise ValueError(f"OOV_CATEGORY_RECONSTRUCTION_MISMATCH:{component_id}")
        if len(group) != int(expected_row["heldout_records"]) or int(group["substitution"].isin(oov_categories).sum()) != int(expected_row["OOV_records"]):
            raise ValueError(f"OOV_RECORD_RECONSTRUCTION_MISMATCH:{component_id}")
        rows.extend({RAW_ID: raw_id, "oov_status": "OOV" if substitution in oov_categories else "SEEN"} for raw_id, substitution in zip(group[RAW_ID], group["substitution"]))
    result = pd.DataFrame(rows)
    if result[RAW_ID].duplicated().any() or len(result) != len(predictions):
        raise ValueError("OOV_STATUS_JOIN_FAILED")
    return result


def component_draws(component_ids: list[str], replicates: int, seed: int) -> np.ndarray:
    if replicates <= 0 or not component_ids:
        raise ValueError("INVALID_COMPONENT_BOOTSTRAP_CONFIGURATION")
    return np.random.default_rng(seed).integers(0, len(component_ids), size=(replicates, len(component_ids)))


def _bootstrap_frame(frame: pd.DataFrame, component_ids: list[str], draw: np.ndarray) -> pd.DataFrame:
    parts = []
    for copy_number, index in enumerate(draw):
        part = frame[frame[COMPONENT].eq(component_ids[int(index)])].copy()
        part["_bootstrap_component_copy"] = copy_number
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _ci(values: list[float]) -> list[float] | None:
    if not values:
        return None
    return [float(value) for value in np.quantile(values, [0.025, 0.975])]


def _stratum_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {"records": 0, "components": 0, "m2_mae": None, "m3_mae": None, "paired_improvement": None}
    return {
        "records": int(len(frame)),
        "components": int(frame[COMPONENT].nunique()),
        "m2_mae": float(frame["M2_absolute_error"].mean()),
        "m3_mae": float(frame["M3_absolute_error"].mean()),
        "paired_improvement": float(frame["paired_error_improvement_M2_minus_M3"].mean()),
    }


def _bootstrap_metrics(frame: pd.DataFrame, strata: dict[str, pd.Series], replicates: int, seed: int) -> dict[str, Any]:
    component_ids = sorted(frame[COMPONENT].unique())
    draws = component_draws(component_ids, replicates, seed)
    values = {key: {"m2": [], "m3": [], "improvement": []} for key in strata}
    relationship = {
        f"{variable}_{association}": []
        for variable in (BURIAL, BURIAL_FRACTION)
        for association in ("pearson", "spearman")
    }
    differences = {
        "core_minus_rim_improvement": [],
        "OOV_minus_SEEN_improvement": [],
    }
    undefined: dict[str, int] = {}

    def add(key: str, metric: str, value: float | None) -> None:
        if value is None or not np.isfinite(value):
            undefined[f"{key}:{metric}"] = undefined.get(f"{key}:{metric}", 0) + 1
        else:
            values[key][metric].append(float(value))

    for draw in draws:
        sample = _bootstrap_frame(frame, component_ids, draw)
        sample_improvement = sample["paired_error_improvement_M2_minus_M3"]
        for variable in (BURIAL, BURIAL_FRACTION):
            for association in ("pearson", "spearman"):
                relationship[f"{variable}_{association}"].append(
                    _corr(sample_improvement, sample[variable], association)
                )
        stratum_means = {}
        for key, mask in strata.items():
            sampled = sample[mask.reindex(sample.index, fill_value=False)] if len(mask) == len(frame) else sample
            if key != "all":
                source_mask = strata[key]
                sampled = sample.merge(frame.loc[source_mask, [RAW_ID]], on=RAW_ID, how="inner")
            add(key, "m2", float(sampled["M2_absolute_error"].mean()) if len(sampled) else None)
            add(key, "m3", float(sampled["M3_absolute_error"].mean()) if len(sampled) else None)
            improvement = float(sampled["paired_error_improvement_M2_minus_M3"].mean()) if len(sampled) else None
            add(key, "improvement", improvement)
            stratum_means[key] = improvement
        if stratum_means.get("core") is not None and stratum_means.get("rim") is not None:
            differences["core_minus_rim_improvement"].append(
                stratum_means["core"] - stratum_means["rim"]
            )
        if stratum_means.get("OOV") is not None and stratum_means.get("SEEN") is not None:
            differences["OOV_minus_SEEN_improvement"].append(
                stratum_means["OOV"] - stratum_means["SEEN"]
            )

    return {
        "replicates": int(replicates),
        "seed": int(seed),
        "resampling_unit": "complete IF30 component with repeated draws retained",
        "intervals": {
            "strata": {
                key: {metric: _ci(values[key][metric]) for metric in values[key]}
                for key in values
            },
            "burial_relationship": {
                key: _ci([v for v in vals if v is not None])
                for key, vals in relationship.items()
            },
            "stratum_differences": {
                key: _ci(values)
                for key, values in differences.items()
            },
        },
        "valid_replicates": {
            f"{key}:{metric}": len(values[key][metric])
            for key in values for metric in values[key]
        },
        "undefined_replicates": undefined,
        "difference_valid_replicates": {key: len(values) for key, values in differences.items()},
    }


def analyze_module2(predictions: pd.DataFrame, structural: pd.DataFrame, diagnostics: pd.DataFrame, replicates: int = BOOTSTRAP_REPLICATES, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    joined = _attach_structural_errors(predictions, structural)
    oov_status = reconstruct_oov_status(predictions, diagnostics)
    joined = joined.merge(oov_status, on=RAW_ID, how="left", validate="one_to_one")

    burial_relationship = []
    for variable in (BURIAL, BURIAL_FRACTION):
        burial_relationship.extend([
            {"variable": variable, "association": "pearson", "estimate": _corr(joined["paired_error_improvement_M2_minus_M3"], joined[variable], "pearson"), "records": len(joined), "components": joined[COMPONENT].nunique()},
            {"variable": variable, "association": "spearman", "estimate": _corr(joined["paired_error_improvement_M2_minus_M3"], joined[variable], "spearman"), "records": len(joined), "components": joined[COMPONENT].nunique()},
        ])

    quartile = joined.groupby(COMPONENT)[BURIAL_FRACTION].rank(method="average", pct=True)
    joined["burial_regime"] = np.select(
        [quartile <= 0.25, quartile >= 0.75],
        ["rim", "core"],
        default="middle",
    )
    regime_table = []
    for regime in ("core", "rim", "middle"):
        regime_table.append({"regime": regime, **_stratum_metrics(joined[joined["burial_regime"].eq(regime)])})

    oov_table = []
    for status in ("OOV", "SEEN"):
        oov_table.append({"status": status, **_stratum_metrics(joined[joined["oov_status"].eq(status)])})
    oov_metrics = pd.DataFrame(oov_table)
    if set(oov_metrics["status"]) == {"OOV", "SEEN"}:
        oov_row = oov_metrics.set_index("status")
        oov_difference = {
            "oov_minus_seen_m3_improvement": float(oov_row.loc["OOV", "paired_improvement"] - oov_row.loc["SEEN", "paired_improvement"]),
            "oov_minus_seen_m3_mae": float(oov_row.loc["OOV", "m3_mae"] - oov_row.loc["SEEN", "m3_mae"]),
        }
    else:
        oov_difference = {"oov_minus_seen_m3_improvement": None, "oov_minus_seen_m3_mae": None}

    strata = {
        "all": pd.Series(True, index=joined.index),
        "core": joined["burial_regime"].eq("core"),
        "rim": joined["burial_regime"].eq("rim"),
        "middle": joined["burial_regime"].eq("middle"),
        "OOV": joined["oov_status"].eq("OOV"),
        "SEEN": joined["oov_status"].eq("SEEN"),
    }
    bootstrap = _bootstrap_metrics(joined, strata, replicates, seed)
    for row in burial_relationship:
        row["bootstrap_ci95"] = bootstrap["intervals"]["burial_relationship"].get(f"{row['variable']}_{row['association']}")
    for row in regime_table:
        row["bootstrap_ci95"] = bootstrap["intervals"]["strata"].get(row["regime"], {}).get("improvement")
    for row in oov_table:
        row["bootstrap_ci95"] = bootstrap["intervals"]["strata"].get(row["status"], {}).get("improvement")

    return {
        "joined": joined,
        "burial_relationship": pd.DataFrame(burial_relationship),
        "regime_metrics": pd.DataFrame(regime_table),
        "oov_metrics": pd.DataFrame(oov_table),
        "summary": {
            "status": "COMPLETED",
            "records": int(len(joined)),
            "components": int(joined[COMPONENT].nunique()),
            "burial_regime_definition": "Within-component percentile <=25% rim, >=75% core; middle excluded from the secondary contrast.",
            "burial_relationship": burial_relationship,
            "regime_metrics": regime_table,
            "oov_metrics": oov_table,
            "oov_difference": {
                **oov_difference,
                "bootstrap_ci95": bootstrap["intervals"]["stratum_differences"]["OOV_minus_SEEN_improvement"],
            },
            "core_minus_rim_improvement_bootstrap_ci95": bootstrap["intervals"]["stratum_differences"]["core_minus_rim_improvement"],
            "bootstrap": {key: value for key, value in bootstrap.items() if key != "intervals"},
            "limitations": [
                "Burial associations are retrospective and do not establish causation.",
                "Core/rim is a prespecified within-component sensitivity contrast; middle observations are excluded only from that contrast.",
                "OOV means an unseen exact substitution category in the held-out component, not an unseen position or protein family.",
            ],
        },
        "bootstrap": bootstrap,
    }


def _write_json(path: Path, value: Any) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    temporary = Path(name)
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    temporary = Path(name)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_module2(output_dir: str | Path = DEFAULT_OUTPUT, replicates: int = BOOTSTRAP_REPLICATES, seed: int = BOOTSTRAP_SEED, paths: dict[str, str | Path] | None = None) -> dict[str, Any]:
    output_dir = _abs(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
    configured = {key: _abs(value) for key, value in (paths or DEFAULT_INPUTS).items()}
    predictions, structural, hashes = load_module2_inputs(configured)
    diagnostics = pd.read_csv(configured["oov_diagnostics"], dtype={COMPONENT: str, GROUP: str})
    analysis = analyze_module2(predictions, structural, diagnostics, replicates, seed)
    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=".module2.", dir=parent))
    try:
        paths_out = {
            "burial_error_relationship.csv": temporary_dir / "burial_error_relationship.csv",
            "burial_regime_metrics.csv": temporary_dir / "burial_regime_metrics.csv",
            "oov_metrics.csv": temporary_dir / "oov_metrics.csv",
            "module2_summary.json": temporary_dir / "module2_summary.json",
        }
        _write_csv(paths_out["burial_error_relationship.csv"], analysis["burial_relationship"])
        _write_csv(paths_out["burial_regime_metrics.csv"], analysis["regime_metrics"])
        _write_csv(paths_out["oov_metrics.csv"], analysis["oov_metrics"])
        _write_json(paths_out["module2_summary.json"], analysis["summary"])
        output_hashes = {name: sha256_file(path) for name, path in paths_out.items()}
        manifest = {
            "protocol": "AmphiMize Grand Protocol v1",
            "module": "Module 2: Interface Burial and OOV Generalization",
            "status": "COMPLETED",
            "input_paths": {key: str(value) for key, value in configured.items()},
            "input_sha256": hashes,
            "analysis_script_path": str(_abs(__file__)),
            "analysis_script_sha256": sha256_file(_abs(__file__)),
            "record_count": EXPECTED_RECORDS,
            "component_count": EXPECTED_COMPONENTS,
            "bootstrap_replicates": replicates,
            "bootstrap_seed": seed,
            "output_sha256": output_hashes,
            "limitations": analysis["summary"]["limitations"],
            "interpretation": "Retrospective structural associations and OOV error comparisons; no causal or biological efficacy claim.",
        }
        manifest_path = temporary_dir / "module2_manifest.json"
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
    parser = argparse.ArgumentParser(description="Run Grand Protocol v1 Module 2")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    manifest = run_module2(args.output_dir, args.bootstrap_replicates, args.seed)
    print(json.dumps({"status": manifest["status"], "output_dir": str(_abs(args.output_dir))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
