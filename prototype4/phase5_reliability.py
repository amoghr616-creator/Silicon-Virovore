#!/usr/bin/env python3
"""Phase 5-C: auditable group-bootstrap members and nested estimated-error risk.

This module operates on the existing P4 SKEMPI SQLite registry schema and does
not modify P1-P4 source, the SQLite database, or candidate-generation fitness.
It reconstructs the broad 242-cycle feature matrix, generates member-level
bootstrap predictions, fits a training-only Ridge error estimator from inner
GroupKFold residuals, and evaluates selective retention against family-matched
random retention on untouched outer-LOFO predictions.

Important: member_seed identifies a bootstrap member's deterministic RNG seed;
these are resampled predictive models, not candidate-generation optimizer seeds.
The output is an estimated-error risk score, not a calibrated confidence interval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_DB = Path("prototype4/data/p4_closed_loop_registry.sqlite")
DEFAULT_OUT = Path("prototype4/results/phase5/reliability")
MODEL_VERSION = "P4_ModelA_Ridge_group_bootstrap_v1"
EXPECTED_CYCLES = 242
EXPECTED_FEATURES = 410
EXPECTED_GROUPS = 19


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def reconstruct_matrix(db_path: Path, out_dir: Path, overwrite: bool = False,
                        allow_count_mismatch: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite registry not found: {db_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = out_dir / "skempi_broad_242x410_frozen.csv"
    manifest_path = out_dir / "skempi_broad_242x410_manifest.json"
    db_hash = sha256_file(db_path)

    if matrix_path.exists() and manifest_path.exists() and not overwrite:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("source_database_sha256") != db_hash:
            raise RuntimeError(
                "Frozen matrix exists but source DB hash changed. Re-run with --overwrite "
                "only after reviewing the source change."
            )
        matrix = pd.read_csv(matrix_path)
        verify_matrix(matrix, allow_count_mismatch=allow_count_mismatch)
        return matrix, manifest
    if (matrix_path.exists() or manifest_path.exists()) and not overwrite:
        raise FileExistsError(
            f"Partial frozen artifact exists under {out_dir}; inspect it or use --overwrite."
        )

    con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"loco_predictions", "cycle_features"}.issubset(tables):
            raise RuntimeError(f"Unexpected database tables: {sorted(tables)}")
        pcols = {r[1] for r in con.execute("PRAGMA table_info(loco_predictions)")}
        fcols = {r[1] for r in con.execute("PRAGMA table_info(cycle_features)")}
        required_p = {"model_version", "cycle_uid", "heldout_group", "y_true", "outer_fold", "train_groups_sha256"}
        required_f = {"cycle_uid", "feature_name", "feature_value", "feature_json"}
        if not required_p.issubset(pcols) or not required_f.issubset(fcols):
            raise RuntimeError(
                "SQLite schema does not match audited source. "
                f"Missing prediction columns={sorted(required_p-pcols)}; "
                f"missing feature columns={sorted(required_f-fcols)}"
            )

        target_sql = """
        SELECT cycle_uid, heldout_group, y_true, outer_fold,
               train_groups_sha256, feature_set
        FROM loco_predictions
        WHERE model_version = ?
        ORDER BY cycle_uid
        """
        targets = pd.read_sql_query(target_sql, con, params=(MODEL_VERSION,))
        if targets.empty:
            raise RuntimeError(f"No rows for model_version={MODEL_VERSION!r}")
        if targets["cycle_uid"].duplicated().any():
            duplicates = targets.loc[targets.cycle_uid.duplicated(False), "cycle_uid"].tolist()[:10]
            raise RuntimeError(f"Expected one prediction row per cycle; duplicates: {duplicates}")

        feature_sql = """
        SELECT p.cycle_uid,
               f.feature_name,
               f.feature_value,
               CAST(json_extract(f.feature_json, '$.feature_index') AS INTEGER) AS feature_index
        FROM loco_predictions AS p
        INNER JOIN cycle_features AS f ON p.cycle_uid = f.cycle_uid
        WHERE p.model_version = ?
        ORDER BY p.cycle_uid, feature_index
        """
        long = pd.read_sql_query(feature_sql, con, params=(MODEL_VERSION,))
    finally:
        con.close()

    if long["feature_index"].isna().any():
        raise RuntimeError("Some feature_json entries lack feature_index.")
    long["feature_index"] = long["feature_index"].astype(int)
    if long.duplicated(["cycle_uid", "feature_index"]).any():
        raise RuntimeError("Duplicate (cycle_uid, feature_index) feature records detected.")
    if long.duplicated(["cycle_uid", "feature_name"]).any():
        raise RuntimeError("Duplicate (cycle_uid, feature_name) feature records detected.")

    expected_indices = set(range(EXPECTED_FEATURES))
    for uid, block in long.groupby("cycle_uid", sort=False):
        indices = set(block["feature_index"].tolist())
        if indices != expected_indices:
            raise RuntimeError(
                f"Cycle {uid} has {len(indices)} feature indices; expected exactly 0..{EXPECTED_FEATURES-1}."
            )
        if len(block) != EXPECTED_FEATURES:
            raise RuntimeError(f"Cycle {uid} has {len(block)} feature rows, expected {EXPECTED_FEATURES}.")

    pivot = long.pivot(index="cycle_uid", columns="feature_index", values="feature_value")
    pivot = pivot.reindex(columns=range(EXPECTED_FEATURES))
    pivot.columns = [f"feat_{i:03d}" for i in range(EXPECTED_FEATURES)]
    matrix = targets.merge(pivot.reset_index(), on="cycle_uid", how="inner", validate="one_to_one")
    matrix = matrix.sort_values("cycle_uid").reset_index(drop=True)
    verify_matrix(matrix, allow_count_mismatch=allow_count_mismatch)
    numeric = matrix[[f"feat_{i:03d}" for i in range(EXPECTED_FEATURES)] + ["y_true"]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise RuntimeError("Frozen matrix contains non-finite features or outcomes.")
    if matrix["heldout_group"].isna().any() or (matrix["heldout_group"].astype(str).str.len() == 0).any():
        raise RuntimeError("A cycle has a missing heldout_group.")

    tmp_csv = matrix_path.with_suffix(".csv.tmp")
    matrix.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, matrix_path)
    manifest = {
        "artifact": matrix_path.name,
        "source_database": str(db_path),
        "source_database_sha256": db_hash,
        "model_version_filter": MODEL_VERSION,
        "n_cycles": int(len(matrix)),
        "n_features": EXPECTED_FEATURES,
        "n_if30_groups": int(matrix.heldout_group.nunique()),
        "feature_index_range": [0, EXPECTED_FEATURES - 1],
        "feature_names_by_index": long.drop_duplicates("feature_index").sort_values("feature_index")["feature_name"].tolist(),
        "matrix_sha256": sha256_file(tmp_csv) if tmp_csv.exists() else None,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "interpretation": "Historical SKEMPI family-held-out generalization benchmark; not prospective biological validation.",
    }
    manifest["matrix_sha256"] = sha256_file(matrix_path)
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    print(f"[OK] Frozen matrix: {matrix_path} ({len(matrix)} x {EXPECTED_FEATURES})")
    print(f"[OK] Manifest: {manifest_path}")
    return matrix, manifest


def verify_matrix(matrix: pd.DataFrame, allow_count_mismatch: bool = False) -> None:
    feature_cols = [f"feat_{i:03d}" for i in range(EXPECTED_FEATURES)]
    required = {"cycle_uid", "heldout_group", "y_true", *feature_cols}
    missing = required - set(matrix.columns)
    if missing:
        raise RuntimeError(f"Frozen matrix is missing columns: {sorted(missing)[:20]}")
    if matrix["cycle_uid"].duplicated().any():
        raise RuntimeError("cycle_uid must be unique in frozen matrix.")
    if not allow_count_mismatch:
        counts = (len(matrix), matrix["heldout_group"].nunique())
        if counts != (EXPECTED_CYCLES, EXPECTED_GROUPS):
            raise RuntimeError(
                f"Expected {EXPECTED_CYCLES} cycles / {EXPECTED_GROUPS} IF30 groups; got {counts}. "
                "Use --allow-count-mismatch only after independently reviewing the data scope."
            )
    counts = matrix.groupby("cycle_uid").size()
    if not (counts == 1).all():
        raise RuntimeError("Each cycle_uid must map to exactly one matrix row.")


def _member_ensemble(X_train: np.ndarray, y_train: np.ndarray, groups_train: np.ndarray,
                     X_eval: np.ndarray, *, n_boot: int, seed: int, alpha: float,
                     dataset: str, stage: str, outer_fold: int,
                     eval_uids: list[str], eval_groups: list[str],
                     train_group_hash: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    unique_groups = np.asarray(sorted(np.unique(groups_train).astype(str)))
    if len(unique_groups) < 3:
        raise RuntimeError("At least three training groups are required for group-bootstrap ensemble.")
    groups_train = groups_train.astype(str)
    by_group = {g: np.flatnonzero(groups_train == g) for g in unique_groups}
    child_seqs = np.random.SeedSequence(int(seed)).spawn(int(n_boot))
    member_predictions = []
    member_records: list[dict[str, Any]] = []

    for member_id, child in enumerate(child_seqs):
        member_seed = int(child.generate_state(1, dtype=np.uint32)[0])
        rng = np.random.default_rng(member_seed)
        draw = rng.choice(unique_groups, size=len(unique_groups), replace=True).tolist()
        train_idx = np.concatenate([by_group[g] for g in draw])
        model = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
        model.fit(X_train[train_idx], y_train[train_idx])
        pred = np.asarray(model.predict(X_eval), dtype=float)
        member_predictions.append(pred)
        draw_json = json.dumps(draw, separators=(",", ":"))
        for j, value in enumerate(pred):
            member_records.append({
                "dataset": dataset,
                "partition_stage": stage,
                "outer_fold": int(outer_fold),
                "feature_uid": str(eval_uids[j]),
                "heldout_group": str(eval_groups[j]),
                "bootstrap_member_id": int(member_id),
                "member_seed": member_seed,
                "ensemble_call_seed": int(seed),
                "bootstrap_group_draws_json": draw_json,
                "training_groups_sha256": train_group_hash,
                "member_prediction": float(value),
            })

    pred_array = np.vstack(member_predictions)
    mean = pred_array.mean(axis=0)
    sd = pred_array.std(axis=0, ddof=1)

    scaler = StandardScaler().fit(X_train)
    z_train = scaler.transform(X_train)
    z_eval = scaler.transform(X_eval)
    distances = np.sqrt(((z_eval[:, None, :] - z_train[None, :, :]) ** 2).mean(axis=2)).min(axis=1)
    return mean, sd, distances, pd.DataFrame(member_records)


def _group_hash(groups: np.ndarray) -> str:
    return sha256_text("\n".join(sorted(set(map(str, groups)))))


def _risk_coverage(preds: pd.DataFrame, *, random_repetitions: int,
                   bootstrap_repetitions: int, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    groups = sorted(preds.heldout_group.astype(str).unique())
    errors = np.abs(preds.y_true.to_numpy(float) - preds.y_pred.to_numpy(float))
    risk = preds.estimated_abs_error.to_numpy(float)
    group_values = preds.heldout_group.astype(str).to_numpy()
    index_by_group = [np.flatnonzero(group_values == g) for g in groups]
    rows = []
    for coverage in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        quotas = [max(1, int(math.ceil(coverage * len(ix)))) for ix in index_by_group]
        selected_group_mae = []
        random_group_mae = np.empty((random_repetitions, len(groups)), dtype=float)
        retained = 0
        for gi, (ix, quota) in enumerate(zip(index_by_group, quotas)):
            order = np.argsort(risk[ix], kind="mergesort")
            chosen = ix[order[:quota]]
            selected_group_mae.append(float(errors[chosen].mean()))
            retained += quota
            for r in range(random_repetitions):
                random_chosen = rng.choice(ix, size=quota, replace=False)
                random_group_mae[r, gi] = float(errors[random_chosen].mean())
        sel = float(np.mean(selected_group_mae))
        rand_curve = random_group_mae.mean(axis=1)
        rand_mean = float(rand_curve.mean())
        delta = rand_mean - sel
        boots = np.empty(bootstrap_repetitions, dtype=float)
        for b in range(bootstrap_repetitions):
            drawn = rng.integers(0, len(groups), size=len(groups))
            rep_ids = rng.integers(0, random_repetitions, size=len(groups))
            boots[b] = np.mean([
                random_group_mae[rep_ids[k], drawn[k]] - selected_group_mae[drawn[k]]
                for k in range(len(drawn))
            ])
        p = (1 + int(np.count_nonzero(rand_curve <= sel))) / (random_repetitions + 1)
        rows.append({
            "target_coverage": coverage,
            "realized_coverage": retained / len(preds),
            "retained_n": retained,
            "n_independent_groups": len(groups),
            "selective_macro_group_mae": sel,
            "random_macro_group_mae_mean": rand_mean,
            "random_macro_group_mae_p025": float(np.quantile(rand_curve, 0.025)),
            "random_macro_group_mae_p975": float(np.quantile(rand_curve, 0.975)),
            "random_minus_selective_mae": delta,
            "delta_group_bootstrap_ci95_low": float(np.quantile(boots, 0.025)),
            "delta_group_bootstrap_ci95_high": float(np.quantile(boots, 0.975)),
            "randomization_p_one_sided": float(p),
        })
    table = pd.DataFrame(rows).sort_values("realized_coverage")
    aurc_sel = float(np.trapz(table.selective_macro_group_mae, table.realized_coverage))
    aurc_rand = float(np.trapz(table.random_macro_group_mae_mean, table.realized_coverage))
    return table, {
        "n_observations": int(len(preds)),
        "n_independent_groups": len(groups),
        "selective_aurc": aurc_sel,
        "random_matched_aurc": aurc_rand,
        "random_minus_selective_aurc": aurc_rand - aurc_sel,
        "interpretation": "Lower AURC is better. Random-control repetitions quantify the retention randomization distribution; group bootstrap quantifies uncertainty across observed groups.",
    }


def audit_only(args: argparse.Namespace) -> dict[str, Any]:
    """Reconstruct/freeze data and smoke-test one group-bootstrap call only."""
    matrix, manifest = reconstruct_matrix(
        args.db, args.out / "frozen_data", overwrite=args.overwrite,
        allow_count_mismatch=args.allow_count_mismatch,
    )
    feature_cols = [f"feat_{i:03d}" for i in range(EXPECTED_FEATURES)]
    X = matrix[feature_cols].to_numpy(float)
    y = matrix.y_true.to_numpy(float)
    groups = matrix.heldout_group.astype(str).to_numpy()
    unique = sorted(np.unique(groups))
    heldout = unique[0]
    test_idx = np.flatnonzero(groups == heldout)
    train_idx = np.flatnonzero(groups != heldout)
    member_mean, member_sd, distances, members = _member_ensemble(
        X[train_idx], y[train_idx], groups[train_idx], X[test_idx],
        n_boot=max(10, min(args.bootstrap_members, 10)),
        seed=args.seed + 17, alpha=args.ridge_alpha, dataset="SKEMPI",
        stage="audit_smoke_only", outer_fold=1,
        eval_uids=matrix.iloc[test_idx].cycle_uid.astype(str).tolist(),
        eval_groups=groups[test_idx].tolist(),
        train_group_hash=_group_hash(groups[train_idx]),
    )
    if members.empty or members.bootstrap_member_id.nunique() < 10:
        raise RuntimeError("Audit smoke test failed to emit 10 distinct bootstrap members.")
    result = {
        "status": "AUDIT_ONLY_PASS",
        "n_cycles": int(len(matrix)),
        "n_features": EXPECTED_FEATURES,
        "n_if30_groups": int(len(unique)),
        "smoke_test_heldout_group": heldout,
        "smoke_test_rows": int(len(test_idx)),
        "smoke_test_member_rows": int(len(members)),
        "smoke_test_unique_member_seeds": int(members.member_seed.nunique()),
        "source_database_sha256": manifest["source_database_sha256"],
        "frozen_matrix_sha256": manifest["matrix_sha256"],
        "scikit_learn": sklearn.__version__,
        "note": "No full cross-validation, calibration, or scientific risk-coverage result was run.",
    }
    print(json.dumps(result, indent=2))
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = args.out
    matrix, matrix_manifest = reconstruct_matrix(
        args.db, out_dir / "frozen_data", overwrite=args.overwrite,
        allow_count_mismatch=args.allow_count_mismatch,
    )
    feat_cols = [f"feat_{i:03d}" for i in range(EXPECTED_FEATURES)]
    X = matrix[feat_cols].to_numpy(float)
    y = matrix.y_true.to_numpy(float)
    groups = matrix.heldout_group.astype(str).to_numpy()
    uids = matrix.cycle_uid.astype(str).tolist()
    n_groups = len(np.unique(groups))
    if n_groups < 6:
        raise RuntimeError("Insufficient independent groups for nested inner-group calibration.")

    output_names = [
        "ensemble_member_predictions.csv",
        "p5c_outer_oof_predictions.csv",
        "p5c_error_risk_bins.csv",
        "p5c_risk_coverage.csv",
        "p5c_summary.json",
    ]
    existing = [str(out_dir / name) for name in output_names if (out_dir / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "P5-C output files already exist; use --overwrite only after preserving/reviewing them: "
            + ", ".join(existing)
        )

    n_boot = args.bootstrap_members
    outer = LeaveOneGroupOut()
    pred_rows: list[dict[str, Any]] = []
    member_frames: list[pd.DataFrame] = []
    for outer_fold, (otr, ote) in enumerate(outer.split(X, y, groups), start=1):
        g_train = groups[otr]
        g_test = groups[ote]
        heldout = sorted(set(g_test))
        if len(heldout) != 1:
            raise AssertionError("Outer LOGO fold must hold out exactly one IF30 group.")
        train_hash = _group_hash(g_train)

        n_inner = min(args.inner_splits, len(np.unique(g_train)))
        inner = GroupKFold(n_splits=n_inner)
        cal_u: list[tuple[float, float]] = []
        cal_e: list[float] = []
        for inner_fold, (itr_local, idev_local) in enumerate(
            inner.split(X[otr], y[otr], g_train), start=1
        ):
            itr = otr[itr_local]
            idev = otr[idev_local]
            inner_seed = args.seed + outer_fold * 100_003 + inner_fold * 1_009
            pred, sd, dist, members = _member_ensemble(
                X[itr], y[itr], groups[itr], X[idev], n_boot=n_boot,
                seed=inner_seed, alpha=args.ridge_alpha, dataset="SKEMPI",
                stage="inner_oof_calibration", outer_fold=outer_fold,
                eval_uids=[uids[i] for i in idev],
                eval_groups=[str(groups[i]) for i in idev],
                train_group_hash=_group_hash(groups[itr]),
            )
            member_frames.append(members)
            cal_u.extend(list(zip(sd.tolist(), dist.tolist())))
            cal_e.extend(np.abs(y[idev] - pred).tolist())

        cal_X = np.asarray(cal_u, dtype=float)
        cal_y = np.asarray(cal_e, dtype=float)
        if len(cal_y) < 20 or not np.isfinite(cal_X).all() or not np.isfinite(cal_y).all():
            raise RuntimeError(f"Outer fold {outer_fold}: insufficient or invalid inner OOF calibration records.")
        calibrator = make_pipeline(StandardScaler(), Ridge(alpha=args.calibration_alpha))
        calibrator.fit(cal_X, cal_y)

        outer_seed = args.seed + outer_fold * 1_000_003 + 99
        pred, sd, dist, members = _member_ensemble(
            X[otr], y[otr], groups[otr], X[ote], n_boot=n_boot,
            seed=outer_seed, alpha=args.ridge_alpha, dataset="SKEMPI",
            stage="outer_test", outer_fold=outer_fold,
            eval_uids=[uids[i] for i in ote],
            eval_groups=[str(groups[i]) for i in ote],
            train_group_hash=train_hash,
        )
        member_frames.append(members)
        estimated = np.maximum(0.0, calibrator.predict(np.column_stack([sd, dist])))
        for j, global_idx in enumerate(ote):
            pred_rows.append({
                "cycle_uid": uids[global_idx],
                "heldout_group": str(groups[global_idx]),
                "split_unit": "family",
                "outer_fold": outer_fold,
                "train_groups_sha256": train_hash,
                "y_true": float(y[global_idx]),
                "y_pred": float(pred[j]),
                "ensemble_sd": float(sd[j]),
                "nearest_standardized_distance": float(dist[j]),
                "estimated_abs_error": float(estimated[j]),
                "observed_abs_error": float(abs(y[global_idx] - pred[j])),
                "inner_oof_calibration_n": int(len(cal_y)),
                "calibration_model": "StandardScaler+Ridge",
                "calibration_alpha": float(args.calibration_alpha),
            })
        print(f"[OK] Outer fold {outer_fold}/{n_groups}: held out {heldout[0]}, test rows={len(ote)}")

    preds = pd.DataFrame(pred_rows).sort_values("cycle_uid").reset_index(drop=True)
    if preds.cycle_uid.duplicated().any() or set(preds.cycle_uid) != set(matrix.cycle_uid):
        raise RuntimeError("Outer OOF predictions must cover every cycle exactly once.")
    member_table = pd.concat(member_frames, ignore_index=True)
    member_table.to_csv(out_dir / "ensemble_member_predictions.csv", index=False)
    preds.to_csv(out_dir / "p5c_outer_oof_predictions.csv", index=False)

    abs_err = preds.observed_abs_error.to_numpy(float)
    est = preds.estimated_abs_error.to_numpy(float)
    rho = None
    pval = None
    if len(est) >= 3 and len(np.unique(est)) >= 2 and len(np.unique(abs_err)) >= 2:
        sr = spearmanr(est, abs_err)
        rho = float(sr.statistic) if math.isfinite(float(sr.statistic)) else None
        pval = float(sr.pvalue) if math.isfinite(float(sr.pvalue)) else None
    risk_rmse = float(np.sqrt(np.mean((est - abs_err) ** 2)))
    risk_mae = float(np.mean(np.abs(est - abs_err)))
    calibration_bins = preds.copy()
    calibration_bins["risk_bin"] = pd.qcut(
        calibration_bins.estimated_abs_error.rank(method="first"),
        q=min(5, max(1, len(calibration_bins) // 10)), labels=False, duplicates="drop"
    )
    calibration_table = (calibration_bins.groupby("risk_bin", dropna=False)
                         .agg(n=("cycle_uid", "size"),
                              mean_estimated_error=("estimated_abs_error", "mean"),
                              mean_observed_error=("observed_abs_error", "mean"))
                         .reset_index())
    calibration_table["estimated_minus_observed"] = (
        calibration_table.mean_estimated_error - calibration_table.mean_observed_error
    )
    calibration_table.to_csv(out_dir / "p5c_error_risk_bins.csv", index=False)

    risk_table, risk_summary = _risk_coverage(
        preds, random_repetitions=args.random_repetitions,
        bootstrap_repetitions=args.group_bootstrap_repetitions,
        seed=args.seed + 7_777_777,
    )
    risk_table.to_csv(out_dir / "p5c_risk_coverage.csv", index=False)
    summary = {
        "track": "SKEMPI broad family-held-out generalization reliability experiment",
        "n_cycles": int(len(preds)),
        "n_if30_groups": int(preds.heldout_group.nunique()),
        "n_bootstrap_members_per_ensemble_call": int(n_boot),
        "ensemble_member_rows": int(len(member_table)),
        "ridge_alpha": float(args.ridge_alpha),
        "error_calibration_alpha": float(args.calibration_alpha),
        "estimated_error_spearman_rho": rho,
        "estimated_error_spearman_p_value": pval,
        "estimated_error_rmse_kcal_mol": risk_rmse,
        "estimated_error_mae_kcal_mol": risk_mae,
        "risk_coverage": risk_summary,
        "source_matrix_manifest": matrix_manifest,
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "interpretation": "Exploratory estimated-error ranking on historical SKEMPI family-held-out predictions. This is not experimental HERV-K Env validation and not a calibrated confidence interval.",
    }
    (out_dir / "p5c_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== P5-C SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "source_matrix_manifest"}, indent=2))
    print(f"[OK] Member predictions: {out_dir / 'ensemble_member_predictions.csv'}")
    print(f"[OK] Outer OOF predictions: {out_dir / 'p5c_outer_oof_predictions.csv'}")
    print(f"[OK] Risk-coverage: {out_dir / 'p5c_risk_coverage.csv'}")
    print(f"[OK] Summary: {out_dir / 'p5c_summary.json'}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap-members", type=int, default=30)
    parser.add_argument("--inner-splits", type=int, default=5)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--calibration-alpha", type=float, default=1.0)
    parser.add_argument("--random-repetitions", type=int, default=1000)
    parser.add_argument("--group-bootstrap-repetitions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--audit-only", action="store_true", help="Freeze matrix and smoke-test member tracking; do not run full experiments.")
    parser.add_argument("--allow-count-mismatch", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_members < 10:
        parser.error("--bootstrap-members must be at least 10")
    if args.inner_splits < 3:
        parser.error("--inner-splits must be at least 3")
    if args.random_repetitions < 100:
        parser.error("--random-repetitions must be at least 100")
    if args.group_bootstrap_repetitions < 1000:
        parser.error("--group-bootstrap-repetitions must be at least 1000")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.audit_only:
        audit_only(args)
    else:
        run(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"PHASE5-C ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)

