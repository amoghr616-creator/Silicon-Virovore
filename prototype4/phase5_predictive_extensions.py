#!/usr/bin/env python3
"""Phase 5 predictive extensions: PEPBI RIF-PV, SKEMPI family balance, and mutation-impact transfer.

All tracks are offline retrospective / family-held-out computational benchmarks.
No candidate-generation fitness function is modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, ElasticNet, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PEPBI = ROOT / "prototype4/data/pepbi_target_context_external_validation.csv"
DEFAULT_DB = ROOT / "prototype4/data/p4_closed_loop_registry.sqlite"
DEFAULT_OUT = ROOT / "prototype4/results/phase5/predictive_extensions"
MODEL_VERSION = "P4_ModelA_Ridge_group_bootstrap_v1"
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}
MUTATION_RE = re.compile(r"^([A-Z])([A-Za-z0-9])(-?\d+[A-Za-z]?)([A-Z])$")
R_KCAL = 0.00198720425864083

# Eight fixed properties already used in the P4 mutation descriptor design.
AA_PROP = {
    "A": (1.8, 88.6, 0, 0, 0, 0, 0, 0), "C": (2.5,108.5,0,0,1,1,0,0),
    "D": (-3.5,111.1,-1,0,1,0,0,0), "E": (-3.5,138.4,-1,0,1,0,0,0),
    "F": (2.8,189.9,0,1,0,0,0,0), "G": (-0.4,60.1,0,0,0,0,0,1),
    "H": (-3.2,153.2,0,1,1,0,0,0), "I": (4.5,166.7,0,0,0,0,0,0),
    "K": (-3.9,168.6,1,0,1,0,0,0), "L": (3.8,166.7,0,0,0,0,0,0),
    "M": (1.9,162.9,0,0,0,1,0,0), "N": (-3.5,114.1,0,0,1,0,0,0),
    "P": (-1.6,112.7,0,0,0,0,1,0), "Q": (-3.5,143.8,0,0,1,0,0,0),
    "R": (-4.5,173.4,1,0,1,0,0,0), "S": (-0.8,89.0,0,0,1,0,0,0),
    "T": (-0.7,116.1,0,0,1,0,0,0), "V": (4.2,140.0,0,0,0,0,0,0),
    "W": (-0.9,227.8,0,1,1,0,0,0), "Y": (-1.3,193.6,0,1,1,0,0,0),
}

# Frozen physicochemical scales for new peptide descriptors.
EISENBERG = {
    "A": .62, "R": -2.53, "N": -.78, "D": -.90, "C": .29,
    "Q": -.85, "E": -.74, "G": .48, "H": -.40, "I": 1.38,
    "L": 1.06, "K": -1.50, "M": .64, "F": 1.19, "P": .12,
    "S": -.18, "T": -.05, "W": .81, "Y": .26, "V": 1.08,
}
GRANTHAM_POLARITY = {
    "A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5,
    "Q": 10.5, "E": 12.3, "G": 9.0, "H": 10.4, "I": 5.2,
    "L": 4.9, "K": 11.3, "M": 5.7, "F": 5.2, "P": 8.0,
    "S": 9.2, "T": 8.6, "W": 5.4, "Y": 6.2, "V": 5.9,
}
PKA = {"NTERM": 9.69, "CTERM": 2.34, "C": 8.33, "D": 3.86,
       "E": 4.25, "H": 6.00, "K": 10.50, "R": 12.40, "Y": 10.07}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def net_charge_at_ph(seq: str, ph: float) -> float:
    q = 1.0 / (1.0 + 10.0 ** (ph - PKA["NTERM"]))
    q -= 1.0 / (1.0 + 10.0 ** (PKA["CTERM"] - ph))
    for aa, pka in PKA.items():
        if aa in {"NTERM", "CTERM"}:
            continue
        n = seq.count(aa)
        if aa in {"D", "E", "C", "Y"}:
            q -= n / (1.0 + 10.0 ** (pka - ph))
        else:
            q += n / (1.0 + 10.0 ** (ph - pka))
    return float(q)


def peptide_descriptors(seq: str) -> dict[str, float]:
    seq = "".join(str(seq).upper().split())
    if not seq or any(a not in AA_INDEX for a in seq):
        raise ValueError(f"Invalid peptide sequence: {seq!r}")
    # Bisection on pH 0..14 for the Henderson-Hasselbalch net-charge root.
    lo, hi = 0.0, 14.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if net_charge_at_ph(seq, mid) > 0:
            lo = mid
        else:
            hi = mid
    return {
        "p5_mean_eisenberg_hydrophobicity": float(np.mean([EISENBERG[a] for a in seq])),
        "p5_mean_grantham_polarity": float(np.mean([GRANTHAM_POLARITY[a] for a in seq])),
        "p5_net_charge_pH7_4": net_charge_at_ph(seq, 7.4),
        "p5_isoelectric_point": (lo + hi) / 2.0,
    }


def ridge_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, alpha: float) -> np.ndarray:
    """Median-impute and standardize from training data only, then Ridge."""
    Xtr = np.asarray(Xtr, float); Xte = np.asarray(Xte, float)
    med = np.nanmedian(Xtr, axis=0)
    med[~np.isfinite(med)] = 0.0
    A = np.where(np.isfinite(Xtr), Xtr, med)
    B = np.where(np.isfinite(Xte), Xte, med)
    mu = A.mean(axis=0)
    sd = A.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Ztr = (A - mu) / sd
    Zte = (B - mu) / sd
    ymu = float(np.mean(ytr))
    model = Ridge(alpha=float(alpha), fit_intercept=True)
    model.fit(Ztr, ytr - ymu)
    return ymu + model.predict(Zte)


def group_macro_mae(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> float:
    vals = []
    for g in sorted(set(groups.tolist())):
        idx = groups == g
        vals.append(float(np.mean(np.abs(y[idx] - p[idx]))))
    return float(np.mean(vals))


def exact_signflip_two_sided(values: np.ndarray) -> float:
    values = np.asarray(values, float)
    n = len(values)
    if n > 20:
        return float("nan")
    obs = abs(float(values.mean()))
    count = 0
    total = 2 ** n
    for bits in itertools.product((-1.0, 1.0), repeat=n):
        stat = abs(float(np.mean(values * np.asarray(bits))))
        if stat >= obs - 1e-15:
            count += 1
    return count / total


def group_boot_ci(values: np.ndarray, seed: int = 20261108, reps: int = 10000) -> list[float]:
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    sims = rng.choice(values, size=(reps, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(sims, .025)), float(np.quantile(sims, .975))]


def _nested_alpha(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                  alpha_grid=(1.0, 10.0, 100.0)) -> float:
    unique = sorted(set(groups.tolist()))
    if len(unique) < 3:
        return 1.0
    # Five-fold grouped inner CV reduces computation while keeping every group
    # wholly inside either the inner-training or inner-development partition.
    splitter = GroupKFold(n_splits=min(3, len(unique)))
    scores = {}
    for alpha in alpha_grid:
        fold_scores = []
        for tr, te in splitter.split(X, y, groups):
            pred = ridge_fit_predict(X[tr], y[tr], X[te], alpha)
            fold_scores.append(group_macro_mae(y[te], pred, groups[te]))
        scores[float(alpha)] = float(np.mean(fold_scores))
    return min(scores, key=lambda a: (scores[a], a))


def run_rif_pv(input_path: Path, out_dir: Path, seed: int = 20261108) -> dict[str, Any]:
    """Nested LOGO RIF-PV: historical P3/P4 plus new sequence/interface models."""
    from prototype4.target_context_external_validation import _read_rows, _native_scores, _ridge_fit_predict as historic_fit
    rows = _read_rows(input_path)
    seqs = sorted({r["peptide_sequence"] for r in rows})
    native = _native_scores(seqs)
    for r in rows:
        r["native_sequence_score"] = native[r["peptide_sequence"]]
        r.update(peptide_descriptors(r["peptide_sequence"]))

    y = np.asarray([r["experimental_dg_kcal_mol"] for r in rows], float)
    groups = np.asarray([r["binding_group"] for r in rows], object)
    seq_cols = ["native_sequence_score", "p5_mean_eisenberg_hydrophobicity",
                "p5_mean_grantham_polarity", "p5_net_charge_pH7_4", "p5_isoelectric_point"]
    struct_cols = ["ria_dg_separated", "ria_dSASA_int", "ria_nres_int", "ria_hbonds_int", "ria_packstat"]
    X = {
        "P3_historical_sequence_score": np.asarray([[r["native_sequence_score"]] for r in rows], float),
        "P4_historical_sequence_plus_dG_separated": np.asarray([[r["native_sequence_score"], r["ria_dg_separated"]] for r in rows], float),
        "P4_historical_geometry_sensitivity": np.asarray([[r["native_sequence_score"], r["ria_dg_separated"],
            (r["ria_dSASA_int"] if r["ria_dSASA_int"] is not None else 0.0),
            (r["ria_nres_int"] if r["ria_nres_int"] is not None else 0.0)] for r in rows], float),
        "P5_sequence_properties": np.asarray([[r[c] for c in seq_cols] for r in rows], float),
        "P5_interface_only_retrospective": np.asarray([[r[c] if r[c] is not None else np.nan for c in struct_cols] for r in rows], float),
        "P5_combined_retrospective": np.asarray([[r[c] if r[c] is not None else np.nan for c in (seq_cols + struct_cols)] for r in rows], float),
    }
    model_names = ["training_group_mean", *X.keys()]
    pred = {name: np.full(len(y), np.nan) for name in model_names}
    chosen_alpha: dict[str, list[float]] = {name: [] for name in X if name.startswith("P5_")}
    unique_groups = sorted(set(groups.tolist()))

    # Outer leave-one-binding-group-out evaluation.
    for fold, heldout in enumerate(unique_groups, 1):
        te = np.flatnonzero(groups == heldout)
        tr = np.flatnonzero(groups != heldout)
        pred["training_group_mean"][te] = float(y[tr].mean())
        # Reproduce historical P3/P4 fixed-alpha=1 results using the same helper.
        pred["P3_historical_sequence_score"][te] = historic_fit(X["P3_historical_sequence_score"][tr], y[tr], X["P3_historical_sequence_score"][te], 1.0)
        pred["P4_historical_sequence_plus_dG_separated"][te] = historic_fit(X["P4_historical_sequence_plus_dG_separated"][tr], y[tr], X["P4_historical_sequence_plus_dG_separated"][te], 1.0)
        pred["P4_historical_geometry_sensitivity"][te] = historic_fit(X["P4_historical_geometry_sensitivity"][tr], y[tr], X["P4_historical_geometry_sensitivity"][te], 1.0)
        gtr = groups[tr]
        for name in ["P5_sequence_properties", "P5_interface_only_retrospective", "P5_combined_retrospective"]:
            alpha = _nested_alpha(X[name][tr], y[tr], gtr)
            chosen_alpha[name].append(alpha)
            pred[name][te] = ridge_fit_predict(X[name][tr], y[tr], X[name][te], alpha)
        print(f"[P5-A] Outer group {fold}/{len(unique_groups)}: {heldout}, n={len(te)}")

    if any(not np.isfinite(v).all() for v in pred.values()):
        raise RuntimeError("RIF-PV did not generate complete outer OOF predictions.")

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame({"source_row": [r["source_row"] for r in rows],
                            "peptide_sequence": [r["peptide_sequence"] for r in rows],
                            "binding_group": groups, "experimental_dg": y})
    for name, values in pred.items():
        pred_df[name] = values
    pred_df.to_csv(out_dir / "p5a_rifpv_outer_oof_predictions.csv", index=False)

    group_records = []
    for g in unique_groups:
        idx = groups == g
        rec: dict[str, Any] = {"binding_group": g, "n_rows": int(idx.sum())}
        for name, values in pred.items():
            rec[name + "_mae"] = float(np.mean(np.abs(y[idx] - values[idx])))
        rec["combined_minus_sequence_mae"] = rec["P5_combined_retrospective_mae"] - rec["P5_sequence_properties_mae"]
        group_records.append(rec)
    group_df = pd.DataFrame(group_records)
    group_df.to_csv(out_dir / "p5a_rifpv_group_metrics.csv", index=False)

    summary_rows = []
    for name, values in pred.items():
        group_maes = [r[name + "_mae"] for r in group_records]
        summary_rows.append({"model": name, "n_rows": len(y), "n_binding_groups": len(unique_groups),
                             "pooled_mae": float(np.mean(np.abs(y-values))),
                             "macro_binding_group_mae": float(np.mean(group_maes))})
    pd.DataFrame(summary_rows).to_csv(out_dir / "p5a_rifpv_model_summary.csv", index=False)

    # Primary incremental structure comparison: combined vs sequence-property model.
    delta = np.asarray([r["P5_sequence_properties_mae"] - r["P5_combined_retrospective_mae"] for r in group_records])
    summary = {
        "experiment": "P5-A Retrospective Interface-Feature Predictive Value",
        "n_rows": len(y), "n_unique_peptides": len(seqs), "n_binding_groups": len(unique_groups),
        "primary_comparison": "P5_combined_retrospective versus P5_sequence_properties",
        "primary_effect_definition": "sequence-only group MAE minus combined group MAE; positive favors interface features",
        "primary_macro_group_mae_benefit": float(delta.mean()),
        "primary_group_bootstrap_ci95": group_boot_ci(delta, seed),
        "primary_exact_two_sided_signflip_p": exact_signflip_two_sided(delta),
        "groups_improved": int((delta > 0).sum()), "groups_worsened": int((delta < 0).sum()),
        "nested_alpha_by_outer_fold": chosen_alpha,
        "models": summary_rows,
        "feature_provenance_warning": "Interface descriptors are derived from known bound complexes; this experiment is retrospective and cannot establish prospective screening accuracy.",
        "interpretation": "A predictive advantage is supported only if combined features improve untouched binding-group predictions with uncertainty supporting a positive paired group effect. No outcome establishes HERV-K Env binding or candidate activity.",
    }
    (out_dir / "p5a_rifpv_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n[P5-A RESULTS]")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("Primary combined-vs-sequence macro MAE benefit:", summary["primary_macro_group_mae_benefit"])
    print("Group bootstrap 95% CI:", summary["primary_group_bootstrap_ci95"])
    return summary


def reconstruct_skempi(db_path: Path, out_dir: Path) -> pd.DataFrame:
    """Reconstruct 242x410 matrix from the actual current registry schema."""
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    con = sqlite3.connect(db_path)
    try:
        targets = pd.read_sql_query(
            """SELECT cycle_uid, heldout_group AS family_group_id, y_true AS target_outcome
               FROM loco_predictions WHERE model_version=? ORDER BY cycle_uid""",
            con, params=(MODEL_VERSION,))
        if targets.cycle_uid.duplicated().any():
            raise ValueError("Selected model version has duplicate cycle_uid predictions.")
        features = pd.read_sql_query(
            """SELECT p.cycle_uid, f.feature_name, f.feature_value,
                      CAST(json_extract(f.feature_json,'$.feature_index') AS INTEGER) AS feature_index
               FROM loco_predictions p JOIN cycle_features f ON p.cycle_uid=f.cycle_uid
               WHERE p.model_version=? ORDER BY p.cycle_uid, feature_index""",
            con, params=(MODEL_VERSION,))
    finally:
        con.close()
    if len(targets) != 242:
        raise ValueError(f"Expected 242 cycles; found {len(targets)}")
    if targets.family_group_id.nunique() != 19:
        raise ValueError(f"Expected 19 IF30 groups; found {targets.family_group_id.nunique()}")
    if features.duplicated(["cycle_uid", "feature_index"]).any():
        raise ValueError("Duplicate (cycle_uid, feature_index) feature records.")
    piv = features.pivot(index="cycle_uid", columns="feature_index", values="feature_value")
    if list(piv.columns) != list(range(410)):
        raise ValueError("Feature index set is not exactly 0..409")
    if piv.isna().any().any():
        raise ValueError("Missing feature values in reconstructed matrix")
    piv.columns = [f"feat_{i}" for i in range(410)]
    matrix = targets.merge(piv.reset_index(), on="cycle_uid", how="inner", validate="one_to_one")
    if matrix.shape != (242, 413) or not np.isfinite(matrix[[f"feat_{i}" for i in range(410)]].to_numpy(float)).all():
        raise ValueError(f"Unexpected reconstructed matrix shape/data: {matrix.shape}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "skempi_broad_242x410_frozen.csv"
    matrix.to_csv(out_path, index=False)
    manifest = {"artifact": out_path.name, "source_database": str(db_path),
                "source_database_sha256": sha256(db_path), "model_version_filter": MODEL_VERSION,
                "n_cycles": 242, "n_features": 410, "n_if30_groups": 19,
                "matrix_sha256": sha256(out_path), "split_unit": "heldout IF30 group",
                "interpretation": "Historical SKEMPI family-held-out generalization benchmark; not prospective biological validation."}
    (out_dir / "skempi_matrix_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"[P5-B] Reconstructed matrix: {out_path} {matrix.shape}")
    return matrix


def normalized_family_weights(groups: np.ndarray) -> np.ndarray:
    unique, counts = np.unique(groups, return_counts=True)
    count_map = dict(zip(unique, counts))
    raw = np.asarray([1.0 / count_map[g] for g in groups], float)
    weights = raw * (len(groups) / raw.sum())
    if not np.isclose(weights.sum(), len(groups), rtol=0, atol=1e-8):
        raise AssertionError("Family sample weights do not sum to N_train")
    return weights


def _fit_model_predict(Xtr, ytr, Xte, alpha, kind="ridge", sample_weight=None, l1_ratio=.5):
    Xtr = np.asarray(Xtr, float); Xte = np.asarray(Xte, float)
    med = np.nanmedian(Xtr, axis=0); med[~np.isfinite(med)] = 0.0
    A = np.where(np.isfinite(Xtr), Xtr, med); B = np.where(np.isfinite(Xte), Xte, med)
    scaler = StandardScaler()
    scaler.fit(A, sample_weight=sample_weight)
    Ztr, Zte = scaler.transform(A), scaler.transform(B)
    if kind == "ridge":
        model = Ridge(alpha=float(alpha))
    elif kind == "elasticnet":
        model = ElasticNet(alpha=float(alpha), l1_ratio=float(l1_ratio), max_iter=30000, tol=1e-4, random_state=20261108)
    else:
        raise ValueError(kind)
    model.fit(Ztr, ytr, sample_weight=sample_weight)
    return model.predict(Zte)


def _tune_family_model(X, y, groups, kind, weighted, alpha_grid, l1_grid=(.25,.75)):
    unique = sorted(set(groups.tolist()))
    best = None
    params = [(a, l) for a in alpha_grid for l in (l1_grid if kind == "elasticnet" else [.5])]
    splitter = GroupKFold(n_splits=min(3, len(unique)))
    for alpha, l1 in params:
        fold_scores = []
        for tr, te in splitter.split(X, y, groups):
            w = normalized_family_weights(groups[tr]) if weighted else None
            p = _fit_model_predict(X[tr], y[tr], X[te], alpha, kind, w, l1)
            fold_scores.append(group_macro_mae(y[te], p, groups[te]))
        score = float(np.mean(fold_scores))
        key = (score, alpha, l1)
        if best is None or key < best[0]:
            best = (key, alpha, l1)
    return best[1], best[2]


def run_family_balance(matrix: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    feat_cols = [f"feat_{i}" for i in range(410)]
    X = matrix[feat_cols].to_numpy(float)
    y = matrix.target_outcome.to_numpy(float)
    groups = matrix.family_group_id.astype(str).to_numpy()
    unique = sorted(set(groups.tolist()))
    specs = {
        "Ridge_unweighted": ("ridge", False, [1, 10, 100]),
        "Ridge_family_weighted": ("ridge", True, [1, 10, 100]),
        "ElasticNet_unweighted": ("elasticnet", False, [.01, .1]),
        "ElasticNet_family_weighted": ("elasticnet", True, [.01, .1]),
    }
    oof = {name: np.full(len(y), np.nan) for name in specs}
    oof["Ridge_historical_fixed_alpha_10"] = np.full(len(y), np.nan)
    alphas = {name: [] for name in specs}
    l1s = {name: [] for name in specs}
    mean_pred = np.full(len(y), np.nan)
    group_metrics = []
    for fold, held in enumerate(unique, 1):
        te = np.flatnonzero(groups == held); tr = np.flatnonzero(groups != held)
        mean_pred[te] = y[tr].mean()
        oof["Ridge_historical_fixed_alpha_10"][te] = _fit_model_predict(
            X[tr], y[tr], X[te], 10.0, "ridge", None
        )
        for name, (kind, weighted, grid) in specs.items():
            alpha, l1 = _tune_family_model(X[tr], y[tr], groups[tr], kind, weighted, grid)
            w = normalized_family_weights(groups[tr]) if weighted else None
            oof[name][te] = _fit_model_predict(X[tr], y[tr], X[te], alpha, kind, w, l1)
            alphas[name].append(alpha); l1s[name].append(l1)
        print(f"[P5-B] Outer IF30 group {fold}/{len(unique)}: {held}, n={len(te)}")
    if any(not np.isfinite(p).all() for p in oof.values()) or not np.isfinite(mean_pred).all():
        raise RuntimeError("Incomplete family-held-out predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = matrix[["cycle_uid","family_group_id","target_outcome"]].copy()
    out["training_fold_mean"] = mean_pred
    for k,v in oof.items(): out[k] = v
    out.to_csv(out_dir / "p5b_family_balance_outer_oof.csv", index=False)
    for g in unique:
        idx=groups==g
        rec={"if30_group":g,"n_cycles":int(idx.sum()),"training_mean_mae":float(np.mean(np.abs(y[idx]-mean_pred[idx])))}
        for name,p in oof.items(): rec[name+"_mae"] = float(np.mean(np.abs(y[idx]-p[idx])))
        group_metrics.append(rec)
    gm=pd.DataFrame(group_metrics); gm.to_csv(out_dir / "p5b_family_balance_group_metrics.csv",index=False)
    summaries=[]
    for name,p in {"Training_fold_mean":mean_pred,**oof}.items():
        per_group=[r[name+"_mae"] for r in group_metrics] if name!="Training_fold_mean" else [r["training_mean_mae"] for r in group_metrics]
        summaries.append({"model":name,"pooled_mae":float(np.mean(np.abs(y-p))),"macro_family_mae":float(np.mean(per_group)),"worst_family_mae":float(np.max(per_group))})
    # Location block ablation: indices 404..409 = four location counts, unknown count, same-chain flag.
    loc_idx=list(range(404,410)); X_no_loc=np.delete(X,loc_idx,axis=1)
    # Nested family-held-out, unweighted Ridge to estimate contribution of the annotation block.
    loc_oof=np.full(len(y),np.nan); base_oof=np.full(len(y),np.nan)
    for held in unique:
        te=np.flatnonzero(groups==held); tr=np.flatnonzero(groups!=held)
        a0,_=_tune_family_model(X_no_loc[tr],y[tr],groups[tr],"ridge",False,[1,10,100])
        a1,_=_tune_family_model(X[tr],y[tr],groups[tr],"ridge",False,[1,10,100])
        base_oof[te]=_fit_model_predict(X_no_loc[tr],y[tr],X_no_loc[te],a0,"ridge")
        loc_oof[te]=_fit_model_predict(X[tr],y[tr],X[te],a1,"ridge")
    loc_rows=[]
    for g in unique:
        idx=groups==g
        loc_rows.append({"if30_group":g,"n_cycles":int(idx.sum()),"without_location_mae":float(np.mean(np.abs(y[idx]-base_oof[idx]))),"with_location_mae":float(np.mean(np.abs(y[idx]-loc_oof[idx]))),"location_block_benefit":float(np.mean(np.abs(y[idx]-base_oof[idx]))-np.mean(np.abs(y[idx]-loc_oof[idx])))})
    pd.DataFrame(loc_rows).to_csv(out_dir/"p5b_location_feature_ablation.csv",index=False)
    summary={"experiment":"P5-B family-balanced learning on broad SKEMPI matrix","n_cycles":len(y),"n_if30_groups":len(unique),"models":summaries,"selected_alpha_by_outer_fold":alphas,"selected_l1_ratio_by_outer_fold":l1s,"location_feature_ablation":{"features_removed_indices":loc_idx,"macro_mae_without_location":float(np.mean([r['without_location_mae'] for r in loc_rows])),"macro_mae_with_location":float(np.mean([r['with_location_mae'] for r in loc_rows])),"interpretation":"Location features are a coarse mutation-location annotation proxy; this does not establish residue-level HERV-K hotspot transfer."},"interpretation":"Family-held-out generalization benchmark on historical SKEMPI epistasis cycles. Not prospective biological validation."}
    (out_dir/"p5b_family_balance_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("\n[P5-B RESULTS]")
    print(pd.DataFrame(summaries).to_string(index=False))
    print("Location block MAE without/with:",summary['location_feature_ablation']['macro_mae_without_location'],summary['location_feature_ablation']['macro_mae_with_location'])
    return summary


def extract_single_mutation_effects(db_path: Path) -> pd.DataFrame:
    """Extract one observation per unique SKEMPI single-mutant raw record.

    Target is ddG = RT ln(Kd_mut/Kd_wt), positive when mutation weakens affinity.
    This is a hotspot-associated mutational-impact proxy, not direct structural hotspot proof.
    """
    con=sqlite3.connect(db_path)
    try:
        q="""SELECT n.raw_id, p.heldout_group, r.original_line
             FROM cycle_nodes n
             JOIN loco_predictions p ON n.cycle_uid=p.cycle_uid AND p.model_version=?
             JOIN skempi_raw r ON n.raw_id=r.raw_id
             WHERE n.state IN ('M1','M2') AND n.raw_id IS NOT NULL"""
        raw=con.execute(q,(MODEL_VERSION,)).fetchall()
    finally:
        con.close()
    per_raw={}
    for raw_id,group,line in raw:
        rec=json.loads(line)
        mut_text=(rec.get("Mutation(s)_cleaned") or rec.get("Mutation(s)_PDB") or "").replace(" ","")
        m=MUTATION_RE.fullmatch(mut_text)
        if not m:
            continue
        wt,chain,pos,mut=m.groups()
        if wt not in AA_INDEX or mut not in AA_INDEX or wt==mut:
            continue
        try:
            kd_mut=float(rec.get("Affinity_mut_parsed") or rec.get("Affinity_mut (M)"))
            kd_wt=float(rec.get("Affinity_wt_parsed") or rec.get("Affinity_wt (M)"))
            temp=float(rec.get("Temperature"))
        except (TypeError,ValueError):
            continue
        if min(kd_mut,kd_wt,temp)<=0 or not np.isfinite([kd_mut,kd_wt,temp]).all():
            continue
        ddg=R_KCAL*temp*math.log(kd_mut/kd_wt)
        loc=(rec.get("iMutation_Location(s)") or "UNKNOWN").strip().upper()
        if loc not in {"COR","RIM","SUP","SUR","INT"}:
            loc="UNKNOWN"
        entry={"raw_id":int(raw_id),"if30_group":str(group),"complex_id":str(rec.get("#Pdb","")),
               "protein1":str(rec.get("Protein 1","")),"protein2":str(rec.get("Protein 2","")),
               "mutation":mut_text,"wt_aa":wt,"mut_aa":mut,"chain":chain,"position":pos,
               "location":loc,"temperature_K":temp,"ddG_mutation_kcal_mol":ddg}
        if raw_id in per_raw:
            old=per_raw[raw_id]
            if old["if30_group"]!=entry["if30_group"] or old["mutation"]!=entry["mutation"]:
                raise ValueError(f"Raw SKEMPI mutation {raw_id} maps to conflicting groups/mutations")
        else: per_raw[raw_id]=entry
    df=pd.DataFrame(per_raw.values()).sort_values(["if30_group","raw_id"]).reset_index(drop=True)
    if len(df)<100 or df.if30_group.nunique()<10:
        raise RuntimeError(f"Insufficient single-mutation observations/groups: {len(df)}, {df.if30_group.nunique()}")
    # Each raw single-mutant record must map to exactly one independent IF30 group.
    if df.raw_id.duplicated().any():
        raise AssertionError("Single-mutant raw records were not uniquely deduplicated")
    return df


def hotspot_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    locs=["COR","RIM","SUP","SUR","INT","UNKNOWN"]
    base_rows=[]; loc_rows=[]; interaction_rows=[]
    for r in df.itertuples():
        base=np.zeros(388,float)
        i=AA_INDEX[r.wt_aa]; j=AA_INDEX[r.mut_aa]
        j2=j if j<i else j-1
        base[i*19+j2]=1.0
        delta=np.asarray(AA_PROP[r.mut_aa],float)-np.asarray(AA_PROP[r.wt_aa],float)
        base[380:388]=delta
        loc=np.zeros(len(locs),float); loc[locs.index(r.location)]=1.0
        inter=np.concatenate([np.outer(delta,loc).ravel()])
        base_rows.append(base); loc_rows.append(loc); interaction_rows.append(inter)
    return (np.vstack(base_rows), np.vstack(loc_rows), np.vstack(interaction_rows),
            df.ddG_mutation_kcal_mol.to_numpy(float), df.if30_group.to_numpy(str))


def run_hotspot_transfer(db_path: Path,out_dir:Path,seed:int=20261108)->dict[str,Any]:
    """Family-held-out test of mutation-impact prediction and location-feature transfer."""
    df=extract_single_mutation_effects(db_path)
    X_sub,X_loc,X_interactions,y,groups=hotspot_feature_matrix(df)
    X_all=np.column_stack([X_sub,X_loc])
    X_context=np.column_stack([X_sub,X_loc,X_interactions])
    variants={"substitution_property_only":X_sub,
              "substitution_property_plus_location":X_all,
              "substitution_property_location_interactions":X_context}
    pred={k:np.full(len(y),np.nan) for k in variants}
    mean_pred=np.full(len(y),np.nan)
    alphas={k:[] for k in variants}
    uniq=sorted(set(groups.tolist()))
    for fold,held in enumerate(uniq,1):
        te=np.flatnonzero(groups==held); tr=np.flatnonzero(groups!=held)
        mean_pred[te]=y[tr].mean()
        for name,Xv in variants.items():
            alpha=_nested_alpha(Xv[tr],y[tr],groups[tr])
            alphas[name].append(alpha)
            pred[name][te]=ridge_fit_predict(Xv[tr],y[tr],Xv[te],alpha)
        print(f"[HOTSPOT-TRANSFER] Held out {fold}/{len(uniq)} IF30 group {held}, n={len(te)}")
    out_dir.mkdir(parents=True,exist_ok=True)
    df.to_csv(out_dir/"p5b_single_mutation_effect_dataset.csv",index=False)
    out=df[["raw_id","complex_id","mutation","location","if30_group","ddG_mutation_kcal_mol"]].copy()
    out["training_group_mean"]=mean_pred
    for k,v in pred.items():out[k+"_prediction"]=v
    out.to_csv(out_dir/"p5b_hotspot_transfer_outer_oof.csv",index=False)
    # Per-family metrics and operational hotspot proxy prevalence.
    # A mutation with ddG >= 1 kcal/mol is treated as a predeclared high-impact proxy;
    # sensitivity at 0.5 and 1.5 is reported to avoid threshold dependence.
    yclass=(y>=1.0).astype(int)
    try: pooled_ap=float(average_precision_score(yclass,pred["substitution_property_plus_location"]))
    except ValueError: pooled_ap=float("nan")
    try: pooled_auc=float(roc_auc_score(yclass,pred["substitution_property_plus_location"]))
    except ValueError: pooled_auc=float("nan")
    try: interaction_ap=float(average_precision_score(yclass,pred["substitution_property_location_interactions"]))
    except ValueError: interaction_ap=float("nan")
    try: interaction_auc=float(roc_auc_score(yclass,pred["substitution_property_location_interactions"]))
    except ValueError: interaction_auc=float("nan")
    group_rows=[]
    for g in uniq:
        idx=groups==g
        rec={"if30_group":g,"n_mutations":int(idx.sum()),"mean_baseline_mae":float(np.mean(np.abs(y[idx]-mean_pred[idx])))}
        for k,v in pred.items():rec[k+"_mae"]=float(np.mean(np.abs(y[idx]-v[idx])))
        rec["n_hotspot_proxy_ddG_ge_1"]=int((y[idx]>=1.0).sum())
        rec["hotspot_proxy_rate"]=float((y[idx]>=1.0).mean())
        if len(np.unique(yclass[idx]))==2:
            rec["location_model_average_precision"]=float(average_precision_score(yclass[idx],pred["substitution_property_plus_location"][idx]))
        else:rec["location_model_average_precision"]=None
        group_rows.append(rec)
    pd.DataFrame(group_rows).to_csv(out_dir/"p5b_hotspot_transfer_group_metrics.csv",index=False)
    delta=np.asarray([r["substitution_property_only_mae"]-r["substitution_property_plus_location_mae"] for r in group_rows])
    summary={"experiment":"SKEMPI family-held-out single-mutation impact transfer","n_unique_single_mutant_raw_records":len(df),"n_if30_groups":len(uniq),"target":"ddG = RT ln(Kd_mut/Kd_wt), positive values mean mutation weakens measured binding","operational_hotspot_proxy":"ddG >= 1.0 kcal/mol; threshold sensitivity is descriptive, not a universal biological definition","hotspot_proxy_prevalence":float(yclass.mean()),"pooled_hotspot_proxy_average_precision_location_model":pooled_ap,"pooled_hotspot_proxy_roc_auc_location_model":pooled_auc,"pooled_hotspot_proxy_average_precision_location_interaction_model":interaction_ap,"pooled_hotspot_proxy_roc_auc_location_interaction_model":interaction_auc,"macro_family_mae_substitution_only":float(np.mean([r["substitution_property_only_mae"] for r in group_rows])),"macro_family_mae_with_location":float(np.mean([r["substitution_property_plus_location_mae"] for r in group_rows])),"location_feature_macro_mae_benefit":float(delta.mean()),"location_feature_group_bootstrap_ci95":group_boot_ci(delta,seed),"groups_improved_by_location":int((delta>0).sum()),"n_groups":len(uniq),"selected_alpha_by_outer_fold":alphas,"threshold_sensitivity":{"0.5_kcal_mol":int((y>=.5).sum()),"1.0_kcal_mol":int((y>=1.0).sum()),"1.5_kcal_mol":int((y>=1.5).sum())},"interpretation":"This tests family-held-out transfer of mutation-impact and coarse interface-location annotations in SKEMPI. It does not validate Arg203/Arg205 in HERV-K Env or prove that generated peptides are experimentally active."}
    (out_dir/"p5b_hotspot_transfer_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("\n[HOTSPOT-TRANSFER RESULTS]")
    print(json.dumps(summary,indent=2))
    return summary



def run_hotspot_classifier(db_path: Path, out_dir: Path, seed: int = 20261108) -> dict[str, Any]:
    """Nested family-held-out classifier for high-impact single mutations.

    Operational label: measured ddG >= 1.0 kcal/mol. This is a SKEMPI
    mutation-impact proxy, not a verified HERV-K Env hotspot label.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    df = extract_single_mutation_effects(db_path)
    X_sub, X_loc, X_inter, ddg, groups = hotspot_feature_matrix(df)
    X_variants = {
        "Substitution_only": X_sub,
        "Substitution_plus_location": np.column_stack([X_sub, X_loc]),
        "Substitution_location_interactions": np.column_stack([X_sub, X_loc, X_inter]),
    }
    y = (ddg >= 1.0).astype(int)
    unique = sorted(set(groups.tolist()))
    oof = {k: np.full(len(y), np.nan) for k in X_variants}
    selected_c = {k: [] for k in X_variants}
    c_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    for fold, held in enumerate(unique, 1):
        te = np.flatnonzero(groups == held)
        tr = np.flatnonzero(groups != held)
        gtr = groups[tr]
        inner = GroupKFold(n_splits=min(3, len(set(gtr.tolist()))))
        for name, Xv in X_variants.items():
            best = None
            for C in c_grid:
                inner_group_aps = []
                for itr, idev in inner.split(Xv[tr], y[tr], gtr):
                    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
                    A = imputer.fit_transform(Xv[tr][itr])
                    B = imputer.transform(Xv[tr][idev])
                    scaler = StandardScaler().fit(A)
                    A = scaler.transform(A); B = scaler.transform(B)
                    clf = LogisticRegression(C=C, class_weight="balanced", solver="liblinear",
                                             max_iter=10000, random_state=seed)
                    clf.fit(A, y[tr][itr])
                    prob = clf.predict_proba(B)[:, 1]
                    dev_groups = gtr[idev]
                    for dg in sorted(set(dev_groups.tolist())):
                        ix = dev_groups == dg
                        if len(np.unique(y[tr][idev][ix])) == 2:
                            inner_group_aps.append(float(average_precision_score(y[tr][idev][ix], prob[ix])))
                score = float(np.mean(inner_group_aps)) if inner_group_aps else -1.0
                key = (score, -C)
                if best is None or key > best[0]:
                    best = (key, C)
            C = float(best[1])
            selected_c[name].append(C)
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            A = imputer.fit_transform(Xv[tr]); B = imputer.transform(Xv[te])
            scaler = StandardScaler().fit(A)
            A = scaler.transform(A); B = scaler.transform(B)
            clf = LogisticRegression(C=C, class_weight="balanced", solver="liblinear",
                                     max_iter=10000, random_state=seed)
            clf.fit(A, y[tr])
            oof[name][te] = clf.predict_proba(B)[:, 1]
        print(f"[HOTSPOT-CLASSIFIER] Held out {fold}/{len(unique)} IF30 group {held}, n={len(te)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out = df[["raw_id", "complex_id", "mutation", "location", "if30_group", "ddG_mutation_kcal_mol"]].copy()
    out["high_impact_proxy"] = y
    for k, v in oof.items(): out[k + "_probability"] = v
    out.to_csv(out_dir / "p5b_hotspot_classifier_outer_oof.csv", index=False)

    group_rows = []
    for g in unique:
        ix = groups == g
        rec = {"if30_group": g, "n_mutations": int(ix.sum()), "positive_proxy_n": int(y[ix].sum()),
               "positive_proxy_rate": float(y[ix].mean())}
        for name, prob in oof.items():
            if len(np.unique(y[ix])) == 2:
                rec[name + "_average_precision"] = float(average_precision_score(y[ix], prob[ix]))
                rec[name + "_roc_auc"] = float(roc_auc_score(y[ix], prob[ix]))
            else:
                rec[name + "_average_precision"] = None
                rec[name + "_roc_auc"] = None
        group_rows.append(rec)
    group_df = pd.DataFrame(group_rows)
    group_df.to_csv(out_dir / "p5b_hotspot_classifier_group_metrics.csv", index=False)

    valid_groups = group_df[group_df["Substitution_only_average_precision"].notna() &
                             group_df["Substitution_plus_location_average_precision"].notna()]
    delta_ap = (valid_groups["Substitution_plus_location_average_precision"] -
                valid_groups["Substitution_only_average_precision"]).to_numpy(float)
    ci = group_boot_ci(delta_ap, seed) if len(delta_ap) else [None, None]
    summaries = {}
    for name, prob in oof.items():
        summaries[name] = {
            "pooled_average_precision": float(average_precision_score(y, prob)),
            "pooled_roc_auc": float(roc_auc_score(y, prob)),
            "macro_family_average_precision": float(group_df[name + "_average_precision"].dropna().mean()),
            "macro_family_roc_auc": float(group_df[name + "_roc_auc"].dropna().mean()),
            "n_families_with_both_classes": int(group_df[name + "_average_precision"].notna().sum()),
            "selected_C_by_outer_fold": selected_c[name],
        }
    summary = {
        "experiment": "Nested family-held-out SKEMPI high-impact single-mutation proxy classification",
        "n_unique_single_mutant_records": len(df), "n_if30_groups": len(unique),
        "positive_definition": "ddG_mutation = RT ln(Kd_mut/Kd_wt) >= 1.0 kcal/mol; operational high-impact mutation proxy, not universal hotspot definition",
        "positive_prevalence": float(y.mean()),
        "models": summaries,
        "primary_comparison": "substitution plus coarse location versus substitution-only",
        "macro_family_average_precision_difference": float(delta_ap.mean()) if len(delta_ap) else None,
        "group_bootstrap_ci95_for_macro_ap_difference": ci,
        "families_improved": int((delta_ap > 0).sum()), "families_worsened": int((delta_ap < 0).sum()),
        "n_families_with_both_classes": int(len(delta_ap)),
        "interpretation": "Tests transfer of mutation-impact patterns across IF30-held-out SKEMPI groups. It does not establish the HERV-K Env Arg203/Arg205 hotspot or experimental activity of generated peptides.",
    }
    (out_dir / "p5b_hotspot_classifier_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n[HOTSPOT-CLASSIFIER RESULTS]")
    print(json.dumps(summary, indent=2))
    return summary


def main()->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track",choices=["rifpv","family","hotspot","all"],default="all")
    ap.add_argument("--pepbi",type=Path,default=DEFAULT_PEPBI)
    ap.add_argument("--db",type=Path,default=DEFAULT_DB)
    ap.add_argument("--out",type=Path,default=DEFAULT_OUT)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.track in {"rifpv","all"}:
        run_rif_pv(args.pepbi,args.out/"pepbi_rifpv")
    if args.track in {"family","hotspot","all"}:
        if args.track in {"family","all"}:
            matrix=reconstruct_skempi(args.db,args.out/"skempi_family")
            run_family_balance(matrix,args.out/"skempi_family")
        if args.track in {"hotspot","all"}:
            run_hotspot_transfer(args.db,args.out/"skempi_hotspot_transfer")
            run_hotspot_classifier(args.db,args.out/"skempi_hotspot_transfer")
    print(f"\nPhase 5 predictive outputs: {args.out.resolve()}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())

