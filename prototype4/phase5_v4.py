#!/usr/bin/env python3
"""Phase 5 V4 targeted model updates.

P5-A: Factorial PEPBI tests that separate feature effects from weighting effects,
      evaluated by binding-group holdout and sequence-cluster holdout.
P5-H: Family/class-balanced logistic classifier for SKEMPI high-impact mutation
      proxy labels, compared with the existing chemistry-only and unweighted
      chemistry+location classifiers.

All outputs are exploratory benchmark results. They do not establish HERV-K Env
binding, a physical hotspot at Arg203/Arg205, or experimental activity of designs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error, average_precision_score, roc_auc_score

from prototype4 import phase5_improvement_suite as v2
from prototype4 import phase5_v3 as v3
from prototype4 import phase5_predictive_extensions as base

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "prototype4/results/phase5/v4"
SEED = 20261109


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sample_weights(groups: np.ndarray) -> np.ndarray:
    """Inverse group-size weights normalized to sum to n_training_rows."""
    g = np.asarray(groups).astype(str)
    _, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    raw = 1.0 / counts[inv].astype(float)
    w = raw * (len(raw) / raw.sum())
    if not np.isclose(w.sum(), len(w), atol=1e-8, rtol=0):
        raise AssertionError("Group weights do not sum to the training row count")
    return w


def _fit_ridge(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray,
               alpha: float, weights: np.ndarray | None = None) -> np.ndarray:
    Xtr = np.asarray(Xtr, float)
    Xte = np.asarray(Xte, float)
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    A = imp.fit_transform(Xtr)
    B = imp.transform(Xte)
    scaler = StandardScaler()
    scaler.fit(A, sample_weight=weights)
    A = scaler.transform(A)
    B = scaler.transform(B)
    model = Ridge(alpha=float(alpha))
    model.fit(A, np.asarray(ytr, float), sample_weight=weights)
    return model.predict(B)


def _macro_error(y: np.ndarray, pred: np.ndarray, groups: np.ndarray) -> float:
    g = np.asarray(groups).astype(str)
    vals = [float(np.mean(np.abs(y[g == k] - pred[g == k]))) for k in sorted(set(g))]
    return float(np.mean(vals))


def _bootstrap_ci(values: np.ndarray, seed: int, reps: int = 20000) -> list[float]:
    v = np.asarray(values, float)
    if len(v) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    sims = rng.choice(v, size=(reps, len(v)), replace=True).mean(axis=1)
    return [float(np.quantile(sims, .025)), float(np.quantile(sims, .975))]


def _signflip_p(values: np.ndarray) -> float | None:
    v = np.asarray(values, float)
    n = len(v)
    if n == 0 or n > 20:
        return None
    observed = abs(float(v.mean()))
    hit = 0
    for mask in range(1 << n):
        signs = np.array([1.0 if (mask >> j) & 1 else -1.0 for j in range(n)])
        if abs(float(np.mean(v * signs))) >= observed - 1e-14:
            hit += 1
    return hit / (1 << n)


def _tune_ridge(X: np.ndarray, y: np.ndarray, split_groups: np.ndarray,
                weight_groups: np.ndarray | None = None) -> float:
    """Tune alpha only within the current outer-training partition."""
    sg = np.asarray(split_groups).astype(str)
    wg = None if weight_groups is None else np.asarray(weight_groups).astype(str)
    n_groups = len(np.unique(sg))
    if n_groups < 3:
        return 1.0
    splitter = GroupKFold(n_splits=min(3, n_groups))
    best = (float("inf"), 1.0)
    for alpha in [.001, .01, .1, 1.0, 10.0, 100.0, 1000.0]:
        oof = np.full(len(y), np.nan)
        for tr, dev in splitter.split(X, y, sg):
            w = _sample_weights(wg[tr]) if wg is not None else None
            oof[dev] = _fit_ridge(X[tr], y[tr], X[dev], alpha, w)
        score = _macro_error(np.asarray(y, float), oof, sg)
        key = (score, alpha)
        if key < best:
            best = key
    return float(best[1])


def _metrics_by_group(y: np.ndarray, pred: dict[str, np.ndarray], groups: np.ndarray) -> pd.DataFrame:
    g = np.asarray(groups).astype(str)
    rows = []
    for key in sorted(set(g)):
        idx = g == key
        row: dict[str, Any] = {"evaluation_group": key, "n_rows": int(idx.sum())}
        for name, p in pred.items():
            row[name + "_mae"] = float(np.mean(np.abs(y[idx] - p[idx])))
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_effect(group_df: pd.DataFrame, challenger: str, reference: str,
                   seed: int) -> dict[str, Any]:
    delta = (group_df[reference + "_mae"] - group_df[challenger + "_mae"]).to_numpy(float)
    return {
        "challenger": challenger,
        "reference": reference,
        "mean_group_mae_reduction": float(delta.mean()),
        "group_bootstrap_ci95": _bootstrap_ci(delta, seed),
        "exact_two_sided_signflip_p": _signflip_p(delta),
        "groups_improved": int((delta > 0).sum()),
        "groups_worsened": int((delta < 0).sum()),
        "groups_tied": int((delta == 0).sum()),
        "n_groups": int(len(delta)),
        "positive_effect_favors_challenger": True,
    }


def _run_pepbi_split(split_name: str, split_groups: np.ndarray,
                     binding_groups: np.ndarray, sequences: np.ndarray,
                     y: np.ndarray, Xp3: np.ndarray, Xchem: np.ndarray,
                     out_dir: Path, seed: int) -> dict[str, Any]:
    split_groups = np.asarray(split_groups).astype(str)
    binding_groups = np.asarray(binding_groups).astype(str)
    Xp3 = np.asarray(Xp3, float)
    Xchem = np.asarray(Xchem, float)
    Xfull = np.column_stack([Xp3, Xchem])
    unique = sorted(set(split_groups.tolist()))

    # The same feature block is evaluated with separate weighting schemes.
    # This disentangles new sequence descriptors from group weighting.
    models: dict[str, tuple[np.ndarray, str | None]] = {
        "P3_native_unweighted": (Xp3, None),
        "P3_native_binding_balanced": (Xp3, "binding"),
        "P5_physchem_unweighted": (Xchem, None),
        "P5_native_plus_physchem_unweighted": (Xfull, None),
        "P5_native_plus_physchem_binding_balanced": (Xfull, "binding"),
    }
    if split_name.startswith("sequence_cluster"):
        models["P5_native_plus_physchem_cluster_balanced"] = (Xfull, "split")

    pred = {"training_group_mean": np.full(len(y), np.nan)}
    selected: dict[str, list[dict[str, Any]]] = {}
    for name in models:
        pred[name] = np.full(len(y), np.nan)
        selected[name] = []

    outer = LeaveOneGroupOut()
    for fold, (tr, te) in enumerate(outer.split(Xfull, y, split_groups), 1):
        pred["training_group_mean"][te] = float(np.mean(y[tr]))
        for name, (X, weight_mode) in models.items():
            if weight_mode == "binding":
                wg = binding_groups
            elif weight_mode == "split":
                wg = split_groups
            else:
                wg = None
            alpha = _tune_ridge(X[tr], y[tr], split_groups[tr],
                               None if wg is None else wg[tr])
            weights = None if wg is None else _sample_weights(wg[tr])
            pred[name][te] = _fit_ridge(X[tr], y[tr], X[te], alpha, weights)
            selected[name].append({"outer_fold": fold, "heldout_group": str(split_groups[te[0]]),
                                   "n_test": int(len(te)), "alpha": alpha,
                                   "weight_mode": weight_mode or "none"})
        print(f"[P5-V4 PEPBI {split_name}] fold {fold}/{len(unique)}: "
              f"{split_groups[te[0]]}, n={len(te)}")

    if any(not np.isfinite(p).all() for p in pred.values()):
        raise RuntimeError(f"Incomplete OOF predictions in {split_name}")

    group_df = _metrics_by_group(y, pred, split_groups)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({"peptide_sequence": sequences, "binding_group": binding_groups,
                           "evaluation_group": split_groups, "y_true_experimental_dg": y})
    for name, p in pred.items():
        out_df[name + "_prediction"] = p
    out_df.to_csv(out_dir / f"{split_name}_outer_oof.csv", index=False)
    group_df.to_csv(out_dir / f"{split_name}_group_metrics.csv", index=False)

    model_rows = []
    for name, p in pred.items():
        model_rows.append({"model": name,
                           "pooled_mae": float(mean_absolute_error(y, p)),
                           "macro_evaluation_group_mae": float(group_df[name + "_mae"].mean()),
                           "worst_evaluation_group_mae": float(group_df[name + "_mae"].max())})

    effects = []
    for challenger, reference in [
        ("P5_native_plus_physchem_binding_balanced", "P3_native_unweighted"),
        ("P5_native_plus_physchem_binding_balanced", "P3_native_binding_balanced"),
        ("P5_native_plus_physchem_binding_balanced", "P5_native_plus_physchem_unweighted"),
        ("P5_native_plus_physchem_binding_balanced", "training_group_mean"),
        ("P5_native_plus_physchem_unweighted", "P3_native_unweighted"),
        ("P5_physchem_unweighted", "P3_native_unweighted"),
    ]:
        effects.append(_paired_effect(group_df, challenger, reference, seed + len(effects)))
    if split_name.startswith("sequence_cluster"):
        effects.extend([
            _paired_effect(group_df, "P5_native_plus_physchem_cluster_balanced",
                           "P5_native_plus_physchem_binding_balanced", seed + 20),
            _paired_effect(group_df, "P5_native_plus_physchem_cluster_balanced",
                           "P5_native_plus_physchem_unweighted", seed + 21),
            _paired_effect(group_df, "P5_native_plus_physchem_cluster_balanced",
                           "training_group_mean", seed + 22),
            _paired_effect(group_df, "P3_native_binding_balanced",
                           "P3_native_unweighted", seed + 23),
        ])

    summary = {
        "experiment": "P5 V4 PEPBI sequence-property model factorization",
        "split": split_name,
        "n_observations": int(len(y)),
        "n_unique_peptides": int(len(set(sequences.tolist()))),
        "n_binding_groups": int(len(set(binding_groups.tolist()))),
        "n_evaluation_groups": int(len(unique)),
        "feature_ablation": "P3 native score vs physicochemical-only vs native+physicochemical",
        "weighting_ablation": "none vs binding-group-balanced; cluster-balanced in sequence-cluster tracks",
        "models": model_rows,
        "paired_effects": effects,
        "nested_alpha_by_outer_fold": selected,
        "similarity_definition": "If clustered: single-linkage connected components using normalized global Levenshtein similarity = 1 - edit_distance/max(sequence_lengths). This is not BLAST percent identity.",
        "history_note": "P5 model selection was informed by earlier results on these same PEPBI observations. This is a robustness reanalysis, not untouched independent confirmation.",
        "interpretation": "Positive held-out results support the specified PEPBI benchmark only. They do not prove binding to HERV-K Env or activity of newly generated candidates.",
    }
    (out_dir / f"{split_name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[P5-V4 PEPBI RESULTS: {split_name}]")
    print(pd.DataFrame(model_rows).to_string(index=False))
    for effect in effects:
        print(effect)
    return summary


def run_pepbi(out_dir: Path, pepbi_path: Path | None = None) -> dict[str, Any]:
    """Run group-holdout plus 70/80% sequence-cluster holdout factorial ablations."""
    from prototype4.target_context_external_validation import _read_rows, _native_scores

    path = Path(pepbi_path) if pepbi_path else base.DEFAULT_PEPBI
    rows = _read_rows(path)
    seqs = np.asarray([r["peptide_sequence"] for r in rows], dtype=str)
    unique_sequences = sorted(set(seqs.tolist()))
    native_map = _native_scores(unique_sequences)
    for r in rows:
        r["native_sequence_score"] = float(native_map[r["peptide_sequence"]])
        r.update(base.peptide_descriptors(r["peptide_sequence"]))

    y = np.asarray([r["experimental_dg_kcal_mol"] for r in rows], float)
    binding = np.asarray([r["binding_group"] for r in rows], str)
    Xp3 = np.asarray([[r["native_sequence_score"]] for r in rows], float)
    chem_cols = ["p5_mean_eisenberg_hydrophobicity", "p5_mean_grantham_polarity",
                 "p5_net_charge_pH7_4", "p5_isoelectric_point"]
    Xchem = np.asarray([[r[c] for c in chem_cols] for r in rows], float)

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Any] = {}
    outputs["binding_group_holdout"] = _run_pepbi_split(
        "binding_group_holdout", binding, binding, seqs, y, Xp3, Xchem,
        out_dir / "binding_group_holdout", SEED)
    for threshold in (.70, .80):
        clusters, assignment = v3._sequence_clusters(seqs, threshold)
        cluster_name = f"sequence_cluster_{int(threshold*100)}"
        assignment.to_csv(out_dir / f"{cluster_name}_assignments.csv", index=False)
        outputs[cluster_name] = _run_pepbi_split(
            cluster_name, clusters, binding, seqs, y, Xp3, Xchem,
            out_dir / cluster_name, SEED + int(threshold*100))
    manifest = {
        "pepbi_input": str(path.resolve()),
        "pepbi_sha256": _sha256(path),
        "n_rows": int(len(rows)),
        "n_unique_peptides": int(len(unique_sequences)),
        "n_binding_groups": int(len(set(binding.tolist()))),
        "sequence_features": ["native_sequence_score", *chem_cols],
        "model_selection_note": "Nested alpha tuning is inside each outer split; model-family choice remains exploratory because prior P5 selection used this benchmark.",
    }
    (out_dir / "p5a_v4_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return outputs


def _family_class_weights(groups: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Equal total weight per family; within family, equal class mass when both classes exist."""
    g = np.asarray(groups).astype(str)
    y = np.asarray(y, int)
    unique_g = sorted(set(g.tolist()))
    F = len(unique_g)
    w = np.zeros(len(y), float)
    for group in unique_g:
        idx_g = np.flatnonzero(g == group)
        classes = sorted(set(y[idx_g].tolist()))
        n_classes = len(classes)
        for cls in classes:
            idx_gc = idx_g[y[idx_g] == cls]
            w[idx_gc] = 1.0 / (F * n_classes * len(idx_gc))
    w *= len(w) / w.sum()
    if not np.isclose(w.sum(), len(w), atol=1e-8, rtol=0):
        raise AssertionError("Family/class weights do not sum to n_training")
    return w


def _fit_logistic(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, C: float,
                  groups_tr: np.ndarray, mode: str) -> np.ndarray:
    ytr = np.asarray(ytr, int)
    if len(np.unique(ytr)) < 2:
        prior = (float(ytr.sum()) + 1.0) / (len(ytr) + 2.0)
        return np.full(len(Xte), prior, float)
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    A = imp.fit_transform(np.asarray(Xtr, float))
    B = imp.transform(np.asarray(Xte, float))
    weights = None
    if mode == "family_class_balanced":
        weights = _family_class_weights(groups_tr, ytr)
    scaler = StandardScaler()
    scaler.fit(A, sample_weight=weights)
    A = scaler.transform(A)
    B = scaler.transform(B)
    class_weight = "balanced" if mode == "unweighted_class_balanced" else None
    clf = LogisticRegression(C=float(C), class_weight=class_weight, solver="liblinear",
                             max_iter=30000, random_state=SEED)
    clf.fit(A, ytr, sample_weight=weights)
    return clf.predict_proba(B)[:, 1]


def _macro_ap_on_groups(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> float:
    g = np.asarray(groups).astype(str)
    vals = []
    for group in sorted(set(g.tolist())):
        idx = g == group
        if len(np.unique(y[idx])) == 2:
            vals.append(float(average_precision_score(y[idx], p[idx])))
    return float(np.mean(vals)) if vals else float("nan")


def _tune_logistic_C(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                     mode: str) -> float:
    groups = np.asarray(groups).astype(str)
    unique = sorted(set(groups.tolist()))
    if len(unique) < 3:
        return 1.0
    splitter = GroupKFold(n_splits=min(3, len(unique)))
    best = (-np.inf, 1.0)
    for C in [.001, .01, .1, 1.0, 10.0, 100.0]:
        oof = np.full(len(y), np.nan)
        for tr, dev in splitter.split(X, y, groups):
            oof[dev] = _fit_logistic(X[tr], y[tr], X[dev], C, groups[tr], mode)
        score = _macro_ap_on_groups(y, oof, groups)
        if not np.isfinite(score):
            score = -1.0
        key = (score, -C)
        if key > best:
            best = key
    return float(-best[1])


def run_hotspot(out_dir: Path, db_path: Path | None = None) -> dict[str, Any]:
    """Test whether family/class-balanced learning improves the locked 14-feature classifier."""
    db = Path(db_path) if db_path else base.DEFAULT_DB
    df = base.extract_single_mutation_effects(db)
    Xsub, Xloc, _Xinter, ddg, groups = base.hotspot_feature_matrix(df)
    Xchem = np.asarray(Xsub[:, 380:388], float)
    Xcomb = np.column_stack([Xchem, Xloc])
    groups = np.asarray(groups).astype(str)
    y = (np.asarray(ddg, float) >= 1.0).astype(int)
    models = {
        "chemistry_only_unweighted_class_balanced": (Xchem, "unweighted_class_balanced"),
        "chemistry_location_unweighted_class_balanced": (Xcomb, "unweighted_class_balanced"),
        "chemistry_location_family_class_balanced": (Xcomb, "family_class_balanced"),
    }
    unique = sorted(set(groups.tolist()))
    preds = {name: np.full(len(y), np.nan) for name in models}
    selected: dict[str, list[dict[str, Any]]] = {name: [] for name in models}
    for fold, held in enumerate(unique, 1):
        te = np.flatnonzero(groups == held)
        tr = np.flatnonzero(groups != held)
        for name, (X, mode) in models.items():
            C = _tune_logistic_C(X[tr], y[tr], groups[tr], mode)
            preds[name][te] = _fit_logistic(X[tr], y[tr], X[te], C, groups[tr], mode)
            selected[name].append({"outer_fold": fold, "heldout_if30_group": str(held),
                                   "n_test": int(len(te)), "C": C, "fit_mode": mode})
        print(f"[P5-V4 HOTSPOT] family {fold}/{len(unique)}: {held}, n={len(te)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    oof = df[["raw_id", "complex_id", "mutation", "location", "if30_group",
              "ddG_mutation_kcal_mol"]].copy()
    oof["high_impact_proxy_ddg_ge_1"] = y
    for name, p in preds.items():
        # These are ranking scores from logistic models; calibration is not claimed.
        oof[name + "_score"] = p
    oof.to_csv(out_dir / "hotspot_v4_outer_oof.csv", index=False)

    group_rows = []
    for g in unique:
        idx = groups == g
        rec: dict[str, Any] = {"if30_group": g, "n_records": int(idx.sum()),
                               "positive_n": int(y[idx].sum()), "negative_n": int((1-y[idx]).sum())}
        for name, p in preds.items():
            if len(np.unique(y[idx])) == 2:
                rec[name + "_ap"] = float(average_precision_score(y[idx], p[idx]))
                rec[name + "_roc_auc"] = float(roc_auc_score(y[idx], p[idx]))
            else:
                rec[name + "_ap"] = np.nan
                rec[name + "_roc_auc"] = np.nan
        group_rows.append(rec)
    gm = pd.DataFrame(group_rows)
    gm.to_csv(out_dir / "hotspot_v4_group_metrics.csv", index=False)

    eligible = gm[gm["chemistry_only_unweighted_class_balanced_ap"].notna() &
                  gm["chemistry_location_unweighted_class_balanced_ap"].notna() &
                  gm["chemistry_location_family_class_balanced_ap"].notna()]
    effects = []
    for challenger, reference, label in [
        ("chemistry_location_unweighted_class_balanced", "chemistry_only_unweighted_class_balanced",
         "location increment vs chemistry-only"),
        ("chemistry_location_family_class_balanced", "chemistry_location_unweighted_class_balanced",
         "family/class weighting increment vs unweighted location model"),
        ("chemistry_location_family_class_balanced", "chemistry_only_unweighted_class_balanced",
         "family/class balanced location model vs chemistry-only"),
    ]:
        delta = (eligible[challenger + "_ap"] - eligible[reference + "_ap"]).to_numpy(float)
        effects.append({"comparison": label, "challenger": challenger, "reference": reference,
                        "macro_family_ap_reduction_or_gain": float(delta.mean()),
                        "group_bootstrap_ci95": _bootstrap_ci(delta, SEED + len(effects)),
                        "exact_two_sided_signflip_p": _signflip_p(delta),
                        "families_improved": int((delta > 0).sum()),
                        "families_worsened": int((delta < 0).sum()),
                        "families_tied": int((delta == 0).sum()),
                        "n_eligible_families": int(len(delta))})

    model_summary = {}
    for name, p in preds.items():
        vals = gm[name + "_ap"].dropna().to_numpy(float)
        model_summary[name] = {
            "pooled_average_precision": float(average_precision_score(y, p)),
            "pooled_roc_auc": float(roc_auc_score(y, p)),
            "macro_family_average_precision": float(vals.mean()) if len(vals) else None,
            "n_families_with_both_classes": int(len(vals)),
            "selected_C_by_outer_fold": selected[name],
        }
    summary = {
        "experiment": "P5-H V4 family/class-balanced high-impact mutation proxy classification",
        "n_records": int(len(y)), "n_if30_groups": int(len(unique)),
        "n_families_with_both_classes": int(len(eligible)),
        "positive_definition": "ddG >= 1.0 kcal/mol; operational high-impact mutation proxy, not a universal hotspot definition",
        "features": {"chemistry": 8, "coarse_location": 6, "combined": 14},
        "models": model_summary,
        "paired_family_effects": effects,
        "selected_hyperparameters": selected,
        "model_selection_note": "This is an exploratory extension of V3 using the same SKEMPI records; it is not independent confirmation.",
        "interpretation": "Measures family-held-out prediction of an operational SKEMPI mutation-impact proxy. It does not validate the HERV-K Env Arg203/Arg205 site or activity of designed peptides.",
    }
    (out_dir / "hotspot_v4_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n[P5-V4 HOTSPOT RESULTS]")
    print(json.dumps({"models": model_summary, "paired_family_effects": effects}, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["accuracy", "hotspot", "all"], default="all")
    parser.add_argument("--pepbi", type=Path, default=base.DEFAULT_PEPBI)
    parser.add_argument("--db", type=Path, default=base.DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.track in {"accuracy", "all"}:
        run_pepbi(args.out / "accuracy", args.pepbi)
    if args.track in {"hotspot", "all"}:
        run_hotspot(args.out / "hotspot", args.db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

