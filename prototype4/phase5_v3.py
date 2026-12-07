#!/usr/bin/env python3
"""Phase 5 V3 targeted extensions.

A1: PEPBI sequence-similarity-cluster holdout for the group-weighted
    physicochemical Ridge candidate, at 70% and 80% normalized global
    edit-similarity thresholds.
H1: SKEMPI hotspot-proxy classification threshold sensitivity and continuous
    mutation-impact regression with compact chemistry/location descriptors.

These are benchmark extensions, not experimental HERV-K Env validation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, mean_absolute_error

from prototype4 import phase5_improvement_suite as v2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "prototype4/results/phase5/v3"
SEED = 20261109


def _levenshtein(a: str, b: str) -> int:
    """Deterministic global Levenshtein edit distance."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            current[j] = min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb),
            )
        previous = current
    return previous[-1]


def _normalized_edit_similarity(a: str, b: str) -> float:
    """1 - edit_distance/max(lengths); explicitly not BLAST percent identity."""
    denom = max(len(a), len(b))
    if denom == 0:
        return 1.0
    return 1.0 - (_levenshtein(a, b) / denom)


def _sequence_clusters(sequences: np.ndarray, threshold: float) -> tuple[np.ndarray, pd.DataFrame]:
    """Connected components of a sequence-similarity graph (single linkage)."""
    unique = sorted(set(str(s).upper().strip() for s in sequences))
    adjacency = {s: set() for s in unique}
    edge_rows = []
    for i, a in enumerate(unique):
        for b in unique[i + 1:]:
            sim = _normalized_edit_similarity(a, b)
            if sim >= threshold:
                adjacency[a].add(b)
                adjacency[b].add(a)
                edge_rows.append({"sequence_a": a, "sequence_b": b,
                                  "normalized_global_edit_similarity": sim,
                                  "threshold": threshold})
    seen: set[str] = set()
    components: list[list[str]] = []
    for seq in unique:
        if seq in seen:
            continue
        stack, component = [seq], []
        seen.add(seq)
        while stack:
            current = stack.pop()
            component.append(current)
            for nxt in sorted(adjacency[current]):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        components.append(sorted(component))
    components.sort(key=lambda c: c[0])
    seq_to_cluster = {s: f"SIM{threshold:.2f}_{i:02d}" for i, comp in enumerate(components) for s in comp}
    labels = np.asarray([seq_to_cluster[str(s).upper().strip()] for s in sequences], dtype=str)
    assignment = pd.DataFrame([
        {"peptide_sequence": s, "sequence_length": len(s),
         "similarity_cluster": seq_to_cluster[s], "threshold": threshold,
         "cluster_size_unique_sequences": len(next(c for c in components if s in c))}
        for s in unique
    ])
    edges = pd.DataFrame(edge_rows, columns=["sequence_a", "sequence_b",
        "normalized_global_edit_similarity", "threshold"])
    return labels, assignment.merge(edges.groupby("sequence_a").size().rename("edges_from_sequence"),
                                    left_on="peptide_sequence", right_index=True, how="left").fillna({"edges_from_sequence": 0})


def _boot_ci(values: np.ndarray, seed: int = SEED, reps: int = 20000) -> list[float]:
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    sims = rng.choice(values, size=(reps, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(sims, .025)), float(np.quantile(sims, .975))]


def _signflip_p(values: np.ndarray) -> float | None:
    values = np.asarray(values, float)
    n = len(values)
    if n > 20:
        return None
    observed = abs(float(values.mean()))
    hits = 0
    for mask in range(1 << n):
        signs = np.asarray([1.0 if (mask >> j) & 1 else -1.0 for j in range(n)])
        if abs(float(np.mean(values * signs))) >= observed - 1e-14:
            hits += 1
    return hits / (1 << n)


def _fit_predict_reg(Xtr, ytr, Xte, alpha: float, weights: np.ndarray | None = None) -> np.ndarray:
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    A = imp.fit_transform(np.asarray(Xtr, float))
    B = imp.transform(np.asarray(Xte, float))
    scaler = StandardScaler()
    scaler.fit(A, sample_weight=weights)
    A, B = scaler.transform(A), scaler.transform(B)
    model = Ridge(alpha=float(alpha))
    model.fit(A, np.asarray(ytr, float), sample_weight=weights)
    return model.predict(B)


def _tune_cluster_ridge(X: np.ndarray, y: np.ndarray, split_groups: np.ndarray,
                        balance_groups: np.ndarray | None = None) -> float:
    """Tune alpha using inner cluster-held-out folds; optional weights use binding groups."""
    split_groups = np.asarray(split_groups).astype(str)
    balance_groups = None if balance_groups is None else np.asarray(balance_groups).astype(str)
    n_groups = len(np.unique(split_groups))
    if n_groups < 3:
        return 1.0
    splitter = GroupKFold(n_splits=min(3, n_groups))
    best = (float("inf"), 1.0)
    for alpha in [.001, .01, .1, 1.0, 10.0, 100.0, 1000.0]:
        oof = np.full(len(y), np.nan)
        for tr, dev in splitter.split(X, y, split_groups):
            weights = v2._sample_weights(balance_groups[tr]) if balance_groups is not None else None
            oof[dev] = _fit_predict_reg(X[tr], y[tr], X[dev], alpha, weights)
        macro = float(np.mean([
            np.mean(np.abs(y[split_groups == g] - oof[split_groups == g]))
            for g in sorted(set(split_groups.tolist()))
        ]))
        key = (macro, alpha)
        if key < best:
            best = key
    return float(best[1])


def _run_cluster_holdout(threshold: float, out_dir: Path) -> dict[str, Any]:
    rows = v2._read_rows(v2.base.DEFAULT_PEPBI)
    sequences = np.asarray([r["peptide_sequence"] for r in rows], dtype=str)
    unique_sequences = sorted(set(sequences.tolist()))
    native = v2._native_scores(unique_sequences)
    for r in rows:
        r["native_sequence_score"] = native[r["peptide_sequence"]]
        r.update(v2.base.peptide_descriptors(r["peptide_sequence"]))
    y = np.asarray([r["experimental_dg_kcal_mol"] for r in rows], float)
    binding = np.asarray([r["binding_group"] for r in rows], str)
    seq_cols = ["p5_mean_eisenberg_hydrophobicity", "p5_mean_grantham_polarity",
                "p5_net_charge_pH7_4", "p5_isoelectric_point"]
    Xp3 = np.asarray([[r["native_sequence_score"]] for r in rows], float)
    Xp5 = np.asarray([[r["native_sequence_score"]] + [r[c] for c in seq_cols] for r in rows], float)
    clusters, assignment = _sequence_clusters(sequences, threshold)
    n_clusters = len(np.unique(clusters))
    if n_clusters < 4:
        raise RuntimeError(f"Only {n_clusters} sequence clusters at threshold {threshold:.2f}; insufficient for nested evaluation")

    predictions = {"training_cluster_mean": np.full(len(y), np.nan),
                   "P3_nested_Ridge": np.full(len(y), np.nan),
                   "P5_sequence_properties_Ridge": np.full(len(y), np.nan),
                   "P5_binding_group_weighted_Ridge": np.full(len(y), np.nan)}
    selected = {k: [] for k in predictions if k != "training_cluster_mean"}
    outer = LeaveOneGroupOut()
    for fold, (tr, te) in enumerate(outer.split(Xp5, y, clusters), 1):
        gtr = clusters[tr]
        predictions["training_cluster_mean"][te] = float(y[tr].mean())
        a3 = _tune_cluster_ridge(Xp3[tr], y[tr], gtr)
        predictions["P3_nested_Ridge"][te] = _fit_predict_reg(Xp3[tr], y[tr], Xp3[te], a3)
        selected["P3_nested_Ridge"].append(a3)
        a5 = _tune_cluster_ridge(Xp5[tr], y[tr], gtr)
        predictions["P5_sequence_properties_Ridge"][te] = _fit_predict_reg(Xp5[tr], y[tr], Xp5[te], a5)
        selected["P5_sequence_properties_Ridge"].append(a5)
        aw = _tune_cluster_ridge(Xp5[tr], y[tr], gtr, balance_groups=binding[tr])
        weights = v2._sample_weights(binding[tr])
        predictions["P5_binding_group_weighted_Ridge"][te] = _fit_predict_reg(Xp5[tr], y[tr], Xp5[te], aw, weights)
        selected["P5_binding_group_weighted_Ridge"].append(aw)
        print(f"[P5-A-V3 {threshold:.0%}] cluster {fold}/{n_clusters}: {clusters[te][0]}, n={len(te)}")

    assignment_path = out_dir / f"pepbi_sequence_clusters_{int(threshold*100)}.csv"
    assignment.to_csv(assignment_path, index=False)
    pred_df = pd.DataFrame({"peptide_sequence": sequences, "binding_group": binding,
                            "similarity_cluster": clusters, "y_true": y})
    for name, pred in predictions.items():
        pred_df[name + "_prediction"] = pred
    pred_path = out_dir / f"pepbi_cluster_oof_{int(threshold*100)}.csv"
    pred_df.to_csv(pred_path, index=False)

    cluster_rows = []
    for g in sorted(set(clusters.tolist())):
        ix = clusters == g
        rec = {"similarity_cluster": g, "n_observations": int(ix.sum()),
               "n_unique_peptides": int(len(set(sequences[ix]))),
               "binding_groups": ";".join(sorted(set(binding[ix])))}
        for name, pred in predictions.items():
            rec[name + "_mae"] = float(np.mean(np.abs(y[ix] - pred[ix])))
        cluster_rows.append(rec)
    gm = pd.DataFrame(cluster_rows)
    gm.to_csv(out_dir / f"pepbi_cluster_metrics_{int(threshold*100)}.csv", index=False)

    effects = {}
    for challenger, reference in [
        ("P5_binding_group_weighted_Ridge", "P3_nested_Ridge"),
        ("P5_binding_group_weighted_Ridge", "training_cluster_mean"),
        ("P5_sequence_properties_Ridge", "P3_nested_Ridge"),
    ]:
        delta = gm[reference + "_mae"].to_numpy(float) - gm[challenger + "_mae"].to_numpy(float)
        effects[f"{challenger}_vs_{reference}"] = {
            "mean_cluster_mae_reduction": float(delta.mean()),
            "cluster_bootstrap_ci95": _boot_ci(delta, seed=SEED + int(threshold * 100)),
            "exact_signflip_p_two_sided": _signflip_p(delta),
            "clusters_improved": int((delta > 0).sum()),
            "clusters_worsened": int((delta < 0).sum()),
            "n_independent_sequence_clusters": len(delta),
        }
    summary = {
        "track": "PEPBI sequence-similarity-cluster-held-out evaluation",
        "similarity_definition": "1 - global Levenshtein edit distance / max(sequence lengths); connected components (single linkage)",
        "threshold": threshold, "n_observations": len(y),
        "n_unique_peptides": len(unique_sequences), "n_similarity_clusters": n_clusters,
        "models": [{"model": k, "pooled_mae": float(mean_absolute_error(y, p)),
                    "macro_cluster_mae": float(gm[k + "_mae"].mean())}
                   for k, p in predictions.items()],
        "paired_cluster_effects": effects,
        "selected_alpha_by_outer_cluster": selected,
        "model_selection_history_note": "The group-weighted P5 model was selected after prior analyses of this same 46-row PEPBI dataset. These cluster-holdout results are a useful robustness reanalysis but are not an untouched independent confirmation; a separate external peptide benchmark is needed for confirmatory evidence.",
        "interpretation": "A stricter sequence-similarity transfer stress test. With only 12 unique peptides, the number of independent clusters is small; this does not establish broad peptide-space generalization or HERV-K Env binding."
    }
    (out_dir / f"pepbi_cluster_summary_{int(threshold*100)}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[P5-A V3 {threshold:.0%} SEQUENCE-CLUSTER RESULTS]")
    print(pd.DataFrame(summary["models"]).to_string(index=False))
    print(json.dumps(effects, indent=2))
    return summary


def run_p5a(out_dir: Path) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Also calculate paired effects for the already-completed binding-group holdout.
    prior = ROOT / "prototype4/results/phase5/improvement_suite/rifpv_v2/binding_group_holdout_group_metrics.csv"
    if prior.exists():
        gm = pd.read_csv(prior)
        needed = ["training_group_mean_mae", "P3_nested_Ridge_mae",
                  "P5_sequence_properties_group_weighted_Ridge_mae"]
        if all(c in gm.columns for c in needed):
            weighted = gm[needed[2]].to_numpy(float)
            paired = {}
            for ref in [needed[0], needed[1]]:
                delta = gm[ref].to_numpy(float) - weighted
                paired[ref] = {"mean_macro_group_mae_reduction": float(delta.mean()),
                               "group_bootstrap_ci95": _boot_ci(delta, seed=SEED),
                               "exact_signflip_p_two_sided": _signflip_p(delta),
                               "groups_improved": int((delta > 0).sum()),
                               "groups_worsened": int((delta < 0).sum()),
                               "n_groups": len(delta)}
            (out_dir / "binding_group_weighted_paired_effects.json").write_text(json.dumps(paired, indent=2) + "\n")
            print("\n[P5-A V3] Paired statistics for existing binding-group holdout:")
            print(json.dumps(paired, indent=2))
        else:
            print("[WARN] Existing P5-A group-metrics file has unexpected columns; paired summary skipped.")
    else:
        print(f"[WARN] Existing group-metrics file not found: {prior}. Run the corrected accuracy track first.")

    summaries = []
    for threshold in (.70, .80):
        summaries.append(_run_cluster_holdout(threshold, out_dir))
    return summaries


def _safe_logit_predict(Xtr, ytr, Xte, C: float) -> np.ndarray:
    ytr = np.asarray(ytr, int)
    if len(np.unique(ytr)) < 2:
        # A training-fold prevalence fallback; no test labels are used.
        prior = (float(ytr.sum()) + 1.0) / (len(ytr) + 2.0)
        return np.full(len(Xte), prior, float)
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    A = imp.fit_transform(np.asarray(Xtr, float))
    B = imp.transform(np.asarray(Xte, float))
    scaler = StandardScaler()
    A = scaler.fit_transform(A)
    B = scaler.transform(B)
    model = LogisticRegression(C=float(C), class_weight="balanced", solver="liblinear",
                               max_iter=30000, random_state=SEED)
    model.fit(A, ytr)
    return model.predict_proba(B)[:, 1]


def _tune_logit_safe(X, y, groups) -> float:
    groups = np.asarray(groups).astype(str)
    n_groups = len(np.unique(groups))
    if n_groups < 3:
        return 1.0
    splitter = GroupKFold(n_splits=min(3, n_groups))
    best = (-np.inf, -1.0)
    for C in [.001, .01, .1, 1.0, 10.0, 100.0]:
        oof = np.full(len(y), np.nan)
        for tr, dev in splitter.split(X, y, groups):
            oof[dev] = _safe_logit_predict(X[tr], y[tr], X[dev], C)
        valid = np.isfinite(oof)
        score = v2._macro_ap(np.asarray(y)[valid], oof[valid], groups[valid])
        if not np.isfinite(score):
            score = -1.0
        key = (float(score), -float(C))
        if key > best:
            best = key
    return float(-best[1]) if best[1] < 0 else 1.0


def _classification_track(df: pd.DataFrame, Xchem: np.ndarray, Xloc: np.ndarray,
                          groups: np.ndarray, threshold: float, out_dir: Path) -> dict[str, Any]:
    y = (df.ddG_mutation_kcal_mol.to_numpy(float) >= threshold).astype(int)
    Xmodels = {"chemistry_only_8": Xchem,
               "chemistry_plus_location_14": np.column_stack([Xchem, Xloc])}
    pred = {name: np.full(len(y), np.nan) for name in Xmodels}
    outer = LeaveOneGroupOut()
    uniq = sorted(set(groups.tolist()))
    selected = {name: [] for name in Xmodels}
    for fold, (tr, te) in enumerate(outer.split(Xchem, y, groups), 1):
        for name, X in Xmodels.items():
            C = _tune_logit_safe(X[tr], y[tr], groups[tr])
            pred[name][te] = _safe_logit_predict(X[tr], y[tr], X[te], C)
            selected[name].append(C)
    group_rows = []
    for g in uniq:
        ix = groups == g
        rec = {"if30_group": g, "n": int(ix.sum()), "positives": int(y[ix].sum()),
               "negative": int((1-y[ix]).sum())}
        for name, p in pred.items():
            if len(np.unique(y[ix])) == 2:
                rec[name + "_ap"] = float(average_precision_score(y[ix], p[ix]))
                rec[name + "_roc_auc"] = float(roc_auc_score(y[ix], p[ix]))
            else:
                rec[name + "_ap"] = np.nan
                rec[name + "_roc_auc"] = np.nan
        group_rows.append(rec)
    gm = pd.DataFrame(group_rows)
    eligible = gm[gm["chemistry_only_8_ap"].notna() & gm["chemistry_plus_location_14_ap"].notna()]
    delta = (eligible["chemistry_plus_location_14_ap"] - eligible["chemistry_only_8_ap"]).to_numpy(float)
    pooled = {
        name: (float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None)
        for name, p in pred.items()
    }
    result = {
        "threshold_kcal_mol": threshold,
        "positive_count": int(y.sum()), "positive_prevalence": float(y.mean()),
        "n_groups": len(uniq), "n_groups_with_both_classes": len(eligible),
        "pooled_average_precision": pooled,
        "macro_family_average_precision": {
            "chemistry_only_8": float(eligible["chemistry_only_8_ap"].mean()) if len(eligible) else None,
            "chemistry_plus_location_14": float(eligible["chemistry_plus_location_14_ap"].mean()) if len(eligible) else None,
        },
        "macro_family_ap_difference": float(delta.mean()) if len(delta) else None,
        "group_bootstrap_ci95": _boot_ci(delta, seed=SEED + int(threshold*100)) if len(delta) else None,
        "exact_signflip_p_two_sided": _signflip_p(delta) if len(delta) else None,
        "groups_improved": int((delta > 0).sum()), "groups_worsened": int((delta < 0).sum()),
        "groups_tied": int((delta == 0).sum()), "eligible_groups": eligible.if30_group.tolist(),
        "selected_C": selected,
        "interpretation": "Operational mutation-impact classification only; not proof of a physical hotspot or HERV-K Env validation. Threshold 1.0 is primary; other thresholds are sensitivity analyses."
    }
    gm.to_csv(out_dir / f"hotspot_threshold_{threshold:.1f}_group_metrics.csv", index=False)
    pd.DataFrame({"if30_group": groups, "ddG": df.ddG_mutation_kcal_mol.to_numpy(float),
                  "label": y, **{k + "_probability": v for k, v in pred.items()}}).to_csv(
                      out_dir / f"hotspot_threshold_{threshold:.1f}_outer_oof.csv", index=False)
    return result


def _continuous_ddg(df: pd.DataFrame, Xchem: np.ndarray, Xloc: np.ndarray,
                    groups: np.ndarray, out_dir: Path) -> dict[str, Any]:
    y = df.ddG_mutation_kcal_mol.to_numpy(float)
    Xmodels = {"chemistry_only_8": Xchem,
               "chemistry_plus_location_14": np.column_stack([Xchem, Xloc])}
    pred = {k: np.full(len(y), np.nan) for k in Xmodels}
    selected = {k: [] for k in Xmodels}
    outer = LeaveOneGroupOut()
    uniq = sorted(set(groups.tolist()))
    for fold, (tr, te) in enumerate(outer.split(Xchem, y, groups), 1):
        for name, X in Xmodels.items():
            alpha, _ = v2._tune_reg(X[tr], y[tr], groups[tr], kind="ridge", weighted=False)
            pred[name][te] = v2._fit_reg(X[tr], y[tr], X[te], alpha, kind="ridge")
            selected[name].append(alpha)
    group_rows = []
    for g in uniq:
        ix = groups == g
        rec = {"if30_group": g, "n": int(ix.sum())}
        for name, p in pred.items():
            rec[name + "_mae"] = float(np.mean(np.abs(y[ix] - p[ix])))
        group_rows.append(rec)
    gm = pd.DataFrame(group_rows)
    delta = (gm["chemistry_only_8_mae"] - gm["chemistry_plus_location_14_mae"]).to_numpy(float)
    for name, p in pred.items():
        pass
    oof = pd.DataFrame({"if30_group": groups, "ddG_true": y})
    for name, p in pred.items():
        oof[name + "_prediction"] = p
    oof.to_csv(out_dir / "hotspot_continuous_ddg_outer_oof.csv", index=False)
    gm.to_csv(out_dir / "hotspot_continuous_ddg_group_metrics.csv", index=False)
    rho = float(spearmanr(y, pred["chemistry_plus_location_14"]).statistic)
    return {
        "target": "continuous ddG_mutation_kcal_mol",
        "features": {"chemistry_only": 8, "chemistry_plus_location": 14},
        "models": {
            name: {"pooled_mae": float(mean_absolute_error(y, p)),
                   "macro_family_mae": float(gm[name + "_mae"].mean()),
                   "worst_family_mae": float(gm[name + "_mae"].max()),
                   "spearman_over_all_rows_descriptive": float(spearmanr(y, p).statistic),
                   "selected_alpha_by_outer_fold": selected[name]}
            for name, p in pred.items()
        },
        "location_macro_family_mae_reduction": float(delta.mean()),
        "group_bootstrap_ci95": _boot_ci(delta),
        "exact_signflip_p_two_sided": _signflip_p(delta),
        "groups_improved": int((delta > 0).sum()), "groups_worsened": int((delta < 0).sum()),
        "n_groups": len(uniq),
        "model_selection_history_note": "The compact feature set was selected after prior analyses of these same SKEMPI observations; this continuous-target result is exploratory, not independent confirmation.",
        "interpretation": "Continuous mutation-impact prediction across historical SKEMPI IF30-held-out groups; not HERV-K Env hotspot validation."
    }


def run_hotspot_v3(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = v2.base.extract_single_mutation_effects(v2.base.DEFAULT_DB)
    Xsub, Xloc, Xinter, y, groups = v2.base.hotspot_feature_matrix(df)
    # The installed feature builder has 8 chemical deltas and 6 location indicators = 14 features.
    # Interaction terms are separately available but are not part of this compact primary model.
    Xchem = Xsub[:, 380:388]
    groups = np.asarray(groups).astype(str)
    threshold_results = []
    for threshold in (.5, 1.0, 1.5, 2.0):
        result = _classification_track(df, Xchem, Xloc, groups, threshold, out_dir)
        threshold_results.append(result)
        print(f"[P5-H V3] threshold {threshold:.1f}: AP difference={result['macro_family_ap_difference']}, "
              f"eligible groups={result['n_groups_with_both_classes']}")
    continuous = _continuous_ddg(df, Xchem, Xloc, groups, out_dir)
    summary = {
        "track": "P5-H threshold sensitivity and continuous mutation-impact prediction",
        "n_records": len(df), "n_if30_groups": len(np.unique(groups)),
        "unique_predictors": 8, "location_indicators": 6, "compact_combined_feature_count": 14,
        "threshold_sensitivity": threshold_results,
        "continuous_ddg": continuous,
        "primary_threshold": 1.0,
        "multiple_comparison_note": "1.0 kcal/mol is the prespecified primary operational threshold; 0.5, 1.5 and 2.0 are sensitivity analyses and are not additional confirmatory tests.",
        "model_selection_history_note": "The compact chemistry-plus-location model was selected after prior analyses of these same SKEMPI observations. V3 threshold and continuous-target analyses are exploratory reanalyses, not untouched independent confirmation.",
        "warning": "Threshold labels are operational mutation-impact proxies. This does not establish a physical hotspot at HERV-K Env Arg203/Arg205 or biological activity of designed peptides."
    }
    (out_dir / "hotspot_v3_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n[P5-H V3 SUMMARY]")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["accuracy-cluster", "hotspot-v3", "all"], default="all")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.track in {"accuracy-cluster", "all"}:
        run_p5a(args.out / "rifpv_sequence_cluster")
    if args.track in {"hotspot-v3", "all"}:
        run_hotspot_v3(args.out / "hotspot_thresholds")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
