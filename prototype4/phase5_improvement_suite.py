#!/usr/bin/env python3
"""Phase 5 improvement suite: stronger nested PEPBI models, compact SKEMPI
family-held-out models, and family-aware hotspot-proxy classification.

This is an offline research benchmark. It does not establish HERV-K Env binding
or biological activity of newly generated candidates.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, ElasticNet, LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, mean_absolute_error

from prototype4 import phase5_predictive_extensions as base
from prototype4.target_context_external_validation import _read_rows, _native_scores

ROOT = Path(__file__).resolve().parents[1]
PEPBI = ROOT / "prototype4/data/pepbi_target_context_external_validation.csv"
DB = ROOT / "prototype4/data/p4_closed_loop_registry.sqlite"
OUT = ROOT / "prototype4/results/phase5/improvement_suite"


def _finite_matrix(X):
    return np.asarray(X, dtype=float)


def _sample_weights(groups: np.ndarray, y: np.ndarray | None = None, balance_class: bool = False):
    groups = np.asarray(groups).astype(str)
    _, counts = np.unique(groups, return_counts=True)
    count_map = dict(zip(np.unique(groups), counts))
    w = np.asarray([1.0 / count_map[g] for g in groups], float)
    if balance_class and y is not None:
        y = np.asarray(y)
        classes, class_counts = np.unique(y, return_counts=True)
        class_map = {c: len(y) / (len(classes) * n) for c, n in zip(classes, class_counts)}
        w *= np.asarray([class_map[v] for v in y], float)
    w *= len(w) / w.sum()
    if not np.isclose(w.sum(), len(w), atol=1e-8, rtol=0):
        raise AssertionError("Normalized weights do not sum to training row count")
    return w


def _fit_reg(Xtr, ytr, Xte, alpha, kind="ridge", l1_ratio=.5, weights=None):
    Xtr, Xte = _finite_matrix(Xtr), _finite_matrix(Xte)
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    A, B = imp.fit_transform(Xtr), imp.transform(Xte)
    scaler = StandardScaler()
    scaler.fit(A, sample_weight=weights)
    A, B = scaler.transform(A), scaler.transform(B)
    if kind == "ridge":
        model = Ridge(alpha=float(alpha))
    elif kind == "elasticnet":
        model = ElasticNet(alpha=float(alpha), l1_ratio=float(l1_ratio),
                           max_iter=50000, tol=1e-5, random_state=20261109)
    else:
        raise ValueError(kind)
    model.fit(A, ytr, sample_weight=weights)
    return model.predict(B)


def _macro_mae(y, p, groups):
    return float(np.mean([np.mean(np.abs(y[np.asarray(groups)==g] - p[np.asarray(groups)==g]))
                          for g in sorted(set(np.asarray(groups).tolist()))]))


def _boot_ci(values, seed=20261109, reps=20000):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    sims = rng.choice(v, size=(reps, len(v)), replace=True).mean(axis=1)
    return [float(np.quantile(sims,.025)), float(np.quantile(sims,.975))]


def _signflip_p(values):
    v = np.asarray(values, float)
    if len(v) > 20: return None
    obs = abs(v.mean()); n = len(v); hits = 0
    for mask in range(1 << n):
        signs = np.asarray([1.0 if (mask >> j)&1 else -1.0 for j in range(n)])
        if abs(np.mean(v*signs)) >= obs - 1e-14: hits += 1
    return hits/(1 << n)


def _tune_reg(X, y, groups, kind="ridge", weighted=False):
    groups = np.asarray(groups).astype(str)
    n_groups = len(np.unique(groups))
    if n_groups < 3:
        return (1.0, .5)
    n_splits = min(3, n_groups)
    splitter = GroupKFold(n_splits=n_splits)
    if kind == "ridge":
        params = [(a,.5) for a in [.01,.1,1.,10.,100.,1000.]]
    else:
        params = [(a,l) for a in [.001,.01,.1,1.,10.] for l in [.1,.5,.9]]
    best = None
    for alpha,l1 in params:
        oof = np.full(len(y), np.nan)
        for tr,dev in splitter.split(X,y,groups):
            w = _sample_weights(groups[tr]) if weighted else None
            oof[dev] = _fit_reg(X[tr],y[tr],X[dev],alpha,kind,l1,w)
        score = _macro_mae(y,oof,groups)
        key = (score, alpha, l1)
        if best is None or key < best[0]: best=(key,alpha,l1)
    return float(best[1]),float(best[2])


def _eval_reg_track(Xs: dict[str,np.ndarray], y, groups, prefix, out_dir):
    y = np.asarray(y,float); groups=np.asarray(groups).astype(str)
    uniq=sorted(set(groups.tolist())); outer=LeaveOneGroupOut()
    specs = {
        "P3_nested_Ridge": ("p3", "ridge", False),
        "P5_sequence_properties_Ridge": ("seq", "ridge", False),
        "P5_sequence_properties_group_weighted_Ridge": ("seq", "ridge", True),
        "P5_sequence_properties_ElasticNet": ("seq", "elasticnet", False),
        "P4_feature_pair_nested_Ridge": ("p4", "ridge", False),
        "P4_geometry_feature_pair_nested_Ridge": ("p4_geometry", "ridge", False),
        "P5_interface_only_retrospective": ("struct", "ridge", False),
        "P5_combined_retrospective": ("combined", "ridge", False),
    }
    pred={"training_group_mean":np.full(len(y),np.nan)}
    chosen={}
    for name in specs: pred[name]=np.full(len(y),np.nan); chosen[name]=[]
    fold=0
    for tr,te in outer.split(np.zeros(len(y)),y,groups):
        fold+=1; gtr=groups[tr]
        pred["training_group_mean"][te]=float(y[tr].mean())
        for name,(key,kind,weighted) in specs.items():
            alpha,l1=_tune_reg(Xs[key][tr],y[tr],gtr,kind,weighted)
            w=_sample_weights(gtr) if weighted else None
            pred[name][te]=_fit_reg(Xs[key][tr],y[tr],Xs[key][te],alpha,kind,l1,w)
            chosen[name].append({"outer_fold":fold,"heldout_group":str(groups[te[0]]),"alpha":alpha,"l1_ratio":l1})
        print(f"[{prefix}] outer fold {fold}/{len(uniq)} held out {groups[te[0]]}; n={len(te)}")
    rows=[]
    for g in uniq:
        ix=groups==g; rec={"group":g,"n":int(ix.sum())}
        for name,p in pred.items(): rec[name+"_mae"]=float(np.mean(np.abs(y[ix]-p[ix])))
        rows.append(rec)
    gm=pd.DataFrame(rows); out_dir.mkdir(parents=True,exist_ok=True)
    gm.to_csv(out_dir/f"{prefix}_group_metrics.csv",index=False)
    oof=pd.DataFrame({"y_true":y,"group":groups})
    for k,v in pred.items(): oof[k+"_prediction"]=v
    oof.to_csv(out_dir/f"{prefix}_outer_oof_predictions.csv",index=False)
    model_rows=[]
    for name,p in pred.items():
        model_rows.append({"model":name,"pooled_mae":float(mean_absolute_error(y,p)),
                           "macro_group_mae":float(gm[name+"_mae"].mean())})
    summary={"track":prefix,"n_rows":len(y),"n_groups":len(uniq),"models":model_rows,
             "hyperparameters":chosen,"paired_group_effects":{}}
    for name in ["P3_nested_Ridge", "P5_sequence_properties_group_weighted_Ridge",
                 "P5_sequence_properties_ElasticNet", "P4_feature_pair_nested_Ridge",
                 "P4_geometry_feature_pair_nested_Ridge", "P5_interface_only_retrospective",
                 "P5_combined_retrospective"]:
        benefit=gm["training_group_mean_mae"].to_numpy()-gm[name+"_mae"].to_numpy()
        summary["paired_group_effects"][name+"_vs_mean"]={"mean_mae_reduction":float(benefit.mean()),
          "group_bootstrap_ci95":_boot_ci(benefit),"exact_signflip_p_two_sided":_signflip_p(benefit),
          "groups_improved":int((benefit>0).sum()),"groups_total":len(benefit)}
    comparisons = [
        ("P5_sequence_properties_Ridge", "P3_nested_Ridge"),
        ("P5_combined_retrospective", "P5_sequence_properties_Ridge"),
        ("P5_interface_only_retrospective", "training_group_mean"),
        ("P4_feature_pair_nested_Ridge", "P3_nested_Ridge"),
    ]
    for challenger, reference in comparisons:
        benefit = gm[reference + "_mae"].to_numpy() - gm[challenger + "_mae"].to_numpy()
        summary["paired_group_effects"][challenger + "_vs_" + reference] = {
            "mean_mae_reduction": float(benefit.mean()),
            "group_bootstrap_ci95": _boot_ci(benefit),
            "exact_signflip_p_two_sided": _signflip_p(benefit),
            "groups_improved": int((benefit > 0).sum()),
            "groups_worsened": int((benefit < 0).sum()),
            "groups_total": len(benefit),
        }
    (out_dir/f"{prefix}_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("\n[",prefix,"]")
    print(pd.DataFrame(model_rows).to_string(index=False))
    print("P5 sequence properties vs nested P3:",summary["paired_group_effects"]["P5_sequence_properties_Ridge_vs_P3_nested_Ridge"])
    return summary


def run_rifpv(out_dir):
    rows=_read_rows(base.DEFAULT_PEPBI)
    seqs=sorted({r["peptide_sequence"] for r in rows})
    native=_native_scores(seqs)
    for r in rows:
        r["native_sequence_score"]=native[r["peptide_sequence"]]
        r.update(base.peptide_descriptors(r["peptide_sequence"]))
    y=np.asarray([r["experimental_dg_kcal_mol"] for r in rows],float)
    bind=np.asarray([r["binding_group"] for r in rows],str)
    pep=np.asarray([r["peptide_sequence"] for r in rows],str)
    seq_cols=["p5_mean_eisenberg_hydrophobicity","p5_mean_grantham_polarity",
              "p5_net_charge_pH7_4","p5_isoelectric_point"]
    p3=np.asarray([[r["native_sequence_score"]] for r in rows],float)
    seq=np.asarray([[r["native_sequence_score"]]+[r[c] for c in seq_cols] for r in rows],float)
    stcols=["ria_dg_separated","ria_dSASA_int","ria_nres_int","ria_hbonds_int","ria_packstat"]
    struct=np.asarray([[np.nan if r.get(c) is None else r[c] for c in stcols] for r in rows],float)
    p4=np.column_stack([p3, struct[:, 0]])
    p4_geometry=np.column_stack([p4, struct[:, 1], struct[:, 2]])
    combined=np.column_stack([seq,struct])
    # Binding-group holdout is the primary independent benchmark. Peptide holdout
    # is a separate stress test of transfer to unseen peptide sequences.
    summaries={}
    for label,groups in [("binding_group_holdout",bind),("unseen_peptide_holdout",pep)]:
        Xs={"p3":p3,"seq":seq,"p4":p4,"p4_geometry":p4_geometry,
            "struct":struct,"combined":combined}
        summaries[label]=_eval_reg_track(Xs,y,groups,label,out_dir)
    return summaries


def run_skempi_family(out_dir):
    matrix=base.reconstruct_skempi(base.DEFAULT_DB,out_dir/"matrix")
    y=matrix.target_outcome.to_numpy(float); groups=matrix.family_group_id.astype(str).to_numpy()
    X_full=matrix[[f"feat_{i}" for i in range(410)]].to_numpy(float)
    X_chem=matrix[[f"feat_{i}" for i in range(380,388)]].to_numpy(float)
    X_chem_loc=matrix[[f"feat_{i}" for i in range(380,388)]+[f"feat_{i}" for i in range(404,410)]].to_numpy(float)
    variants={
      "Ridge_full410_unweighted":(X_full,"ridge",False),
      "Ridge_full410_family_weighted":(X_full,"ridge",True),
      "Ridge_chem8_unweighted":(X_chem,"ridge",False),
      "Ridge_chem8_family_weighted":(X_chem,"ridge",True),
      "Ridge_chem8_location14_unweighted":(X_chem_loc,"ridge",False),
      "Ridge_chem8_location14_family_weighted":(X_chem_loc,"ridge",True),
      "ElasticNet_chem8_location14_unweighted":(X_chem_loc,"elasticnet",False),
      "ElasticNet_chem8_location14_family_weighted":(X_chem_loc,"elasticnet",True),
    }
    uniq=sorted(set(groups.tolist())); outer=LeaveOneGroupOut()
    predictions={name:np.full(len(y),np.nan) for name in variants}
    means=np.full(len(y),np.nan); selected={name:[] for name in variants}
    for fold,(tr,te) in enumerate(outer.split(X_full,y,groups),1):
        gtr=groups[tr]; means[te]=float(y[tr].mean())
        for name,(X,kind,weighted) in variants.items():
            alpha,l1=_tune_reg(X[tr],y[tr],gtr,kind,weighted)
            w=_sample_weights(gtr) if weighted else None
            predictions[name][te]=_fit_reg(X[tr],y[tr],X[te],alpha,kind,l1,w)
            selected[name].append({"outer_fold":fold,"heldout_if30_group":str(groups[te[0]]),"alpha":alpha,"l1_ratio":l1})
        print(f"[P5-B-V2] outer family {fold}/{len(uniq)} held out {groups[te[0]]}; n={len(te)}")
    out_dir.mkdir(parents=True,exist_ok=True)
    oof=pd.DataFrame({"cycle_uid":matrix.cycle_uid,"if30_group":groups,"y_true":y,"training_fold_mean":means})
    for k,v in predictions.items():oof[k+"_prediction"]=v
    oof.to_csv(out_dir/"skempi_v2_outer_oof.csv",index=False)
    group_rows=[]
    for g in uniq:
        ix=groups==g; rec={"if30_group":g,"n_cycles":int(ix.sum()),"training_fold_mean_mae":float(np.mean(np.abs(y[ix]-means[ix])))}
        for k,v in predictions.items():rec[k+"_mae"]=float(np.mean(np.abs(y[ix]-v[ix])))
        group_rows.append(rec)
    gm=pd.DataFrame(group_rows);gm.to_csv(out_dir/"skempi_v2_group_metrics.csv",index=False)
    models=[]
    for k,v in predictions.items():
        models.append({"model":k,"pooled_mae":float(mean_absolute_error(y,v)),"macro_family_mae":float(gm[k+"_mae"].mean()),"worst_family_mae":float(gm[k+"_mae"].max())})
    effects={}
    for k in predictions:
        d=gm["training_fold_mean_mae"].to_numpy()-gm[k+"_mae"].to_numpy()
        effects[k+"_vs_fold_mean"]={"macro_mae_reduction":float(d.mean()),"group_bootstrap_ci95":_boot_ci(d),"groups_improved":int((d>0).sum()),"groups_total":len(d)}
    summary={"track":"SKEMPI broad 242-cycle family-held-out feature-reduction experiment","n_cycles":len(y),"n_if30_groups":len(uniq),"models":models,"paired_effects":effects,"selected_hyperparameters":selected,"interpretation":"Exploratory feature-representation and family-weighting comparison. Does not prove transfer to HERV-K Env or candidate activity."}
    (out_dir/"skempi_v2_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("\n[P5-B-V2 RESULTS]");print(pd.DataFrame(models).to_string(index=False))
    return summary


def _class_sample_weights(groups,y):
    return _sample_weights(groups,y,balance_class=True)


def _fit_logit(Xtr,ytr,Xte,C,groups_tr,weighted=False):
    imp=SimpleImputer(strategy="median",keep_empty_features=True)
    A=imp.fit_transform(np.asarray(Xtr,float)); B=imp.transform(np.asarray(Xte,float))
    scaler=StandardScaler(); scaler.fit(A); A=scaler.transform(A); B=scaler.transform(B)
    clf=LogisticRegression(C=float(C),class_weight=(None if weighted else "balanced"),solver="liblinear",max_iter=20000,random_state=20261109)
    w=_class_sample_weights(groups_tr,ytr) if weighted else None
    clf.fit(A,ytr,sample_weight=w)
    return clf.predict_proba(B)[:,1]


def _macro_ap(y,p,g):
    vals=[]
    for group in sorted(set(g.tolist())):
        ix=g==group
        if len(np.unique(y[ix]))==2: vals.append(float(average_precision_score(y[ix],p[ix])))
    return float(np.mean(vals)) if vals else float("nan")


def _tune_logit(X,y,g,weighted=False):
    uniq=np.unique(g); splitter=GroupKFold(n_splits=min(3,len(uniq)))
    best=None
    for C in [.001,.01,.1,1.,10.,100.]:
        oof=np.full(len(y),np.nan)
        for tr,dev in splitter.split(X,y,g):
            if len(np.unique(y[tr]))<2: continue
            oof[dev]=_fit_logit(X[tr],y[tr],X[dev],C,g[tr],weighted)
        valid=np.isfinite(oof)
        score=_macro_ap(y[valid],oof[valid],g[valid]) if valid.any() else -1
        key=(score,-C)
        if best is None or key>best[0]: best=(key,C)
    return float(best[1] if best else 1.0)


def run_hotspot(out_dir):
    from sklearn.metrics import average_precision_score, roc_auc_score
    df=base.extract_single_mutation_effects(base.DEFAULT_DB)
    X_sub,X_loc,X_inter,y_cont,groups=base.hotspot_feature_matrix(df)
    y=(y_cont>=1.0).astype(int); groups=np.asarray(groups).astype(str)
    chem=X_sub[:,380:388]
    variants={
      "Substitution_full":X_sub,
      "Chemical_delta_8":chem,
      "Chemical_delta_plus_location":np.column_stack([chem,X_loc]),
      "Chemical_location_interactions":np.column_stack([chem,X_loc,X_inter]),
      "Full_substitution_location_interactions":np.column_stack([X_sub,X_loc,X_inter]),
    }
    pred={k:np.full(len(y),np.nan) for k in variants}
    weighted_pred=np.full(len(y),np.nan); alphas={k:[] for k in variants}; weighted_c=[]
    uniq=sorted(set(groups.tolist()))
    for fold,held in enumerate(uniq,1):
        te=np.flatnonzero(groups==held); tr=np.flatnonzero(groups!=held); gtr=groups[tr]
        for name,X in variants.items():
            C=_tune_logit(X[tr],y[tr],gtr,False); alphas[name].append(C)
            pred[name][te]=_fit_logit(X[tr],y[tr],X[te],C,gtr,False)
        Cw=_tune_logit(variants["Chemical_location_interactions"][tr],y[tr],gtr,True)
        weighted_c.append(Cw)
        weighted_pred[te]=_fit_logit(variants["Chemical_location_interactions"][tr],y[tr],
                                      variants["Chemical_location_interactions"][te],Cw,gtr,True)
        print(f"[P5-HOTSPOT-V2] outer group {fold}/{len(uniq)} {held}, n={len(te)}")
    pred["Family_balanced_chemical_location_interactions"]=weighted_pred
    out_dir.mkdir(parents=True,exist_ok=True)
    out=df[["raw_id","complex_id","mutation","location","if30_group","ddG_mutation_kcal_mol"]].copy()
    out["high_impact_proxy"] = y
    for name,p in pred.items(): out[name+"_probability"]=p
    out.to_csv(out_dir/"hotspot_v2_outer_oof.csv",index=False)
    group_rows=[]
    for g in uniq:
        ix=groups==g; rec={"if30_group":g,"n":int(ix.sum()),"positive_n":int(y[ix].sum())}
        for name,p in pred.items():
            rec[name+"_ap"] = float(average_precision_score(y[ix],p[ix])) if len(np.unique(y[ix]))==2 else np.nan
            rec[name+"_roc_auc"] = float(roc_auc_score(y[ix],p[ix])) if len(np.unique(y[ix]))==2 else np.nan
        group_rows.append(rec)
    gm=pd.DataFrame(group_rows); gm.to_csv(out_dir/"hotspot_v2_group_metrics.csv",index=False)
    # Primary feature-increment comparison: chemistry-only versus chemistry plus location.
    # The full 410-D substitution model is retained as a secondary historical reference.
    primary_baseline_name = "Chemical_delta_8"
    eligible=gm[gm[primary_baseline_name+"_ap"].notna()].copy()
    baseline=eligible[primary_baseline_name+"_ap"].to_numpy(float)
    ci_results={}
    for name in pred:
        vals=eligible[name+"_ap"].to_numpy(float)
        delta=vals-baseline
        ci_results[name]={"macro_ap":float(vals.mean()),"primary_baseline_name":primary_baseline_name,
                          "primary_baseline_macro_ap":float(baseline.mean()),
                          "macro_ap_difference_vs_chemistry_only":float(delta.mean()),
                          "group_bootstrap_ci95":_boot_ci(delta),
                          "groups_improved":int((delta>0).sum()),"groups_worsened":int((delta<0).sum()),
                          "n_eligible_groups":len(delta),"exact_signflip_p_two_sided":_signflip_p(delta)}
    full_baseline = gm.loc[eligible.index, "Substitution_full_ap"].to_numpy(float)
    summary={"track":"SKEMPI family-held-out high-impact mutation proxy classification",
             "n_records":len(df),"n_groups":len(uniq),"n_groups_with_both_classes":len(eligible),
             "positive_definition":"ddG >= 1.0 kcal/mol; operational mutation-impact proxy only",
             "primary_comparison":"Chemical_delta_8 versus Chemical_delta_8 + location/context features",
             "secondary_full410_reference_macro_ap":float(np.nanmean(full_baseline)),
             "models":ci_results,"selected_C":alphas,"family_balanced_C":weighted_c,
             "warning":"Mutation-impact classification is a benchmark proxy. It does not establish HERV-K Env Arg203/Arg205 hotspot validity or candidate peptide activity."}
    (out_dir/"hotspot_v2_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("\n[P5-HOTSPOT-V2 SUMMARY]")
    print(json.dumps(summary,indent=2))
    return summary


def create_activity_manifest(out_dir):
    """Initialize the append-only, normalized independent candidate registry."""
    from prototype4.phase5_candidate_registry import initialize_registry
    registry_dir = ROOT / "prototype4/results/phase5/candidate_validation"
    initialize_registry(registry_dir)
    print(f"[ACTIVITY] Canonical registry initialized: {registry_dir}")
    print("[ACTIVITY] Predictions and later measurements are stored separately; no activity is inferred.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track",choices=["accuracy","family","hotspot","activity-template","all"],default="all")
    ap.add_argument("--out",type=Path,default=OUT)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.track in {"accuracy","all"}: run_rifpv(args.out/"rifpv_v2")
    if args.track in {"family","all"}: run_skempi_family(args.out/"family_v2")
    if args.track in {"hotspot","all"}: run_hotspot(args.out/"hotspot_v2")
    if args.track in {"activity-template","all"}: create_activity_manifest(args.out/"candidate_validation")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
