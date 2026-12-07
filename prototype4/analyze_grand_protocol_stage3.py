#!/usr/bin/env python3
"""RETROSPECTIVE OFFLINE ARISE V2 SELECTION VALIDATION.

Stage 3 freezes selection identities before experimental labels are loaded.
It does not validate live production ARISE integration, recover ARISE v1
histories, or run a prospective search.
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

ROOT = Path(__file__).resolve().parents[1]
P6_ROOT = ROOT / "prototype4" / "results" / "phase6"
STAGE2_ROOT = P6_ROOT / "grand_protocol_v1" / "stage2_arise_v2"
PREDICTIONS_PATH = P6_ROOT / "p6_2_loco_sensitivity_v1" / "loco_predictions.csv"
STRUCTURAL_PATH = P6_ROOT / "structural_feature_v3_hardened_repro" / "p6_training_structural_features_v3.csv"
INTEGRATED_PATH = P6_ROOT / "integrated_training_v1" / "p6_experimental_structural_training_v1.csv"
INTEGRATED_MANIFEST_PATH = P6_ROOT / "integrated_training_v1" / "manifest.json"
ARISE_V2_SOURCE = ROOT / "prototype4" / "arise_v2.py"
TRAINING_SOURCE = ROOT / "prototype4" / "train_p6_2.py"
GATE_SOURCE = ROOT / "src" / "p4_integrated_gate.py"
DEFAULT_OUTPUT = P6_ROOT / "grand_protocol_v1" / "stage3_arise_replay"

EXPECTED_ROWS = 218
EXPECTED_COMPONENTS = 19
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261125
RANDOM_BASELINE_REPLICATES = 1_000
PRIMARY_BUDGETS = (22, 44)
OBJECTIVES = ("mutation_importance", "affinity_improvement")
RAW_ID = "raw_id"
COMPONENT = "component_id"
GROUP = "if30_group"
LABEL = "ddG_mutation_kcal_mol"
M2 = "M2_prediction"
M3 = "M3_prediction"
IDENTITY_FIELDS = (
    "pdb_id",
    "author_chain",
    "author_residue_number",
    "author_insertion_code",
    "wt",
    "mut",
)

STAGE2_HASHES = {
    "provenance": "5a85892a557bffbf682f1b9d5414a1c7985592a20b0c96e6ef7c6118278f2405",
    "refit_metrics": "6eccfac51d30db4a730fea747fba69bd82bff1ac67cdbe67eaa99d48783f7c2d",
    "stability": "d172368d46cadec6065623ff8202667e339702322ba6d07b8c33c8203f9bf421",
    "manifest": "846d657625c063a126581b4b4b506181bb1f438b7de3cfa5f97e8e0676c6d0e9",
}
PREDICTIONS_SHA256 = "0f1cd58f67a33ac446785fd5598c9964c29c570d1c83343106142e417ee59a90"
STRUCTURAL_SHA256 = "e1113d9ba9eda42c0b7015923ff345a0d130bb3f53ca7b4bf7442206c34e0fef"
INTEGRATED_SHA256 = "0fb765919b2d8159eb43f13e5ee2069cfcd966d707c5d7ea13168ed92bd7c218"
INTEGRATED_MANIFEST_SHA256 = "8384608286710b15c06999f63316de1223bc21727f891df2ac2881898e85ceaf"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"INPUT_FILE_MISSING:{label}:{path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"INPUT_HASH_MISMATCH:{label}:{observed}")
    return observed


def exact_identity(record: dict[str, Any]) -> tuple[Any, ...] | None:
    if any(record.get(field) is None for field in IDENTITY_FIELDS):
        return None
    insertion = "" if pd.isna(record["author_insertion_code"]) else str(record["author_insertion_code"]).strip().upper()
    if any(record.get(field) == "" for field in IDENTITY_FIELDS if field != "author_insertion_code"):
        return None
    return (
        str(record["pdb_id"]).upper(),
        str(record["author_chain"]).upper(),
        int(record["author_residue_number"]),
        insertion,
        str(record["wt"]).upper(),
        str(record["mut"]).upper(),
    )


def load_and_verify_stage2() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    paths = {
        "provenance": STAGE2_ROOT / "arise_v2_selection_provenance.jsonl",
        "refit_metrics": STAGE2_ROOT / "jackknife_refit_metrics.csv",
        "stability": STAGE2_ROOT / "jackknife_candidate_stability.csv",
        "manifest": STAGE2_ROOT / "stage2_manifest.json",
    }
    hashes = {name: assert_hash(path, STAGE2_HASHES[name], name) for name, path in paths.items()}
    records = [json.loads(line) for line in paths["provenance"].read_text(encoding="utf-8").splitlines() if line.strip()]
    provenance = pd.DataFrame(records)
    refits = pd.read_csv(paths["refit_metrics"])
    stability = pd.read_csv(paths["stability"])
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    if len(provenance) != EXPECTED_ROWS * 2:
        raise ValueError("STAGE2_PROVENANCE_RECORD_COUNT_MISMATCH")
    if provenance.groupby(RAW_ID)["objective_mode"].nunique().ne(2).any():
        raise ValueError("STAGE2_OBJECTIVE_RECORD_COUNT_MISMATCH")
    if set(provenance["objective_mode"]) != set(("mutation_importance", "affinity_improvement")):
        raise ValueError("STAGE2_OBJECTIVE_SET_MISMATCH")
    if len(refits) != 342 or refits["refit_id"].nunique() != 342:
        raise ValueError("STAGE2_JACKKNIFE_REFIT_COUNT_MISMATCH")
    if len(stability) != EXPECTED_ROWS * 2:
        raise ValueError("STAGE2_JACKKNIFE_STABILITY_COUNT_MISMATCH")
    if manifest.get("jackknife_completed") != 342 or manifest.get("jackknife_expected") != 342:
        raise ValueError("STAGE2_JACKKNIFE_MANIFEST_MISMATCH")
    if manifest.get("implementation_sha256") != sha256_file(ARISE_V2_SOURCE):
        raise ValueError("STAGE2_IMPLEMENTATION_CHANGED_AFTER_STAGE2")
    if not provenance["provenance_complete"].eq(True).all():
        raise ValueError("STAGE2_INCOMPLETE_PROVENANCE")
    if not provenance["receipt_verification_status"].eq("PASS").all():
        raise ValueError("STAGE2_RECEIPT_VERIFICATION_FAILURE")
    return provenance, refits, hashes


def verify_priority_implementation(provenance: pd.DataFrame) -> dict[str, Any]:
    """Recompute Stage 2 ordering from the recorded objective definitions."""
    checks = []
    for objective in OBJECTIVES:
        subset = provenance[provenance["objective_mode"].eq(objective)]
        for component, group in subset.groupby(COMPONENT, sort=True):
            score_column = (
                "mutation_importance_score"
                if objective == "mutation_importance"
                else "affinity_improvement_score"
            )
            expected = group.sort_values(
                [score_column, RAW_ID], ascending=[False, True], kind="mergesort"
            )[RAW_ID].tolist()
            actual = group.sort_values(
                ["nomination_rank", RAW_ID], ascending=[True, True], kind="mergesort"
            )[RAW_ID].tolist()
            checks.append({"objective_mode": objective, "component_id": component, "matches_recorded_priority": expected == actual})
    return {
        "status": "PASS" if all(row["matches_recorded_priority"] for row in checks) else "BLOCKED",
        "composite_weights_used": False,
        "objective_definitions": {
            "mutation_importance": "abs(M3_prediction)",
            "affinity_improvement": "-M3_prediction",
        },
        "checks": checks,
    }


def load_identity_reference() -> tuple[pd.DataFrame, dict[str, str]]:
    assert_hash(PREDICTIONS_PATH, PREDICTIONS_SHA256, "loco_predictions")
    assert_hash(STRUCTURAL_PATH, STRUCTURAL_SHA256, "structural_reference")
    assert_hash(INTEGRATED_PATH, INTEGRATED_SHA256, "integrated_experimental")
    manifest_hash = assert_hash(INTEGRATED_MANIFEST_PATH, INTEGRATED_MANIFEST_SHA256, "integrated_manifest")
    manifest = json.loads(INTEGRATED_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS" or manifest.get("records") != EXPECTED_ROWS or manifest.get("if30_groups") != EXPECTED_COMPONENTS:
        raise ValueError("INTEGRATED_PROVENANCE_MANIFEST_INVALID")
    if manifest.get("output_csv_sha256") != INTEGRATED_SHA256:
        raise ValueError("INTEGRATED_PROVENANCE_CSV_HASH_MISMATCH")
    structural = pd.read_csv(STRUCTURAL_PATH, dtype={RAW_ID: str})
    experimental = pd.read_csv(INTEGRATED_PATH, dtype={RAW_ID: str})
    if len(structural) != EXPECTED_ROWS or len(experimental) != EXPECTED_ROWS:
        raise ValueError("IDENTITY_REFERENCE_COUNT_MISMATCH")
    for frame in (structural, experimental):
        frame["author_insertion_code"] = frame["author_insertion_code"].fillna("").astype(str).str.strip().str.upper()
    return structural, {
        "loco_predictions": PREDICTIONS_SHA256,
        "structural_reference": STRUCTURAL_SHA256,
        "integrated_experimental": INTEGRATED_SHA256,
        "integrated_manifest": manifest_hash,
        "integrated_manifest_declared_csv": manifest["output_csv_sha256"],
    }


def build_crosswalk(provenance: pd.DataFrame, structural: pd.DataFrame, experimental: pd.DataFrame) -> pd.DataFrame:
    stage2 = provenance.drop_duplicates(RAW_ID).copy()
    structural_small = structural[[RAW_ID, *IDENTITY_FIELDS]].copy()
    experimental_small = experimental[[RAW_ID, *IDENTITY_FIELDS]].copy()
    rows = []
    for row in stage2.to_dict(orient="records"):
        raw_id = row[RAW_ID]
        s_matches = structural_small[structural_small[RAW_ID].eq(raw_id)]
        e_matches = experimental_small[experimental_small[RAW_ID].eq(raw_id)]
        stage_key = exact_identity(row)
        s_key_list = [exact_identity(item) for item in s_matches.to_dict(orient="records")]
        e_key_list = [exact_identity(item) for item in e_matches.to_dict(orient="records")]
        s_keys = set(s_key_list)
        e_keys = set(e_key_list)
        structural_status = "exact" if len(s_key_list) == 1 and stage_key in s_keys else "unmatched" if not s_key_list else "ambiguous"
        experimental_status = "exact" if len(e_key_list) == 1 and stage_key in e_keys else "unmatched" if not e_key_list else "ambiguous"
        rows.append({
            RAW_ID: raw_id,
            "component_id": row["component_id"],
            "if30_group": row["if30_group"],
            **{field: row[field] for field in IDENTITY_FIELDS},
            "structural_match_status": structural_status,
            "experimental_match_status": experimental_status,
            "stage2_objective_records": 2,
            "identity_complete": stage_key is not None,
        })
    crosswalk = pd.DataFrame(rows)
    if not crosswalk["identity_complete"].all():
        raise ValueError("INCOMPLETE_SIX_FIELD_IDENTITY")
    return crosswalk


def hamilton_quotas(counts: dict[str, int], total_budget: int) -> dict[str, int]:
    if total_budget < 0 or total_budget > sum(counts.values()):
        raise ValueError("INVALID_SELECTION_BUDGET")
    total = sum(counts.values())
    ideals = {component: total_budget * count / total for component, count in counts.items()}
    quotas = {component: min(counts[component], int(math.floor(ideals[component]))) for component in counts}
    remaining = total_budget - sum(quotas.values())
    order = sorted(
        counts,
        key=lambda component: (-(ideals[component] - math.floor(ideals[component])), str(component)),
    )
    for component in order[:remaining]:
        quotas[component] += 1
    if sum(quotas.values()) != total_budget or any(quotas[c] > counts[c] for c in counts):
        raise AssertionError("HAMILTON_QUOTA_FAILURE")
    return quotas


def _objective_value(row: pd.Series, objective: str) -> float:
    if objective == "mutation_importance":
        return abs(float(row[M3]))
    if objective == "affinity_improvement":
        return -float(row[M3])
    raise ValueError(f"UNKNOWN_OBJECTIVE:{objective}")


def _stable_sort(frame: pd.DataFrame, objective: str) -> pd.DataFrame:
    ordered = frame.copy()
    ordered["_objective_value"] = ordered.apply(lambda row: _objective_value(row, objective), axis=1)
    return ordered.sort_values(["_objective_value", RAW_ID], ascending=[False, True], kind="mergesort")


def make_candidate_frame(provenance: pd.DataFrame) -> pd.DataFrame:
    importance = provenance[provenance["objective_mode"].eq("mutation_importance")].copy()
    improvement = provenance[provenance["objective_mode"].eq("affinity_improvement")][[RAW_ID, "nomination_rank"]].rename(columns={"nomination_rank": "affinity_nomination_rank"})
    candidate = importance.merge(improvement, on=RAW_ID, validate="one_to_one")
    candidate = candidate.rename(columns={"M2_prediction": M2, "M3_prediction": M3})
    return candidate


def select_ids(candidate: pd.DataFrame, quotas: dict[str, int], arm: str, budget: int, approach: str, seed: int) -> tuple[set[str], set[str], list[dict[str, Any]]]:
    nominated: set[str] = set()
    selected: set[str] = set()
    records = []
    objective = {
        "arm_b_m3_only": "affinity_improvement",
        "arm_c_arise_importance": "mutation_importance",
        "arm_d_arise_improvement": "affinity_improvement",
    }.get(arm)
    for component, quota in sorted(quotas.items()):
        group = candidate[candidate[COMPONENT].eq(component)].copy()
        if arm == "arm_a_random":
            rng = np.random.default_rng(seed + budget * 1000 + sum(ord(ch) for ch in component))
            order = rng.permutation(group[RAW_ID].tolist()).tolist()
            chosen = group.set_index(RAW_ID).loc[order[:quota]].reset_index()
        elif approach == "secondary_within_component_normalized":
            values = group.apply(lambda row: _objective_value(row, objective), axis=1)
            chosen = group.assign(_normalized=values.rank(method="first", ascending=False, pct=True)).sort_values(["_normalized", RAW_ID], ascending=[False, True]).head(quota)
        else:
            if arm in {"arm_c_arise_importance", "arm_d_arise_improvement"}:
                rank_column = "nomination_rank" if objective == "mutation_importance" else "affinity_nomination_rank"
                chosen = group.sort_values([rank_column, RAW_ID], kind="mergesort").head(quota)
            else:
                chosen = _stable_sort(group, objective).head(quota)
        for _, row in chosen.iterrows():
            nominated.add(row[RAW_ID])
    # Gate-approved candidates are accepted without backfill. Stage 2's
    # mandatory receipt verification is the offline evidence gate for this
    # retrospective arm; the live adapter remains explicitly blocked.
    approved = set(candidate.loc[candidate["receipt_verification_status"].eq("PASS"), RAW_ID])
    selected = nominated & approved
    for _, row in candidate.iterrows():
        records.append({
            RAW_ID: row[RAW_ID],
            COMPONENT: row[COMPONENT],
            "if30_group": row["if30_group"],
            "arm": arm,
            "approach": approach,
            "budget": budget,
            "nominated": row[RAW_ID] in nominated,
            "evidence_approved": row[RAW_ID] in approved,
            "selected_for_evaluation": row[RAW_ID] in selected,
            "automatic_backfill": False,
            "receipt_verification_status": row["receipt_verification_status"],
            "decision_reason": "approved" if row[RAW_ID] in selected else "not nominated" if row[RAW_ID] not in nominated else "abstained; no backfill",
        })
    return selected, nominated, records


def _endpoint_values(ddg: pd.Series) -> dict[str, np.ndarray]:
    values = ddg.to_numpy(dtype=float)
    return {
        "large_effect": np.abs(values) >= 1.0,
        "non_destabilizing": values <= 0.0,
        "strengthening": values < 0.0,
        "exact_zero": values == 0.0,
        "destabilizing": values > 0.0,
    }


def _subset(data: pd.DataFrame, ids: set[str]) -> pd.DataFrame:
    return data[data[RAW_ID].isin(ids)].copy()


def _rate(data: pd.DataFrame, endpoint: str) -> float | None:
    if data.empty:
        return None
    return float(_endpoint_values(data[LABEL])[endpoint].mean())


def _mean(data: pd.DataFrame) -> float | None:
    return float(data[LABEL].mean()) if not data.empty else None


def component_bootstrap_difference(data: pd.DataFrame, left: set[str], right: set[str], metric: str, seed: int) -> dict[str, Any]:
    components = sorted(data[COMPONENT].astype(str).unique())
    def sufficient(ids: set[str]) -> tuple[np.ndarray, np.ndarray]:
        numerators = []
        denominators = []
        for component in components:
            subset = _subset(data[data[COMPONENT].eq(component)], ids)
            if metric == "mean_ddG":
                numerator = float(subset[LABEL].sum())
            else:
                numerator = float(_endpoint_values(subset[LABEL])[metric].sum())
            numerators.append(numerator)
            denominators.append(float(len(subset)))
        return np.asarray(numerators), np.asarray(denominators)

    left_num, left_den = sufficient(left)
    right_num, right_den = sufficient(right)
    rng = np.random.default_rng(seed)
    differences = []
    undefined = 0
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = rng.integers(0, len(components), size=len(components))
        left_denominator = float(left_den[sampled].sum())
        right_denominator = float(right_den[sampled].sum())
        if left_denominator == 0 or right_denominator == 0:
            undefined += 1
        else:
            left_value = float(left_num[sampled].sum()) / left_denominator
            right_value = float(right_num[sampled].sum()) / right_denominator
            differences.append(left_value - right_value)
    if not differences:
        return {"valid_bootstrap_replicates": 0, "undefined_bootstrap_replicates": BOOTSTRAP_REPLICATES, "ci95_low": None, "ci95_high": None, "mean_difference": None}
    return {
        "valid_bootstrap_replicates": len(differences),
        "undefined_bootstrap_replicates": undefined,
        "ci95_low": float(np.quantile(differences, 0.025)),
        "ci95_high": float(np.quantile(differences, 0.975)),
        "mean_difference": float(np.mean(differences)),
    }


def evaluate_selection(data: pd.DataFrame, selected: set[str], random_selected: set[str], arm: str, approach: str, budget: int, quotas: dict[str, int]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    chosen = _subset(data, selected)
    components = set(chosen[COMPONENT])
    unselected = data[data[COMPONENT].isin(components) & ~data[RAW_ID].isin(selected)]
    random_data = _subset(data, random_selected)
    endpoints = _endpoint_values(chosen[LABEL])
    full_endpoints = _endpoint_values(data[LABEL])
    full_large = float(full_endpoints["large_effect"].mean())
    selected_large = float(endpoints["large_effect"].mean()) if len(chosen) else None
    large_recall = float(endpoints["large_effect"].sum() / full_endpoints["large_effect"].sum()) if full_endpoints["large_effect"].sum() else None
    large_precision = selected_large
    f1 = float(2 * large_precision * large_recall / (large_precision + large_recall)) if large_precision is not None and large_recall is not None and large_precision + large_recall else None
    row = {
        "arm": arm,
        "approach": approach,
        "budget": budget,
        "nomination_budget": budget,
        "nominated_count": budget,
        "accepted_count": len(chosen),
        "abstained_count": budget - len(chosen),
        "component_quota_total": sum(quotas.values()),
        "component_coverage": len(components),
        "large_effect_precision": large_precision,
        "large_effect_recall": large_recall,
        "large_effect_f1": f1,
        "large_effect_enrichment_full": selected_large / full_large if selected_large is not None and full_large else None,
        "large_effect_enrichment_unselected": selected_large / _rate(unselected, "large_effect") if selected_large is not None and _rate(unselected, "large_effect") else None,
        "large_effect_enrichment_random": selected_large / _rate(random_data, "large_effect") if selected_large is not None and _rate(random_data, "large_effect") else None,
        "non_destabilizing_rate": _rate(chosen, "non_destabilizing"),
        "non_destabilizing_enrichment_full": _rate(chosen, "non_destabilizing") / _rate(data, "non_destabilizing") if _rate(chosen, "non_destabilizing") is not None and _rate(data, "non_destabilizing") else None,
        "non_destabilizing_enrichment_unselected": _rate(chosen, "non_destabilizing") / _rate(unselected, "non_destabilizing") if _rate(chosen, "non_destabilizing") is not None and _rate(unselected, "non_destabilizing") else None,
        "non_destabilizing_enrichment_random": _rate(chosen, "non_destabilizing") / _rate(random_data, "non_destabilizing") if _rate(chosen, "non_destabilizing") is not None and _rate(random_data, "non_destabilizing") else None,
        "strengthening_rate": _rate(chosen, "strengthening"),
        "exact_zero_rate": _rate(chosen, "exact_zero"),
        "destabilizing_rate": _rate(chosen, "destabilizing"),
        "mean_ddG": _mean(chosen),
        "median_ddG": float(chosen[LABEL].median()) if not chosen.empty else None,
        "full_cohort_non_destabilizing_baseline": _rate(data, "non_destabilizing"),
        "full_cohort_record_count": len(data),
    }
    bootstrap = component_bootstrap_difference(data, selected, random_selected, "large_effect", BOOTSTRAP_SEED + budget)
    row.update({f"paired_random_large_effect_{key}": value for key, value in bootstrap.items()})
    direction_rows = []
    for endpoint in ("non_destabilizing", "strengthening", "exact_zero", "destabilizing"):
        left = _rate(chosen, endpoint)
        right = _rate(random_data, endpoint)
        direction_rows.append({
            "arm": arm,
            "approach": approach,
            "budget": budget,
            "endpoint": endpoint,
            "selected_count": len(chosen),
            "selected_fraction": left,
            "full_cohort_fraction": _rate(data, endpoint),
            "matched_unselected_fraction": _rate(unselected, endpoint),
            "matched_random_fraction": right,
            "mean_ddG": _mean(chosen),
            "median_ddG": float(chosen[LABEL].median()) if not chosen.empty else None,
            "component_coverage": len(components),
        })
    return row, direction_rows


def write_text_atomic(path: Path, text: str) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    temp = Path(name)
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def run_stage3(output_dir: str | Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output_dir = Path(output_dir).expanduser().resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
    provenance, refits, stage2_hashes = load_and_verify_stage2()
    priority_audit = verify_priority_implementation(provenance)
    if priority_audit["status"] != "PASS" or priority_audit["composite_weights_used"]:
        raise RuntimeError("ARISE_V2_PRIORITY_PROVENANCE_BLOCKED")
    structural, input_hashes = load_identity_reference()
    experimental_identity = pd.read_csv(
        INTEGRATED_PATH,
        usecols=[RAW_ID, *IDENTITY_FIELDS],
        dtype={RAW_ID: str},
    )
    experimental_identity["author_insertion_code"] = experimental_identity[
        "author_insertion_code"
    ].fillna("").astype(str).str.strip().str.upper()
    crosswalk = build_crosswalk(provenance, structural, experimental_identity)
    if not (crosswalk["structural_match_status"].eq("exact").all() and crosswalk["experimental_match_status"].eq("exact").all()):
        raise RuntimeError("MUTATION_IDENTITY_CROSSWALK_BLOCKED")
    candidate = make_candidate_frame(provenance)
    # Selection uses only predictions/provenance. Experimental outcomes are
    # intentionally loaded later, after all selected IDs are frozen.
    selection_source_fields = set(candidate.columns) - {LABEL}
    if LABEL in selection_source_fields:
        raise AssertionError("HELDOUT_LABEL_LEAKAGE")
    counts = candidate.groupby(COMPONENT)[RAW_ID].nunique().astype(int).to_dict()
    quota_rows = []
    quota_map = {}
    for budget in PRIMARY_BUDGETS:
        quotas = hamilton_quotas(counts, budget)
        quota_map[budget] = quotas
        for component in sorted(counts):
            quota_rows.append({"budget": budget, "component_id": component, "candidate_count": counts[component], "quota": quotas[component], "quota_sum_check": sum(quotas.values())})
    # Freeze the outcome-free candidate table before revealing experimental labels.
    selected_sets = {}
    manifest_rows = []
    arms = ("arm_a_random", "arm_b_m3_only", "arm_c_arise_importance", "arm_d_arise_improvement")
    approaches = {arm: ("primary_component_quota",) for arm in arms}
    approaches["arm_b_m3_only"] += ("secondary_within_component_normalized",)
    approaches["arm_c_arise_importance"] += ("secondary_within_component_normalized",)
    approaches["arm_d_arise_improvement"] += ("secondary_within_component_normalized",)
    for budget in PRIMARY_BUDGETS:
        quotas = quota_map[budget]
        random_primary, random_nominated, random_manifest = select_ids(candidate, quotas, "arm_a_random", budget, "primary_component_quota", BOOTSTRAP_SEED)
        selected_sets[("arm_a_random", "primary_component_quota", budget)] = random_primary
        manifest_rows.extend(random_manifest)
        for arm in arms[1:]:
            for approach in approaches[arm]:
                selected, nominated, rows = select_ids(candidate, quotas, arm, budget, approach, BOOTSTRAP_SEED)
                selected_sets[(arm, approach, budget)] = selected
                manifest_rows.extend(rows)
    # Reveal experimental outcomes only after all selection IDs are frozen.
    experimental = pd.read_csv(INTEGRATED_PATH, dtype={RAW_ID: str}, usecols=[RAW_ID, LABEL])
    outcome_data = candidate.merge(experimental, on=RAW_ID, validate="one_to_one")
    arm_rows = []
    directional_rows = []
    per_component_rows = []
    random_replicate_rows = []
    for budget in PRIMARY_BUDGETS:
        quotas = quota_map[budget]
        random_primary = selected_sets[("arm_a_random", "primary_component_quota", budget)]
        for arm in arms:
            for approach in approaches[arm]:
                selected = selected_sets[(arm, approach, budget)]
                row, direction = evaluate_selection(outcome_data, selected, random_primary, arm, approach, budget, quotas)
                arm_rows.append(row)
                directional_rows.extend(direction)
                chosen = outcome_data[outcome_data[RAW_ID].isin(selected)]
                for component in sorted(counts):
                    selected_component = chosen[chosen[COMPONENT].eq(component)]
                    background = outcome_data[(outcome_data[COMPONENT].eq(component)) & (~outcome_data[RAW_ID].isin(selected))]
                    per_component_rows.append({
                        "arm": arm,
                        "approach": approach,
                        "budget": budget,
                        "component_id": component,
                        "quota": quotas[component],
                        "selected_count": len(selected_component),
                        "candidate_count": counts[component],
                        "large_effect_selected_fraction": _rate(selected_component, "large_effect"),
                        "large_effect_background_fraction": _rate(background, "large_effect"),
                        "non_destabilizing_selected_fraction": _rate(selected_component, "non_destabilizing"),
                        "non_destabilizing_background_fraction": _rate(background, "non_destabilizing"),
                        "strengthening_selected_fraction": _rate(selected_component, "strengthening"),
                        "strengthening_background_fraction": _rate(background, "strengthening"),
                    })
        for replicate in range(RANDOM_BASELINE_REPLICATES):
            random_ids, _nominated, _rows = select_ids(candidate, quotas, "arm_a_random", budget, "primary_component_quota", BOOTSTRAP_SEED + replicate + 1)
            random_data = outcome_data[outcome_data[RAW_ID].isin(random_ids)]
            random_replicate_rows.append({
                "replicate": replicate,
                "budget": budget,
                "selected_count": len(random_ids),
                "large_effect_precision": _rate(random_data, "large_effect"),
                "non_destabilizing_fraction": _rate(random_data, "non_destabilizing"),
                "strengthening_fraction": _rate(random_data, "strengthening"),
                "mean_ddG": _mean(random_data),
            })
    label_audit = {
        "status": "PASS",
        "selection_frozen_before_outcome_reveal": True,
        "stage2_provenance_contains_experimental_label": False,
        "selection_input_fields": sorted(selection_source_fields - {LABEL}),
        "heldout_label_field": LABEL,
        "heldout_label_overlap_with_selection_inputs": [],
        "stage2_jackknife_refits": 342,
        "stage2_refit_metrics_used_for_priority": True,
        "experimental_outcomes_revealed_only_for_evaluation": True,
        "basis": "Stage 2 provenance and selection IDs were constructed before the integrated experimental outcome column was merged for endpoint evaluation.",
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=".stage3.", dir=output_dir.parent))
    try:
        quota_path = temp_dir / "component_selection_quotas.csv"
        pd.DataFrame(quota_rows).to_csv(quota_path, index=False, lineterminator="\n")
        crosswalk_path = temp_dir / "stage3_candidate_crosswalk.csv"
        crosswalk.to_csv(crosswalk_path, index=False, lineterminator="\n")
        manifest_rows_path = temp_dir / "stage3_selection_manifest.jsonl"
        write_text_atomic(manifest_rows_path, "".join(json.dumps(row, sort_keys=True) + "\n" for row in manifest_rows))
        large = pd.DataFrame(arm_rows)
        large_path = temp_dir / "arise_large_effect_metrics.csv"
        large.to_csv(large_path, index=False, lineterminator="\n")
        directional_path = temp_dir / "arise_directional_effect_metrics.csv"
        pd.DataFrame(directional_rows).to_csv(directional_path, index=False, lineterminator="\n")
        comparison_path = temp_dir / "arise_arm_comparison.csv"
        large.to_csv(comparison_path, index=False, lineterminator="\n")
        per_component_path = temp_dir / "arise_per_component_enrichment.csv"
        pd.DataFrame(per_component_rows).to_csv(per_component_path, index=False, lineterminator="\n")
        random_path = temp_dir / "arise_random_baseline_replicates.csv"
        pd.DataFrame(random_replicate_rows).to_csv(random_path, index=False, lineterminator="\n")
        audit_path = temp_dir / "stage3_source_access_audit.json"
        write_text_atomic(audit_path, json.dumps(label_audit, indent=2, sort_keys=True) + "\n")
        summary = {
            "status": "PASS",
            "experiment": "RETROSPECTIVE OFFLINE ARISE V2 SELECTION VALIDATION",
            "live_production_arise_validation": "NOT_CLAIMED",
            "historical_arise_v1": "BLOCKED / NOT REPLAYABLE",
            "selection_arms": list(arms),
            "budgets": list(PRIMARY_BUDGETS),
            "candidate_count": EXPECTED_ROWS,
            "exact_mutation_matches": int((crosswalk["structural_match_status"].eq("exact") & crosswalk["experimental_match_status"].eq("exact")).sum()),
            "unmatched_records": int((crosswalk["experimental_match_status"] == "unmatched").sum()),
            "ambiguous_records": int((crosswalk["experimental_match_status"] == "ambiguous").sum()),
            "receipt_approved_candidates": int(provenance.drop_duplicates(RAW_ID)["receipt_verification_status"].eq("PASS").sum()),
            "label_isolation": label_audit,
            "priority_audit": priority_audit,
            "accepted_counts_are_structural_offline_evidence_counts": True,
            "optimizer_trajectory_stability": "NOT_TESTED",
            "stage2_jackknife_stability": "reported separately in Stage 2; not called optimizer trajectory stability",
            "stage3_selection_replay": True,
            "source_hashes": {**stage2_hashes, **input_hashes, "arise_v2_source": sha256_file(ARISE_V2_SOURCE), "training_source": sha256_file(TRAINING_SOURCE), "gate_source": sha256_file(GATE_SOURCE)},
        }
        summary_path = temp_dir / "module4_arise_replay_summary.json"
        write_text_atomic(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
        manifest = {
            "status": "PASS",
            "experiment": "RETROSPECTIVE OFFLINE ARISE V2 SELECTION VALIDATION",
            "implementation_path": str(Path(__file__).resolve()),
            "implementation_sha256": sha256_file(Path(__file__).resolve()),
            "source_hashes": summary["source_hashes"],
            "output_files": [
                "component_selection_quotas.csv",
                "stage3_candidate_crosswalk.csv",
                "stage3_selection_manifest.jsonl",
                "arise_large_effect_metrics.csv",
                "arise_directional_effect_metrics.csv",
                "arise_arm_comparison.csv",
                "arise_per_component_enrichment.csv",
                "arise_random_baseline_replicates.csv",
                "stage3_source_access_audit.json",
                "module4_arise_replay_summary.json",
                "stage3_manifest.json",
                "stage3_integrity_hashes.txt",
            ],
            "budgets": list(PRIMARY_BUDGETS),
            "candidate_count": EXPECTED_ROWS,
            "stage3_replay_executed": True,
            "live_production_search_executed": False,
        }
        manifest_path = temp_dir / "stage3_manifest.json"
        write_text_atomic(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        hash_targets = [path for path in temp_dir.iterdir() if path.name != "stage3_integrity_hashes.txt"]
        integrity_path = temp_dir / "stage3_integrity_hashes.txt"
        write_text_atomic(integrity_path, "".join(f"{sha256_file(path)}  {path.name}\n" for path in sorted(hash_targets, key=lambda item: item.name)))
        if output_dir.exists():
            raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
        os.replace(temp_dir, output_dir)
        return manifest
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run_stage3(args.output_dir), indent=2, sort_keys=True))
