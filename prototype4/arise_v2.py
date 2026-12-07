#!/usr/bin/env python3
"""Provenance-complete ARISE v2 priority and stability analysis.

This module does not replace the production MutationCreditARISE engine and
does not replay Stage 3 selections. It keeps mutation importance and
affinity-improvement objectives separate and uses the canonical P6.2 M3
feature transformations/model/tuning functions for training-component
jackknife refits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
P6_ROOT = ROOT / "prototype4" / "results" / "phase6"
PREDICTIONS_PATH = P6_ROOT / "p6_2_loco_sensitivity_v1" / "loco_predictions.csv"
PREDICTION_MANIFEST_PATH = P6_ROOT / "p6_2_loco_sensitivity_v1" / "analysis_manifest.json"
COMPONENT_METRICS_PATH = P6_ROOT / "p6_2_loco_sensitivity_v1" / "loco_component_metrics.csv"
STRUCTURAL_PATH = P6_ROOT / "structural_feature_v3_hardened_repro" / "p6_training_structural_features_v3.csv"
TRAINING_SOURCE = ROOT / "prototype4" / "train_p6_2.py"
ARISE_ENGINE_SOURCE = ROOT / "src" / "mutation_credit.py"
ARISE_RUNNER_SOURCE = ROOT / "src" / "population_runner.py"
LEGACY_ARISE_SOURCE = ROOT / "src" / "ARISE.py"
DEFAULT_OUTPUT = ROOT / "prototype4" / "results" / "phase6" / "grand_protocol_v1" / "stage2_arise_v2"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_ROWS = 218
EXPECTED_COMPONENTS = 19
EXPECTED_JACKKNIFE_REFITS = EXPECTED_COMPONENTS * (EXPECTED_COMPONENTS - 1)
OBJECTIVES = ("mutation_importance", "affinity_improvement")
M3 = "M3_structure_prediction"
M2 = "M2_chemistry_prediction"
GROUP = "if30_group"
COMPONENT = "component_id"
RAW_ID = "raw_id"
LABEL = "ddG_mutation_kcal_mol"
STRUCTURAL_DESCRIPTORS = (
    "interface_burial_A2",
    "interface_burial_fraction_of_max_asa",
    "heavy_atom_contact_pairs_4_5A",
    "relative_sasa_isolated",
    "relative_sasa_complex",
    "min_partner_heavy_atom_distance_A",
)
PREDICTION_SHA256 = "0f1cd58f67a33ac446785fd5598c9964c29c570d1c83343106142e417ee59a90"
PREDICTION_MANIFEST_SHA256 = "f58c5e6f68af6b1eb8027af679d722a29e2bcca6ee0c33c9aa504324335acbee"
COMPONENT_METRICS_SHA256 = "5c7fedb9db6b90e710850c1783c94ae1ba7edbd7fea0c85c0f5ef682ec5cb366"
STRUCTURAL_SHA256 = "e1113d9ba9eda42c0b7015923ff345a0d130bb3f53ca7b4bf7442206c34e0fef"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"INPUT_FILE_MISSING:{label}:{path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"INPUT_HASH_MISMATCH:{label}:{observed}")
    return observed


def exact_mutation_identity(row: dict[str, Any]) -> tuple[Any, ...] | None:
    fields = (
        "pdb_id",
        "author_chain",
        "author_residue_number",
        "author_insertion_code",
        "wt",
        "mut",
    )
    if any(row.get(field) is None for field in fields):
        return None
    return (
        str(row["pdb_id"]).upper(),
        str(row["author_chain"]).upper(),
        int(row["author_residue_number"]),
        str(row["author_insertion_code"]).strip().upper(),
        str(row["wt"]).upper(),
        str(row["mut"]).upper(),
    )


def _normalize_insertion(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip().upper()


def _load_canonical_training_module():
    return importlib.import_module("prototype4.train_p6_2")


def load_and_join_inputs() -> tuple[pd.DataFrame, dict[str, str]]:
    hashes = {
        "predictions": _assert_hash(PREDICTIONS_PATH, PREDICTION_SHA256, "predictions"),
        "prediction_manifest": _assert_hash(
            PREDICTION_MANIFEST_PATH,
            PREDICTION_MANIFEST_SHA256,
            "prediction_manifest",
        ),
        "component_metrics": _assert_hash(
            COMPONENT_METRICS_PATH,
            COMPONENT_METRICS_SHA256,
            "component_metrics",
        ),
        "structural_features": _assert_hash(
            STRUCTURAL_PATH,
            STRUCTURAL_SHA256,
            "structural_features",
        ),
        "training_source": sha256_file(TRAINING_SOURCE),
        "arise_engine_source": sha256_file(ARISE_ENGINE_SOURCE),
        "arise_runner_source": sha256_file(ARISE_RUNNER_SOURCE),
        "legacy_arise_source": sha256_file(LEGACY_ARISE_SOURCE),
    }
    predictions = pd.read_csv(PREDICTIONS_PATH, dtype={RAW_ID: str, GROUP: str, COMPONENT: str})
    structural = pd.read_csv(STRUCTURAL_PATH, dtype={RAW_ID: str})
    if len(predictions) != EXPECTED_ROWS or len(structural) != EXPECTED_ROWS:
        raise ValueError("P6_CANDIDATE_COUNT_MISMATCH")
    if predictions[RAW_ID].duplicated().any() or structural[RAW_ID].duplicated().any():
        raise ValueError("P6_RAW_ID_NOT_UNIQUE")
    if not structural["feature_status"].eq("PASS").all():
        raise ValueError("NONPASSING_STRUCTURAL_FEATURE_ROWS")
    structural = structural.copy()
    structural["author_insertion_code"] = structural["author_insertion_code"].map(_normalize_insertion)
    if not (predictions["pdb_id"].astype(str).str.upper() == structural.set_index(RAW_ID).loc[predictions[RAW_ID], "pdb_id"].astype(str).str.upper().to_numpy()).all():
        raise ValueError("PREDICTION_STRUCTURE_PDB_MISMATCH")
    keep = [
        RAW_ID,
        "author_chain",
        "author_residue_number",
        "author_insertion_code",
        "wt",
        "mut",
        "structure_file",
        "structure_sha256",
        "partner_chain_ids",
        "polar_NO_atom_pairs_3_5A",
        "min_polar_NO_distance_A",
        "partner_residue_contacts_4_5A",
        *STRUCTURAL_DESCRIPTORS,
    ]
    joined = predictions.merge(structural[keep], on=RAW_ID, how="inner", validate="one_to_one")
    if len(joined) != EXPECTED_ROWS:
        raise ValueError("P6_PREDICTION_STRUCTURE_JOIN_NOT_ONE_TO_ONE")
    if not (joined["wt_aa"].astype(str).str.upper() == joined["wt"].astype(str).str.upper()).all():
        raise ValueError("PREDICTION_STRUCTURE_WT_MISMATCH")
    if not (joined["mut_aa"].astype(str).str.upper() == joined["mut"].astype(str).str.upper()).all():
        raise ValueError("PREDICTION_STRUCTURE_MUT_MISMATCH")
    if joined[GROUP].nunique() != EXPECTED_COMPONENTS:
        raise ValueError("P6_COMPONENT_COUNT_MISMATCH")
    for field in (M2, M3, *STRUCTURAL_DESCRIPTORS):
        joined[field] = pd.to_numeric(joined[field], errors="raise")
        if not np.isfinite(joined[field].to_numpy(dtype=float)).all():
            raise ValueError(f"NONFINITE_INPUT:{field}")
    return joined, hashes


def _partner_chains(value: Any) -> list[str]:
    return [part.strip() for part in str(value).replace(";", ",").split(",") if part.strip()]


def attach_receipts(frame: pd.DataFrame) -> pd.DataFrame:
    from src.p4_integrated_gate import (
        make_structural_validation_receipt,
        verify_structural_validation_receipt,
    )

    output = frame.copy()
    statuses = []
    errors = []
    receipt_hashes = []
    for row in output.to_dict(orient="records"):
        receipt = make_structural_validation_receipt(
            raw_id=row[RAW_ID],
            pdb_id=row["pdb_id"],
            source_structure_path=row["structure_file"],
            source_structure_sha256=row["structure_sha256"],
            target_chains=[str(row["author_chain"])],
            partner_chains=_partner_chains(row["partner_chain_ids"]),
            author_chain=str(row["author_chain"]),
            author_residue_number=int(row["author_residue_number"]),
            author_insertion_code=str(row["author_insertion_code"]),
            wt_aa=str(row["wt"]).upper(),
            validation_timestamp_utc="2026-11-28T00:00:00Z",
        )
        candidate = {
            "raw_id": row[RAW_ID],
            "pdb_id": row["pdb_id"],
            "source_structure_path": row["structure_file"],
            "source_structure_sha256": row["structure_sha256"],
            "target_chains": [str(row["author_chain"])],
            "partner_chains": _partner_chains(row["partner_chain_ids"]),
            "author_chain": row["author_chain"],
            "author_residue_number": int(row["author_residue_number"]),
            "author_insertion_code": row["author_insertion_code"],
            "wt": row["wt"],
        }
        result = verify_structural_validation_receipt(receipt, candidate)
        statuses.append("PASS" if result["valid"] else "FAIL")
        errors.append(result.get("error_code"))
        receipt_hashes.append(receipt["receipt_sha256"])
    output["receipt_verification_status"] = statuses
    output["receipt_error_code"] = errors
    output["receipt_sha256"] = receipt_hashes
    return output


def disagreement_percentiles(frame: pd.DataFrame) -> pd.Series:
    disagreement = (frame[M3] - frame[M2]).abs()
    return disagreement.groupby(frame[COMPONENT]).rank(method="average", pct=True)


def objective_score(frame: pd.DataFrame, objective_mode: str) -> pd.Series:
    if objective_mode == "mutation_importance":
        return frame[M3].abs()
    if objective_mode == "affinity_improvement":
        return -frame[M3]
    raise ValueError(f"UNKNOWN_OBJECTIVE:{objective_mode}")


def heldout_label_access_audit() -> dict[str, Any]:
    """Document the source-access rule used by ranking and jackknife code."""
    selection_fields = {
        RAW_ID,
        COMPONENT,
        GROUP,
        "pdb_id",
        "author_chain",
        "author_residue_number",
        "author_insertion_code",
        "wt",
        "mut",
        M2,
        M3,
        *STRUCTURAL_DESCRIPTORS,
        "receipt_verification_status",
        "receipt_sha256",
    }
    label_fields = {LABEL}
    overlap = sorted(selection_fields & label_fields)
    if overlap:
        raise AssertionError(f"HELDOUT_LABEL_LEAKAGE:{overlap}")
    return {
        "selection_input_fields": sorted(selection_fields),
        "heldout_label_fields": sorted(label_fields),
        "overlap": overlap,
        "heldout_label_withheld": True,
        "basis": "Held-out experimental labels are used only as training targets for non-held-out components in each refit, never as ranking inputs for held-out candidates.",
    }


def rank_candidates(frame: pd.DataFrame, objective_mode: str) -> pd.DataFrame:
    if objective_mode not in OBJECTIVES:
        raise ValueError(f"UNKNOWN_OBJECTIVE:{objective_mode}")
    ranked = frame.copy()
    ranked["objective_mode"] = objective_mode
    ranked["objective_score"] = objective_score(ranked, objective_mode)
    ranked = ranked.sort_values(
        [COMPONENT, "objective_score", RAW_ID],
        ascending=[True, False, True],
        kind="mergesort",
    ).copy()
    ranked["nomination_rank"] = ranked.groupby(COMPONENT).cumcount() + 1
    ranked["nomination_budget"] = ranked.groupby(COMPONENT)[RAW_ID].transform("size")
    return ranked


def jackknife_schedule(groups: Iterable[str]) -> list[dict[str, Any]]:
    ordered = sorted({str(group) for group in groups})
    if len(ordered) != EXPECTED_COMPONENTS:
        raise ValueError("JACKKNIFE_COMPONENT_COUNT_MISMATCH")
    schedule = []
    for heldout in ordered:
        initial_training = [group for group in ordered if group != heldout]
        for omitted in initial_training:
            remaining = [group for group in initial_training if group != omitted]
            schedule.append({
                "refit_id": f"heldout={heldout}|omitted={omitted}",
                "heldout_component": heldout,
                "omitted_training_component": omitted,
                "initial_training_components": initial_training,
                "remaining_training_components": remaining,
            })
    if len(schedule) != EXPECTED_JACKKNIFE_REFITS:
        raise AssertionError("JACKKNIFE_SCHEDULE_NOT_342")
    return schedule


def _spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    value = spearmanr(left, right).statistic
    return float(value) if value is not None and np.isfinite(value) else None


def _fit_m3(train: pd.DataFrame, predict: pd.DataFrame, module) -> tuple[np.ndarray, float]:
    feature_names = list(module.MODEL_BLOCKS["M3_structure"])
    train = train.reset_index(drop=True)
    predict = predict.reset_index(drop=True)
    y = train[LABEL].to_numpy(dtype=float)
    groups = train[GROUP].astype(str).to_numpy()
    alpha, _scores = module.select_alpha(
        train,
        y,
        groups,
        feature_names,
        context="arise_v2_jackknife",
    )
    model = module.make_model(feature_names, alpha)
    weights = module.group_balanced_weights(groups)
    model.fit(train[feature_names], y, ridge__sample_weight=weights)
    return model.predict(predict[feature_names]), float(alpha)


def run_jackknife(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    module = _load_canonical_training_module()
    engineered = module.add_context_interactions(module.add_chemistry_features(frame.copy()))
    schedule = jackknife_schedule(engineered[GROUP])
    refit_rows = []
    candidate_rows: list[dict[str, Any]] = []
    baseline_by_group = {
        group: engineered[engineered[GROUP].eq(group)].sort_values(RAW_ID).reset_index(drop=True)
        for group in sorted(engineered[GROUP].unique())
    }
    for heldout in sorted(engineered[GROUP].unique()):
        heldout_frame = baseline_by_group[heldout]
        initial_training = engineered[~engineered[GROUP].eq(heldout)].reset_index(drop=True)
        baseline_predictions = heldout_frame[M3].to_numpy(dtype=float)
        # Fit the canonical held-out baseline once; it is not counted as one
        # of the 342 leave-one-training-component-out refits.
        _baseline_fit_predictions, baseline_alpha = _fit_m3(initial_training, heldout_frame, module)
        for item in [x for x in schedule if x["heldout_component"] == heldout]:
            train = engineered[
                (~engineered[GROUP].eq(heldout))
                & (~engineered[GROUP].eq(item["omitted_training_component"]))
            ].reset_index(drop=True)
            predictions, alpha = _fit_m3(train, heldout_frame, module)
            objective_values = {
                "mutation_importance": np.abs(predictions),
                "affinity_improvement": -predictions,
            }
            baseline_values = {
                "mutation_importance": np.abs(baseline_predictions),
                "affinity_improvement": -baseline_predictions,
            }
            ranks = {}
            for objective in OBJECTIVES:
                order = sorted(
                    range(len(predictions)),
                    key=lambda idx: (-float(objective_values[objective][idx]), str(heldout_frame.iloc[idx][RAW_ID])),
                )
                rank = np.empty(len(order), dtype=int)
                for position, idx in enumerate(order, start=1):
                    rank[idx] = position
                ranks[objective] = rank
            refit_row = {
                "refit_id": item["refit_id"],
                "heldout_component": heldout,
                "omitted_training_component": item["omitted_training_component"],
                "remaining_training_component_count": len(item["remaining_training_components"]),
                "remaining_training_components": ",".join(item["remaining_training_components"]),
                "selected_alpha": alpha,
                "baseline_alpha": baseline_alpha,
                "heldout_candidate_count": len(heldout_frame),
            }
            for objective in OBJECTIVES:
                refit_row[f"rank_correlation_{objective}"] = _spearman(
                    baseline_values[objective], objective_values[objective]
                )
                refit_row[f"top_quartile_count_{objective}"] = int(
                    np.sum(ranks[objective] <= max(1, int(math.ceil(len(predictions) * 0.25))))
                )
            refit_rows.append(refit_row)
            for idx, (_, candidate) in enumerate(heldout_frame.iterrows()):
                for objective in OBJECTIVES:
                    candidate_rows.append({
                        RAW_ID: candidate[RAW_ID],
                        COMPONENT: candidate[COMPONENT],
                        "objective_mode": objective,
                        "refit_id": item["refit_id"],
                        "jackknife_prediction": float(predictions[idx]),
                        "priority_rank": int(ranks[objective][idx]),
                        "top_quartile": bool(ranks[objective][idx] <= max(1, int(math.ceil(len(predictions) * 0.25)))),
                        "rank_correlation_against_baseline": refit_row[f"rank_correlation_{objective}"],
                    })
    refit_metrics = pd.DataFrame(refit_rows)
    if len(refit_metrics) != EXPECTED_JACKKNIFE_REFITS:
        raise RuntimeError(f"JACKKNIFE_COMPLETED_{len(refit_metrics)}_EXPECTED_{EXPECTED_JACKKNIFE_REFITS}")
    raw_candidates = pd.DataFrame(candidate_rows)
    stability_rows = []
    for (raw_id, objective), group in raw_candidates.groupby([RAW_ID, "objective_mode"], sort=True):
        stability_rows.append({
            RAW_ID: raw_id,
            "objective_mode": objective,
            "refit_count": len(group),
            "mean_priority_rank": float(group["priority_rank"].mean()),
            "rank_variability": float(group["priority_rank"].std(ddof=0)),
            "top_quartile_selection_frequency": float(group["top_quartile"].mean()),
            "mean_rank_correlation_against_baseline": (
                float(group["rank_correlation_against_baseline"].dropna().mean())
                if group["rank_correlation_against_baseline"].notna().any() else None
            ),
        })
    stability = pd.DataFrame(stability_rows)
    return refit_metrics, stability, {
        "scheduled_refits": EXPECTED_JACKKNIFE_REFITS,
        "completed_refits": len(refit_metrics),
        "remaining_refits": EXPECTED_JACKKNIFE_REFITS - len(refit_metrics),
        "candidate_refit_priority_records": len(raw_candidates),
        "stability_records": len(stability),
    }


def build_arise_v1_implementation_audit() -> dict[str, Any]:
    source_paths = [ARISE_ENGINE_SOURCE, ARISE_RUNNER_SOURCE, LEGACY_ARISE_SOURCE]
    return {
        "status": "BLOCKED / NOT REPLAYABLE",
        "actual_arise_selection_function": "MutationCreditARISE.position_probabilities() and population_runner.generate_position_weighted_population()",
        "candidate_input_schema": "src.models.Candidate with sequence and metadata; population_runner.generate_candidates()",
        "mutation_representation": "zero-based positions in equal-length canonical peptide sequences; fixed mutation event budget",
        "priority_calculation": "position UCB-style probabilities from validated parent-child structural rewards",
        "features_used": "validated target structural score metadata and parent-child score deltas; no P6.2 ddG labels",
        "ale_connection": "population_runner exposes mutation_credit alongside ALE policy modes; no provenance-complete historical ARISE selection archive was found",
        "evidence_gate_connection": "run_pipeline.py attaches p4_integrated_gate results and builds a separate recommendation shortlist",
        "historical_trajectory_logging": False,
        "optimizer_seed_interface": "generate_candidates(random_seed=...) exists, but no historical ARISE trajectory archive with paired seeds and selected mutations was identified",
        "experimental_labels_can_influence_selection": False,
        "replayable_on_218_record_pool": False,
        "blocking_reason": "The repository contains the implementation but not provenance-complete historical ARISE v1 selection histories or an exact six-field crosswalk to the 218-record pool.",
        "source_inventory": [
            {"path": str(path), "exists": path.is_file(), "sha256": sha256_file(path) if path.is_file() else None}
            for path in source_paths
        ],
    }


def actual_production_arise_interface() -> dict[str, Any]:
    """Return the discovered production interface without running a search."""
    from src.mutation_credit import MutationCreditARISE, generate_position_weighted_population
    from src.population_runner import generate_candidates

    return {
        "candidate_generator": "src.population_runner.generate_candidates",
        "candidate_generator_callable": callable(generate_candidates),
        "mutation_credit_engine": "src.mutation_credit.MutationCreditARISE",
        "mutation_credit_engine_callable": callable(MutationCreditARISE),
        "position_weighted_generator_callable": callable(generate_position_weighted_population),
        "production_search_executed": False,
        "v2_adapter_status": "BLOCKED",
        "v2_adapter_block_reason": "The 218-record P6 mutation table is an evaluated mutation cohort, not a production Candidate sequence population with historical ARISE selection records. No safe adapter was inferred.",
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def build_provenance(
    frame: pd.DataFrame,
    stability: pd.DataFrame,
    hashes: dict[str, str],
    label_audit: dict[str, Any],
) -> list[dict[str, Any]]:
    records = []
    disagreement_pct = disagreement_percentiles(frame)
    for objective in OBJECTIVES:
        ranked = rank_candidates(frame, objective)
        for row_index, row in ranked.iterrows():
            stable = stability[
                (stability[RAW_ID] == row[RAW_ID])
                & (stability["objective_mode"] == objective)
            ].iloc[0].to_dict()
            receipt_ok = row["receipt_verification_status"] == "PASS"
            records.append(_json_safe({
                RAW_ID: row[RAW_ID],
                COMPONENT: row[COMPONENT],
                GROUP: row[GROUP],
                "pdb_id": row["pdb_id"],
                "author_chain": row["author_chain"],
                "author_residue_number": int(row["author_residue_number"]),
                "author_insertion_code": row["author_insertion_code"],
                "wt": row["wt"],
                "mut": row["mut"],
                "objective_mode": objective,
                "held_out_label_withheld": bool(label_audit["heldout_label_withheld"]),
                "M2_prediction": float(row[M2]),
                "M3_prediction": float(row[M3]),
                "mutation_importance_score": float(abs(row[M3])),
                "affinity_improvement_score": float(-row[M3]),
                "structural_descriptors": {field: float(row[field]) for field in STRUCTURAL_DESCRIPTORS},
                "jackknife_metrics": stable,
                "disagreement_magnitude_U": float(abs(row[M3] - row[M2])),
                "within_component_disagreement_percentile": float(disagreement_pct.loc[row_index]),
                "receipt_verification_status": row["receipt_verification_status"],
                "receipt_error_code": row["receipt_error_code"],
                "receipt_sha256": row["receipt_sha256"],
                "provenance_complete": bool(receipt_ok and exact_mutation_identity(row.to_dict()) is not None),
                "nominated": True,
                "nomination_budget": int(row["nomination_budget"]),
                "nomination_rank": int(row["nomination_rank"]),
                "accepted": bool(receipt_ok),
                "low_confidence_review": False,
                "abstained": not receipt_ok,
                "gate_decision": "EVIDENCE_APPROVED" if receipt_ok else "ABSTAIN",
                "decision_reason": "Structural receipt verified; no automatic backfill." if receipt_ok else f"Structural receipt rejected: {row['receipt_error_code']}",
                "source_hashes": hashes,
                "model_implementation_hash": hashes["training_source"],
            }))
    return records


def _atomic_text(path: Path, text: str) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    temp = Path(name)
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def run_stage2(output_dir: str | Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output_dir = Path(output_dir).expanduser().resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
    frame, hashes = load_and_join_inputs()
    frame = attach_receipts(frame)
    if not frame["receipt_verification_status"].eq("PASS").all():
        raise RuntimeError("STRUCTURAL_RECEIPT_VALIDATION_NOT_COMPLETE")
    refit_metrics, stability, jackknife_summary = run_jackknife(frame)
    label_audit = heldout_label_access_audit()
    provenance = build_provenance(frame, stability, hashes, label_audit)
    audit = build_arise_v1_implementation_audit()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=".stage2.", dir=output_dir.parent))
    try:
        provenance_path = temp_dir / "arise_v2_selection_provenance.jsonl"
        _atomic_text(
            provenance_path,
            "".join(json.dumps(record, sort_keys=True, allow_nan=False) + "\n" for record in provenance),
        )
        refit_path = temp_dir / "jackknife_refit_metrics.csv"
        refit_metrics.to_csv(refit_path, index=False, lineterminator="\n")
        stability_path = temp_dir / "jackknife_candidate_stability.csv"
        stability.to_csv(stability_path, index=False, lineterminator="\n")
        audit_path = temp_dir / "arise_v1_implementation_audit.json"
        _atomic_text(audit_path, json.dumps(audit, indent=2, sort_keys=True) + "\n")
        accepted = sum(1 for record in provenance if record["accepted"])
        abstained = sum(1 for record in provenance if record["abstained"])
        summary = {
            "status": "BLOCKED",
            "analysis_artifact_status": "PASS" if jackknife_summary["completed_refits"] == EXPECTED_JACKKNIFE_REFITS else "BLOCKED",
            "actual_production_arise_v2_integration": "BLOCKED",
            "actual_production_arise_v2_block_reason": "The evaluated P6 mutation cohort cannot be safely substituted for the production Candidate sequence interface; no production search or Stage 3 replay was run.",
            "implementation": "prototype4/arise_v2.py",
            "objective_modes": list(OBJECTIVES),
            "candidate_records": len(provenance),
            "unique_candidates": int(frame[RAW_ID].nunique()),
            "complete_six_field_mutation_identity_records": int(sum(exact_mutation_identity(row) is not None for row in frame.to_dict(orient="records"))) * len(OBJECTIVES),
            "receipt_verification": {
                "pass": int(frame["receipt_verification_status"].eq("PASS").sum()),
                "fail": int(frame["receipt_verification_status"].eq("FAIL").sum()),
            },
            "nominated_records": len(provenance),
            "accepted_records": accepted,
            "low_confidence_review_records": 0,
            "abstained_records": abstained,
            "automatic_backfill": False,
            "jackknife": jackknife_summary,
            "historical_arise_v1_status": audit["status"],
            "production_interface": actual_production_arise_interface(),
            "held_out_label_withheld_audit": label_audit,
            "stage3_selection_replay": "NOT_STARTED",
            "source_hashes": hashes,
        }
        summary_path = temp_dir / "arise_v2_summary.json"
        _atomic_text(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
        manifest = {
            "status": summary["status"],
            "analysis_artifact_status": summary["analysis_artifact_status"],
            "actual_production_arise_v2_integration": "BLOCKED",
            "protocol": "AmphiMize Grand Protocol v1.1",
            "stage": "Stage 2 ARISE v2",
            "implementation_path": str(Path(__file__).resolve()),
            "implementation_sha256": sha256_file(Path(__file__).resolve()),
            "source_hashes": hashes,
            "input_paths": {
                "predictions": str(PREDICTIONS_PATH),
                "prediction_manifest": str(PREDICTION_MANIFEST_PATH),
                "component_metrics": str(COMPONENT_METRICS_PATH),
                "structural_features": str(STRUCTURAL_PATH),
            },
            "output_files": [
                "arise_v2_selection_provenance.jsonl",
                "arise_v2_summary.json",
                "arise_v1_implementation_audit.json",
                "jackknife_refit_metrics.csv",
                "jackknife_candidate_stability.csv",
                "stage2_manifest.json",
            ],
            "candidate_records": len(provenance),
            "jackknife_completed": jackknife_summary["completed_refits"],
            "jackknife_expected": EXPECTED_JACKKNIFE_REFITS,
            "stage3_executed": False,
        }
        manifest_path = temp_dir / "stage2_manifest.json"
        _atomic_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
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
    print(json.dumps(run_stage2(args.output_dir), indent=2, sort_keys=True))
