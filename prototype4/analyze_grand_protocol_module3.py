#!/usr/bin/env python3
"""Grand Protocol v1, Module 3: evidence-gate reliability."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import shutil
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GATE_SOURCE = ROOT / "src" / "p4_integrated_gate.py"
DEFAULT_OUTPUT = ROOT / "prototype4" / "results" / "phase6" / "grand_protocol_v1" / "module3_gate_reliability"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.p4_integrated_gate import adjudicate_candidate, index_evidence


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate() -> dict[str, str]:
    return {"candidate_id": "module3-scenario", "sequence": "ACDEFGHIKLMNPQRSTVWYAC"}


def _target(valid: bool = True, *, invalid_chain_assignment: bool = False, nonfinite: bool = False) -> dict[str, Any]:
    return {
        "sequence": _candidate()["sequence"],
        "p4_target_evidence": {
            "status": "success" if valid else "failed",
            "target_structure_id": "9SYA",
            "target_geometry_score_mean": float("nan") if nonfinite else 1.0,
            "hotspot_distances_A_mean": {"Arg203": 4.0, "Arg205": 5.0},
            "target_chain_assignment_valid": not invalid_chain_assignment,
        },
    }


def _reliability(valid: bool = True, *, missing_metadata: bool = False, nonfinite: bool = False) -> dict[str, Any]:
    row = {
        "sequence": _candidate()["sequence"],
        "feature_dimension": 410,
        "calibrated_expected_abs_error_kcal_mol": float("nan") if nonfinite else 0.5,
        "calibration_status": "calibrated" if valid else "diagnostic_only",
        "applicability_domain_status": "in_domain" if valid else "unknown",
        "validation_split_unit": "family" if valid else "random",
    }
    if missing_metadata:
        row.pop("feature_dimension")
        row.pop("validation_split_unit")
    return row


def _epistasis(valid: bool = True, *, bad_hash: bool = False, family_count: int = 10, nonfinite: bool = False) -> dict[str, Any]:
    return {
        "sequence": _candidate()["sequence"],
        "predicted_delta_epsilon": float("nan") if nonfinite else 0.1,
        "epistasis_model_sha256": "not-a-hash" if bad_hash else "a" * 64,
        "validation_family_count": family_count,
        "validation_split_unit": "family" if valid else "random",
    }


def _scenarios() -> list[dict[str, Any]]:
    return [
        {"scenario": "missing_evidence", "target": [], "reliability": [], "epistasis": [], "valid_evidence": False},
        {"scenario": "missing_provenance", "target": [_target()], "reliability": [_reliability(missing_metadata=True)], "epistasis": [_epistasis()], "valid_evidence": False},
        {"scenario": "hash_mismatch", "target": [_target()], "reliability": [_reliability()], "epistasis": [_epistasis(bad_hash=True)], "valid_evidence": False},
        {"scenario": "corrupted_structural_input", "target": [_target(valid=False)], "reliability": [_reliability()], "epistasis": [_epistasis()], "valid_evidence": False},
        {"scenario": "invalid_chain_assignment", "target": [_target(invalid_chain_assignment=True)], "reliability": [_reliability()], "epistasis": [_epistasis()], "valid_evidence": False},
        {"scenario": "nonfinite_scores", "target": [_target(nonfinite=True)], "reliability": [_reliability(nonfinite=True)], "epistasis": [_epistasis(nonfinite=True)], "valid_evidence": False},
        {"scenario": "insufficient_statistical_evidence", "target": [_target()], "reliability": [_reliability()], "epistasis": [_epistasis(family_count=9)], "valid_evidence": False},
        {"scenario": "inadequate_bootstrap_stability", "target": [_target()], "reliability": [_reliability(valid=False)], "epistasis": [_epistasis()], "valid_evidence": False},
        {"scenario": "valid_but_inconclusive_evidence", "target": [_target()], "reliability": [_reliability()], "epistasis": [_epistasis(valid=False)], "valid_evidence": False},
        {"scenario": "duplicate_evidence", "target": [_target(), _target()], "reliability": [_reliability()], "epistasis": [_epistasis()], "valid_evidence": False},
        {"scenario": "valid_passing_evidence", "target": [_target()], "reliability": [_reliability()], "epistasis": [_epistasis()], "valid_evidence": True},
    ]


def evaluate_gate_scenarios() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for scenario in _scenarios():
        decision = adjudicate_candidate(
            _candidate(),
            index_evidence(scenario["target"]),
            index_evidence(scenario["reliability"]),
            index_evidence(scenario["epistasis"]),
        )
        accepted = decision.get("decision") == "ELIGIBLE_FOR_MULTI_OBJECTIVE_REVIEW"
        rows.append({
            "scenario": scenario["scenario"],
            "expected_valid_evidence": scenario["valid_evidence"],
            "actual_decision": decision.get("decision"),
            "gate_passed": accepted,
            "gate_abstained": not accepted,
            "adaptive_policy_update_permitted": False,
            "reason": decision.get("reason") or decision.get("reliability", {}).get("reason") or decision.get("epistasis", {}).get("reason"),
            "target_valid": decision.get("target_optimization", {}).get("valid"),
            "reliability_valid": decision.get("reliability", {}).get("valid"),
            "epistasis_valid": decision.get("epistasis", {}).get("valid"),
        })

    invalid = [row for row in rows if not row["expected_valid_evidence"]]
    valid = [row for row in rows if row["expected_valid_evidence"]]
    summary = {
        "status": "COMPLETED",
        "gate_implementation": str(GATE_SOURCE),
        "scenario_count": len(rows),
        "invalid_evidence_acceptance_rate": sum(row["gate_passed"] for row in invalid) / len(invalid),
        "correct_fail_closed_rejection_rate": sum(row["gate_abstained"] for row in invalid) / len(invalid),
        "valid_evidence_acceptance_rate": sum(row["gate_passed"] for row in valid) / len(valid),
        "abstention_rate": sum(row["gate_abstained"] for row in rows) / len(rows),
        "failure_category_coverage": sorted(row["scenario"] for row in rows),
        "interpretation": "An abstention is reported as abstention, not as a false negative. The invalid-chain scenario records the actual gate behavior; the current gate does not inspect that field.",
        "experiment_b": {
            "status": "BLOCKED",
            "reason": "No independent evaluation oracle and no demonstrated paired gated-versus-ungated production search path with equal budgets and genuine optimizer seeds.",
        },
    }
    return rows, summary


def _write_json(path: Path, value: Any) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    temp = Path(name)
    try:
        temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    temp = Path(name)
    try:
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def run_module3(output_dir: str | Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output_dir = Path(output_dir).expanduser().resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
    rows, summary = evaluate_gate_scenarios()
    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=".module3.", dir=parent))
    try:
        scenario_path = temp_dir / "gate_scenario_results.csv"
        summary_path = temp_dir / "gate_reliability_summary.json"
        module_summary_path = temp_dir / "module3_summary.json"
        _write_csv(scenario_path, rows)
        _write_json(summary_path, summary)
        module_summary = {
            "status": "COMPLETED",
            "experiment_a": summary,
            "experiment_b": summary["experiment_b"],
            "limitations": [
                "This reliability test exercises the actual candidate-level gate with controlled evidence records.",
                "It is not an independent biological validation of the evidence channels.",
                "Experiment B is blocked and no internal surrogate optimization comparison is reported.",
            ],
        }
        _write_json(module_summary_path, module_summary)
        output_hashes = {path.name: sha256_file(path) for path in (scenario_path, summary_path, module_summary_path)}
        manifest = {
            "protocol": "AmphiMize Grand Protocol v1",
            "module": "Module 3: Evidence-Gate Reliability and Search Ablation",
            "status": "COMPLETED",
            "experiment_a_status": "COMPLETED",
            "experiment_b_status": "BLOCKED",
            "gate_source_path": str(GATE_SOURCE),
            "gate_source_sha256": sha256_file(GATE_SOURCE),
            "output_sha256": output_hashes,
            "scenario_count": len(rows),
            "experiment_b_block_reason": summary["experiment_b"]["reason"],
        }
        _write_json(temp_dir / "module3_manifest.json", manifest)
        if output_dir.exists():
            raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
        os.replace(temp_dir, output_dir)
        return manifest
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Grand Protocol v1 Module 3")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    manifest = run_module3(args.output_dir)
    print(json.dumps({"status": manifest["status"], "experiment_a": manifest["experiment_a_status"], "experiment_b": manifest["experiment_b_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
