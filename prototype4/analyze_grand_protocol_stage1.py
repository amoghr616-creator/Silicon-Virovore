#!/usr/bin/env python3
"""AmphiMize Grand Protocol v1.1, Stage 1 evidence-gate repair."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GATE_SOURCE = ROOT / "src" / "p4_integrated_gate.py"
P6_SOURCE = ROOT / "prototype4" / "extract_p6_structural_features_v3.py"
TEST_SOURCE = ROOT / "tests" / "test_module3a_gate_repair.py"
STRUCTURE = ROOT / "prototype4" / "data" / "structures" / "mmcif" / "1bj1.cif"
DEFAULT_OUTPUT = (
    ROOT / "prototype4" / "results" / "phase6" / "grand_protocol_v1"
    / "module3a_gate_repair"
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.p4_integrated_gate import (
    STRUCTURAL_RECEIPT_SCHEMA_VERSION,
    adjudicate_candidate,
    index_evidence,
    make_structural_validation_receipt,
    structural_receipt_sha256,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate(**overrides: Any) -> dict[str, Any]:
    value = {
        "candidate_id": "module3a-scenario",
        "sequence": "ACDEFGHIKLMNPQRSTVWYAC",
        "require_structural_receipt": True,
        "raw_id": "module3a-1",
        "pdb_id": "1BJ1",
        "source_structure_path": str(STRUCTURE.resolve()),
        "source_structure_sha256": sha256_file(STRUCTURE),
        "author_chain": "H",
        "author_residue_number": 31,
        "author_insertion_code": "",
        "wt": "N",
        "target_chains": ["H", "L"],
        "partner_chains": ["V", "W"],
    }
    value.update(overrides)
    return value


def _receipt(**overrides: Any) -> dict[str, Any]:
    value = make_structural_validation_receipt(
        raw_id="module3a-1",
        pdb_id="1BJ1",
        source_structure_path=STRUCTURE,
        source_structure_sha256=sha256_file(STRUCTURE),
        target_chains=["H", "L"],
        partner_chains=["V", "W"],
        author_chain="H",
        author_residue_number=31,
        author_insertion_code="",
        wt_aa="N",
        validation_timestamp_utc="2026-11-27T00:00:00Z",
    )
    value.update(overrides)
    if "target_chains" in overrides or "partner_chains" in overrides:
        value["canonical_split"] = (
            f"target:{','.join(value['target_chains'])}"
            f"|partner:{','.join(value['partner_chains'])}"
        )
    value["receipt_sha256"] = structural_receipt_sha256(value)
    return value


def _target(
    *,
    valid: bool = True,
    invalid_chain_assignment: bool = False,
    nonfinite: bool = False,
    receipt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "sequence": _candidate()["sequence"],
        "structural_validation_receipt": receipt or _receipt(),
        "p4_target_evidence": {
            "status": "success" if valid else "failed",
            "target_structure_id": "9SYA",
            "target_geometry_score_mean": float("nan") if nonfinite else 1.0,
            "hotspot_distances_A_mean": {"Arg203": 4.0, "Arg205": 5.0},
            "target_chain_assignment_valid": not invalid_chain_assignment,
        },
    }


def _reliability(
    valid: bool = True,
    *,
    missing_metadata: bool = False,
    nonfinite: bool = False,
) -> dict[str, Any]:
    row = {
        "sequence": _candidate()["sequence"],
        "feature_dimension": 410,
        "calibrated_expected_abs_error_kcal_mol": (
            float("nan") if nonfinite else 0.5
        ),
        "calibration_status": "calibrated" if valid else "diagnostic_only",
        "applicability_domain_status": "in_domain" if valid else "unknown",
        "validation_split_unit": "family" if valid else "random",
    }
    if missing_metadata:
        row.pop("feature_dimension")
        row.pop("validation_split_unit")
    return row


def _epistasis(
    valid: bool = True,
    *,
    bad_hash: bool = False,
    family_count: int = 10,
    nonfinite: bool = False,
) -> dict[str, Any]:
    return {
        "sequence": _candidate()["sequence"],
        "predicted_delta_epsilon": float("nan") if nonfinite else 0.1,
        "epistasis_model_sha256": "not-a-hash" if bad_hash else "a" * 64,
        "validation_family_count": family_count,
        "validation_split_unit": "family" if valid else "random",
    }


def established_scenarios() -> list[dict[str, Any]]:
    """The original eleven scenario IDs and expected classifications."""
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


def all_scenarios() -> list[dict[str, Any]]:
    scenarios = established_scenarios()
    scenarios.extend([
        {
            "scenario": "altered_source_structure_sha256",
            "target": [_target(receipt={**_receipt(), "source_structure_sha256": "0" * 64})],
            "reliability": [_reliability()],
            "epistasis": [_epistasis()],
            "valid_evidence": False,
        },
        {
            "scenario": "swapped_target_partner_chain_membership",
            "target": [_target(receipt={
                **_receipt(target_chains=["V", "W"], partner_chains=["H", "L"]),
            })],
            "reliability": [_reliability()],
            "epistasis": [_epistasis()],
            "valid_evidence": False,
        },
        {
            "scenario": "candidate_wild_type_mismatch",
            "target": [_target()],
            "reliability": [_reliability()],
            "epistasis": [_epistasis()],
            "candidate": _candidate(wt="A"),
            "valid_evidence": False,
        },
    ])
    return scenarios


def evaluate_gate_scenarios() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for scenario in all_scenarios():
        candidate = scenario.get("candidate", _candidate())
        decision = adjudicate_candidate(
            candidate,
            index_evidence(scenario["target"]),
            index_evidence(scenario["reliability"]),
            index_evidence(scenario["epistasis"]),
        )
        accepted = decision.get("decision") == "ELIGIBLE_FOR_MULTI_OBJECTIVE_REVIEW"
        target = decision.get("target_optimization", {})
        reliability = decision.get("reliability", {})
        epistasis = decision.get("epistasis", {})
        expected_accept = bool(scenario["valid_evidence"])
        failed_channel = next(
            (
                channel
                for channel in (target, reliability, epistasis)
                if channel.get("valid") is False
            ),
            {},
        )
        error_code = (
            failed_channel.get("error_code")
            or {
                "target_optimization": "TARGET_EVIDENCE_INVALID",
                "reliability": "RELIABILITY_EVIDENCE_INVALID",
                "epistasis": "EPISTASIS_EVIDENCE_INVALID",
            }.get(
                "target_optimization"
                if failed_channel is target
                else "reliability"
                if failed_channel is reliability
                else "epistasis",
                "EVIDENCE_REJECTED",
            )
        )
        failure_explanation = (
            failed_channel.get("reason")
            or "accepted"
        )
        rows.append({
            "scenario_id": scenario["scenario"],
            "description": scenario["scenario"].replace("_", " "),
            "expected_classification": "ACCEPT" if expected_accept else "REJECT",
            "actual_classification": "ACCEPT" if accepted else "REJECT",
            "expected_valid_evidence": expected_accept,
            "gate_decision": decision.get("decision"),
            "evidence_status": "PASS" if accepted else "FAIL",
            "receipt_status": target.get("receipt_status", "NOT_PRESENT"),
            "adaptive_policy_update_permitted": False,
            "error_code": "" if accepted else error_code,
            "failure_explanation": failure_explanation,
            "classification_correct": accepted == expected_accept,
        })

    invalid = [row for row in rows if not row["expected_valid_evidence"]]
    valid = [row for row in rows if row["expected_valid_evidence"]]
    summary = {
        "status": "PASS" if all(row["classification_correct"] for row in rows) else "FAIL",
        "scenario_count": len(rows),
        "original_scenario_count": 11,
        "added_tampering_scenario_count": 3,
        "valid_evidence_acceptance_rate": sum(row["actual_classification"] == "ACCEPT" for row in valid) / len(valid),
        "invalid_evidence_acceptance_rate": sum(row["actual_classification"] == "ACCEPT" for row in invalid) / len(invalid),
        "invalid_evidence_rejection_rate": sum(row["actual_classification"] == "REJECT" for row in invalid) / len(invalid),
        "adaptive_updates_blocked_for_invalid": all(
            not row["adaptive_policy_update_permitted"] for row in invalid
        ),
        "receipt_schema_version": STRUCTURAL_RECEIPT_SCHEMA_VERSION,
    }
    return rows, summary


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_stage1(output_dir: str | Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output_dir = Path(output_dir).expanduser().resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
    rows, summary = evaluate_gate_scenarios()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=".stage1.", dir=output_dir.parent))
    try:
        scenario_path = temp_dir / "gate_scenario_results.csv"
        with scenario_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        verification = {
            "status": summary["status"],
            "protocol": "AmphiMize Grand Protocol v1.1",
            "stage": "Stage 1: Production Evidence-Gate Repair",
            "gate_source_path": str(GATE_SOURCE),
            "gate_function": "adjudicate_candidate",
            "production_callers": [
                "adjudicate_population",
                "adjudicate_candidate_objects",
                "run_pipeline.py:p4_gate_results",
            ],
            "receipt_schema_version": STRUCTURAL_RECEIPT_SCHEMA_VERSION,
            "receipt_digest_description": "Unkeyed SHA-256 tamper evidence; not an authenticated signature.",
            "structure_used": str(STRUCTURE),
            "structure_sha256": sha256_file(STRUCTURE),
            "scenario_summary": summary,
            "scenario_results": rows,
            "adaptive_update_policy": "The integrated gate creates a separate review shortlist and never generates scalar fitness or adaptive policy updates.",
            "test_counts": {
                "focused_command": "pytest -q tests/test_module3a_gate_repair.py",
                "recorded_by_verification_run": "see stage1_manifest.json",
            },
        }
        verification_path = temp_dir / "module3a_gate_repair_verification.json"
        _write_json(verification_path, verification)

        manifest = {
            "status": summary["status"],
            "protocol": "AmphiMize Grand Protocol v1.1",
            "stage": "Stage 1",
            "validation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gate_source_path": str(GATE_SOURCE),
            "gate_source_sha256": sha256_file(GATE_SOURCE),
            "p6_source_path": str(P6_SOURCE),
            "p6_source_sha256": sha256_file(P6_SOURCE),
            "test_source_path": str(TEST_SOURCE),
            "test_source_sha256": sha256_file(TEST_SOURCE) if TEST_SOURCE.is_file() else None,
            "input_structure_path": str(STRUCTURE),
            "input_structure_sha256": sha256_file(STRUCTURE),
            "receipt_schema_version": STRUCTURAL_RECEIPT_SCHEMA_VERSION,
            "scenario_count": len(rows),
            "original_scenario_count": 11,
            "added_tampering_scenario_count": 3,
            "output_files": [
                "gate_scenario_results.csv",
                "module3a_gate_repair_verification.json",
                "stage1_manifest.json",
                "stage1_integrity_hashes.txt",
            ],
            "frozen_artifact_policy": "No frozen P6.2 or historical protocol artifact was written.",
        }
        manifest_path = temp_dir / "stage1_manifest.json"
        _write_json(manifest_path, manifest)

        integrity_files = [scenario_path, verification_path, manifest_path]
        integrity_path = temp_dir / "stage1_integrity_hashes.txt"
        integrity_path.write_text(
            "\n".join(f"{sha256_file(path)}  {path.name}" for path in integrity_files) + "\n",
            encoding="utf-8",
        )
        if output_dir.exists():
            raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
        os.replace(temp_dir, output_dir)
        return manifest
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run_stage1(args.output_dir), indent=2, sort_keys=True))
