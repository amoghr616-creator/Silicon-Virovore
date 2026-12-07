#!/usr/bin/env python3
"""Exercise the repaired gate through its live candidate-object caller."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STRUCTURE = ROOT / "prototype4" / "data" / "structures" / "mmcif" / "1bj1.cif"
GATE_SOURCE = ROOT / "src" / "p4_integrated_gate.py"
TEST_SOURCE = ROOT / "tests" / "test_stage1_integration_closure.py"
DEFAULT_OUTPUT = ROOT / "prototype4" / "results" / "phase6" / "grand_protocol_v1" / "stage1_integration_closure"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.p4_integrated_gate import (  # noqa: E402
    adjudicate_candidate_objects,
    make_structural_validation_receipt,
    structural_receipt_sha256,
)


SEQUENCE = "ACDEFGHIKLMNPQRSTVWYAC"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_receipt() -> dict[str, Any]:
    receipt = make_structural_validation_receipt(
        raw_id="stage1-live-1",
        pdb_id="1BJ1",
        source_structure_path=STRUCTURE,
        source_structure_sha256=sha256_file(STRUCTURE),
        target_chains=["H", "L"],
        partner_chains=["V", "W"],
        author_chain="H",
        author_residue_number=31,
        author_insertion_code="",
        wt_aa="N",
        validation_timestamp_utc="2026-11-28T00:00:00Z",
    )
    return receipt


def _candidate(receipt: dict[str, Any], **overrides: Any) -> SimpleNamespace:
    metadata = {
        "candidate_id": "stage1-live-candidate",
        "require_structural_receipt": True,
        "raw_id": receipt["raw_id"],
        "pdb_id": receipt["pdb_id"],
        "source_structure_path": receipt["source_structure_path"],
        "source_structure_sha256": receipt["source_structure_sha256"],
        "author_chain": receipt["author_chain"],
        "author_residue_number": receipt["author_residue_number"],
        "author_insertion_code": receipt["author_insertion_code"],
        "wt": receipt["wt_aa"],
        "target_chains": ["H", "L"],
        "partner_chains": ["V", "W"],
    }
    metadata.update(overrides)
    metadata["p4_target_evidence"] = {
        "status": "success",
        "target_structure_id": "9SYA",
        "target_geometry_score_mean": 1.0,
        "hotspot_distances_A_mean": {"Arg203": 4.0, "Arg205": 5.0},
        "target_chain_assignment_valid": True,
        "structural_validation_receipt": metadata.pop(
            "structural_validation_receipt", receipt
        ),
    }
    metadata["p4_reliability"] = {
        "feature_dimension": 410,
        "uncertainty": 0.25,
        "calibration_status": "calibrated",
        "applicability_domain_status": "in_domain",
        "validation_split_unit": "family",
    }
    metadata["p4_epistasis_evidence"] = {
        "predicted_delta_epsilon": -0.1,
        "epistasis_model_sha256": "a" * 64,
        "validation_family_count": 19,
        "validation_split_unit": "family",
    }
    return SimpleNamespace(sequence=SEQUENCE, metadata=metadata)


def evaluate_integration_cases() -> list[dict[str, Any]]:
    base = valid_receipt()
    swapped = {
        **base,
        "target_chains": ["V", "W"],
        "partner_chains": ["H", "L"],
        "canonical_split": "target:V,W|partner:H,L",
    }
    swapped["receipt_sha256"] = structural_receipt_sha256(swapped)
    cases = [
        ("valid_receipt_live_caller", _candidate(base), "ELIGIBLE_FOR_MULTI_OBJECTIVE_REVIEW"),
        (
            "invalid_chain_partition",
            _candidate(base, structural_validation_receipt=swapped),
            "ABSTAIN",
        ),
        (
            "changed_structure_hash",
            _candidate(base, structural_validation_receipt={
                **base,
                "source_structure_sha256": "0" * 64,
            }),
            "ABSTAIN",
        ),
        ("candidate_receipt_identity_mismatch", _candidate(base, wt="A"), "ABSTAIN"),
        (
            "invalid_receipt_no_scalar_fitness",
            _candidate(base, structural_validation_receipt={
                **base,
                "source_structure_sha256": "0" * 64,
            }),
            "ABSTAIN",
        ),
    ]
    rows = []
    for scenario, candidate, expected in cases:
        result = adjudicate_candidate_objects([candidate])[0]
        rows.append({
            "scenario_id": scenario,
            "expected_decision": expected,
            "actual_decision": result["decision"],
            "classification_correct": result["decision"] == expected,
            "target_valid": result.get("target_optimization", {}).get("valid"),
            "receipt_status": result.get("target_optimization", {}).get("receipt_status"),
            "error_code": result.get("target_optimization", {}).get("error_code"),
            "scalar_fitness_generated": result.get("scalar_fitness_generated"),
            "adaptive_policy_update_permitted": False,
        })

    # Preserve the original legacy candidate workflow as an explicit control.
    legacy = SimpleNamespace(
        sequence=SEQUENCE,
        metadata={
            "candidate_id": "stage1-legacy-control",
            "p4_target_evidence": {
                "status": "success",
                "target_structure_id": "9SYA",
                "target_geometry_score_mean": 1.0,
                "hotspot_distances_A_mean": {"Arg203": 4.0, "Arg205": 5.0},
            },
        },
    )
    legacy_result = adjudicate_candidate_objects([legacy])[0]
    rows.append({
        "scenario_id": "original_valid_candidate_workflow",
        "expected_decision": "ABSTAIN",
        "actual_decision": legacy_result["decision"],
        "classification_correct": legacy_result["decision"] == "ABSTAIN",
        "target_valid": legacy_result["target_optimization"]["valid"],
        "receipt_status": legacy_result["target_optimization"].get("receipt_status"),
        "error_code": None,
        "scalar_fitness_generated": legacy_result["scalar_fitness_generated"],
        "adaptive_policy_update_permitted": False,
    })
    return rows


def run_closure(output_dir: str | Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output_dir = Path(output_dir).expanduser().resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
    rows = evaluate_integration_cases()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=".stage1-closure.", dir=output_dir.parent))
    try:
        results_path = temp_dir / "integration_test_results.csv"
        with results_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report = {
            "status": "PASS" if all(row["classification_correct"] for row in rows) else "BLOCKED",
            "gate_source_path": str(GATE_SOURCE),
            "gate_source_sha256": sha256_file(GATE_SOURCE),
            "live_caller": "adjudicate_candidate_objects",
            "production_search_run": False,
            "receipt_structure_fixture": str(STRUCTURE),
            "receipt_structure_sha256": sha256_file(STRUCTURE),
            "integration_case_count": len(rows),
            "integration_cases": rows,
            "remaining_gap": "This closure exercises the real caller with a benign fixture; it does not run the full production search or provide a receipt producer for every live optimizer candidate.",
        }
        report_path = temp_dir / "stage1_integration_closure.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest = {
            "status": report["status"],
            "stage": "Stage 1 integration closure",
            "gate_source_path": str(GATE_SOURCE),
            "gate_source_sha256": sha256_file(GATE_SOURCE),
            "test_source_path": str(TEST_SOURCE),
            "test_source_sha256": sha256_file(TEST_SOURCE) if TEST_SOURCE.is_file() else None,
            "structure_fixture_path": str(STRUCTURE),
            "structure_fixture_sha256": sha256_file(STRUCTURE),
            "output_files": ["integration_test_results.csv", "stage1_integration_closure.json", "stage1_integration_manifest.json"],
            "integration_case_count": len(rows),
            "full_production_search_run": False,
        }
        manifest_path = temp_dir / "stage1_integration_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if output_dir.exists():
            raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
        os.replace(temp_dir, output_dir)
        return manifest
    except Exception:
        if temp_dir.exists():
            for child in temp_dir.iterdir():
                child.unlink()
            temp_dir.rmdir()
        raise


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run_closure(args.output_dir), indent=2, sort_keys=True))
