#!/usr/bin/env python3
"""Grand Protocol v1, Module 4 readiness audit.

This module deliberately emits a BLOCKED report when real ARISE selection
histories and an exact experimental crosswalk are unavailable. It never turns
hotspot classifiers or generic search logs into ARISE selection claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "prototype4" / "results" / "phase6" / "grand_protocol_v1" / "module4_arise_validation"
ARISE_SOURCE_FILES = [
    ROOT / "src" / "population_runner.py",
    ROOT / "src" / "mutation_credit.py",
    ROOT / "src" / "ARISE.py",
]
NON_EQUIVALENT_ARTIFACTS = [
    ROOT / "prototype3" / "results" / "arise_experimental_position_audit" / "metrics.json",
    ROOT / "prototype3" / "results" / "p3_ppikb_grouped_comparison_20261027T212037" / "top20_selection_summary.csv",
]


def classify_experimental_outcome(ddg: float) -> dict[str, bool]:
    """Apply the protocol's separate operational endpoint definitions."""
    value = float(ddg)
    if not value == value or value in {float("inf"), float("-inf")}:
        raise ValueError("NONFINITE_EXPERIMENTAL_DDG")
    return {
        "large_effect_abs_ddG_ge_1": abs(value) >= 1.0,
        "non_destabilizing_ddG_le_0": value <= 0.0,
        "affinity_strengthening_ddG_lt_0": value < 0.0,
        "exact_zero_ddG_eq_0": value == 0.0,
        "destabilizing_ddG_gt_0": value > 0.0,
    }


def exact_mutation_key(record: dict[str, Any]) -> tuple[Any, ...] | None:
    required = ("pdb_id", "author_chain", "author_residue_number", "author_insertion_code", "wt", "mut")
    if any(record.get(field) in (None, "") for field in required):
        return None
    return (
        str(record["pdb_id"]).upper(),
        str(record["author_chain"]).upper(),
        int(record["author_residue_number"]),
        str(record["author_insertion_code"]).strip().upper(),
        str(record["wt"]).upper(),
        str(record["mut"]).upper(),
    )


def exact_mutation_crosswalk(selections: list[dict[str, Any]], experimental: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Crosswalk only exact author-coordinate and mutation identities."""
    indexed: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for record in experimental:
        key = exact_mutation_key(record)
        if key is not None:
            indexed.setdefault(key, []).append(record)
    rows = []
    for selection in selections:
        key = exact_mutation_key(selection)
        matches = indexed.get(key, []) if key is not None else []
        rows.append({
            "selection_id": selection.get("selection_id"),
            "match_status": "matched" if len(matches) == 1 else "ambiguous" if len(matches) > 1 else "unmatched",
            "matched_raw_id": matches[0].get("raw_id") if len(matches) == 1 else None,
            "candidate_match_count": len(matches),
        })
    return rows


def verify_no_heldout_label_leakage(selection_input_fields: set[str], label_fields: set[str]) -> bool:
    overlap = selection_input_fields & label_fields
    if overlap:
        raise ValueError(f"HELDOUT_LABEL_LEAKAGE:{sorted(overlap)}")
    return True


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_readiness() -> dict[str, Any]:
    source_inventory = []
    for path in ARISE_SOURCE_FILES:
        source_inventory.append({
            "path": str(path),
            "sha256": sha256_file(path),
            "exists": path.is_file(),
        })
    artifact_inventory = []
    for path in NON_EQUIVALENT_ARTIFACTS:
        artifact_inventory.append({
            "path": str(path),
            "sha256": sha256_file(path),
            "exists": path.is_file(),
            "accepted_as_arise_selection_history": False,
        })

    missing_prerequisites = [
        "No source-proven selection-history artifact identifies the actual ARISE-selected mutations/residues/windows for the evaluated components.",
        "No exact PDB/author-chain/author-residue/insertion-code crosswalk connects real ARISE selections to the P6 experimental mutation records.",
        "No independent ARISE optimizer trajectory archive with genuine optimizer seeds and identical initial conditions was identified.",
        "No component-held-out ARISE selection records with complete input provenance were identified.",
    ]
    return {
        "status": "BLOCKED",
        "module": "Module 4: ARISE Selection-to-Experiment Validation",
        "arise_implementation_identified": True,
        "arise_implementation_description": "MutationCreditARISE learns position probabilities from explicitly validated parent-child structural rewards; population_runner.py is the executable integration path.",
        "selection_artifacts_identified": False,
        "trajectory_artifacts_identified": False,
        "missing_prerequisites": missing_prerequisites,
        "analysis_script_path": str(Path(__file__).resolve()),
        "analysis_script_sha256": sha256_file(Path(__file__).resolve()),
        "source_inventory": source_inventory,
        "non_equivalent_existing_artifacts": artifact_inventory,
        "selection_metrics_status": "BLOCKED",
        "selection_stability_status": "NOT_TESTED",
        "interpretation": "The implementation exists, but the repository does not provide the provenance-complete ARISE selection histories required for a defensible selection-to-experiment analysis. No substitute hotspot or PPIKB artifact is treated as an ARISE selection.",
        "limitations": [
            "No Module 4 biological or experimental selection claim is made.",
            "Operational hotspot labels and prior PPIKB position audits are not ARISE selection histories.",
            "A future run must preserve held-out label isolation and exact author-coordinate identity mapping.",
        ],
    }


def _write_json(path: Path, value: Any) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    temp = Path(name)
    try:
        temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def run_module4(output_dir: str | Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    output_dir = Path(output_dir).expanduser().resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(f"OUTPUT_ALREADY_EXISTS:{output_dir}")
    report = discover_readiness()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    try:
        _write_json(output_dir / "module4_readiness_report.json", report)
        return report
    except Exception:
        # Only remove the directory created by this invocation, never an
        # existing output or any historical result.
        if output_dir.exists():
            for child in output_dir.iterdir():
                child.unlink()
            output_dir.rmdir()
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Grand Protocol v1 Module 4 readiness audit")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_module4(args.output_dir)
    print(json.dumps({"status": report["status"], "reason": report["missing_prerequisites"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
