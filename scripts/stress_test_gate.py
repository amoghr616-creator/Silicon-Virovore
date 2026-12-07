
#!/usr/bin/env python3
"""
AmphiMize Evidence Gate Stress Test v1

Evaluates:
  - 50 valid parent records
  - 7 controlled corruptions per parent
  - PASS / REJECT / ABSTAIN / ERROR decisions
  - Overall and per-class FAR / FRR
  - Parent-PDB-clustered bootstrap intervals

Input:
  JSONL records using the canonical schema described below.

Adapter:
  A Python callable accepting one record dictionary and returning:
      "PASS"
      "REJECT"
      "ABSTAIN"
  or:
      {"status": "PASS", "reason_code": "..."}

Example:
  python scripts/stress_test_gate.py \
      --records data/gate_stress_parents.jsonl \
      --adapter amphimize_gate_adapter:evaluate \
      --out results/evidence_gate_v1 \
      --bootstrap 10000
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib
import json
import random
import statistics
import sys

from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

CORRUPTIONS = [
    "wrong_chain",
    "candidate_mismatch",
    "wt_conflict",
    "numbering_offset",
    "missing_atoms",
    "stale_hash",
    "invalid_receipt",
]

VALID_DECISIONS = {"PASS", "REJECT", "ABSTAIN", "ERROR"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_nested(data: dict, path: tuple[str, ...]) -> Any:
    current = data
    for key in path:
        current = current[key]
    return current


def require_schema(record: dict) -> None:
    """Validate the canonical input representation."""

    required = [
        ("record_id",),
        ("parent_id",),
        ("target_spec", "partner_chains"),
        ("target_spec", "candidate_sequence"),
        ("mutation_context", "candidate_sequence"),
        ("mutation_context", "wt_aa"),
        ("mutation_context", "chain_id"),
        ("mutation_context", "auth_seq_id"),
        ("mutation_context", "insertion_code"),
        ("structure", "sha256"),
        ("structure", "atoms"),
        ("required_atoms",),
        ("receipts", "structure"),
    ]

    for path in required:
        try:
            get_nested(record, path)
        except (KeyError, TypeError):
            raise ValueError(
                f"Record {record.get('record_id', '<unknown>')} "
                f"is missing required field: {'.'.join(path)}"
            )

    if not isinstance(record["target_spec"]["partner_chains"], list):
        raise ValueError("target_spec.partner_chains must be a list")

    if not isinstance(record["structure"]["atoms"], list):
        raise ValueError("structure.atoms must be a list")

    sequence = record["mutation_context"]["candidate_sequence"]
    if not sequence or any(aa not in AMINO_ACIDS for aa in sequence):
        raise ValueError("Invalid canonical candidate sequence")

    wt = record["mutation_context"]["wt_aa"]
    if wt not in AMINO_ACIDS:
        raise ValueError(f"Invalid wild-type amino acid: {wt}")

    if not isinstance(record["mutation_context"]["auth_seq_id"], int):
        raise ValueError("auth_seq_id must be an integer")


def load_records(path: Path, expected_parents: int) -> list[dict]:
    records = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            require_schema(record)
            records.append(record)

    parent_ids = [r["parent_id"] for r in records]

    if len(parent_ids) != len(set(parent_ids)):
        raise ValueError("Each parent_id must appear exactly once in input")

    if expected_parents and len(records) != expected_parents:
        raise ValueError(
            f"Expected {expected_parents} parents; found {len(records)}. "
            "Use --expected-parents 0 to accept the available count."
        )

    if not records:
        raise ValueError("No parent records were loaded")

    return records


def change_amino_acid(sequence: str) -> str:
    if not sequence:
        raise ValueError("Cannot corrupt an empty sequence")

    original = sequence[0]
    replacement = next(aa for aa in AMINO_ACIDS if aa != original)

    return replacement + sequence[1:]


def corrupt_record(parent: dict, corruption: str) -> dict:
    """Return a deep-copied record with one controlled corruption."""

    record = copy.deepcopy(parent)
    record["record_id"] = (
        f'{parent["parent_id"]}__{corruption}'
    )

    context = record["mutation_context"]
    structure = record["structure"]

    if corruption == "wrong_chain":
        record["target_spec"]["partner_chains"] = [
            "__INVALID_CHAIN__"
        ]

    elif corruption == "candidate_mismatch":
        record["target_spec"]["candidate_sequence"] = (
            change_amino_acid(
                record["target_spec"]["candidate_sequence"]
            )
        )

    elif corruption == "wt_conflict":
        wt = context["wt_aa"]
        context["wt_aa"] = next(
            aa for aa in AMINO_ACIDS if aa != wt
        )

    elif corruption == "numbering_offset":
        context["auth_seq_id"] += 1

    elif corruption == "missing_atoms":
        chain = context["chain_id"]
        residue = context["auth_seq_id"]
        insertion = context["insertion_code"]

        required = set(record["required_atoms"])

        matching_indices = [
            i for i, atom in enumerate(structure["atoms"])
            if atom.get("chain_id") == chain
            and atom.get("auth_seq_id") == residue
            and atom.get("insertion_code", "") == insertion
            and atom.get("atom_name") in required
        ]

        if not matching_indices:
            raise ValueError(
                f'{parent["parent_id"]}: no required atoms at '
                "the mapped residue to remove"
            )

        # Remove one required atom, not the entire residue.
        del structure["atoms"][matching_indices[0]]

    elif corruption == "stale_hash":
        structure["sha256"] = "0" * 64

    elif corruption == "invalid_receipt":
        receipt = record["receipts"]["structure"]

        if "valid" in receipt:
            receipt["valid"] = False
        elif "digest" in receipt:
            receipt["digest"] = "0" * 64
        else:
            raise ValueError(
                f'{parent["parent_id"]}: structure receipt needs '
                "a valid or digest field for this corruption"
            )

    else:
        raise ValueError(f"Unknown corruption: {corruption}")

    return record


def load_adapter(spec: str) -> Callable[[dict], Any]:
    """Load module:function from the command line."""

    if ":" not in spec:
        raise ValueError(
            "Adapter must use module:function syntax"
        )

    module_name, function_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    function = getattr(module, function_name)

    if not callable(function):
        raise TypeError(f"{spec} is not callable")

    return function


def normalize_decision(result: Any) -> tuple[str, str]:
    if isinstance(result, str):
        status = result.upper()
        reason = ""
    elif isinstance(result, dict):
        status = str(
            result.get("status", result.get("decision", "ERROR"))
        ).upper()
        reason = str(result.get("reason_code", ""))
    else:
        return "ERROR", "INVALID_ADAPTER_RETURN_TYPE"

    if status not in VALID_DECISIONS:
        return "ERROR", f"UNKNOWN_DECISION:{status}"

    return status, reason


def evaluate(adapter: Callable[[dict], Any],
             record: dict) -> tuple[str, str]:
    try:
        result = adapter(copy.deepcopy(record))
        return normalize_decision(result)
    except Exception as exc:
        # Exceptions are not silently counted as successful abstentions.
        return "ERROR", f"{type(exc).__name__}:{exc}"


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)

    if not values:
        raise ValueError("Cannot calculate percentile of empty list")

    position = (len(values) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower

    return (
        values[lower] * (1 - fraction)
        + values[upper] * fraction
    )


def clustered_bootstrap(
    rows: list[dict],
    outcome_fn: Callable[[list[dict]], float],
    iterations: int,
    seed: int,
) -> dict:
    """
    Resample parent structures, retaining all associated records.

    This avoids treating the 7 variants of one parent as
    independent structural observations.
    """

    grouped = defaultdict(list)

    for row in rows:
        grouped[row["parent_id"]].append(row)

    parents = sorted(grouped)

    if len(parents) < 2:
        return {
            "estimate": outcome_fn(rows),
            "ci_95": None,
            "parent_count": len(parents),
            "warning": "Too few independent parent clusters"
        }

    estimate = outcome_fn(rows)
    rng = random.Random(seed)
    draws = []

    for _ in range(iterations):
        sampled_rows = []

        for _ in parents:
            selected_parent = rng.choice(parents)
            sampled_rows.extend(grouped[selected_parent])

        draws.append(outcome_fn(sampled_rows))

    return {
        "estimate": estimate,
        "ci_95": [
            percentile(draws, 0.025),
            percentile(draws, 0.975)
        ],
        "parent_count": len(parents),
        "bootstrap_iterations": iterations,
        "bootstrap_seed": seed
    }


def false_acceptance_rate(rows: list[dict]) -> float:
    invalid = [r for r in rows if r["expected"] == "INVALID"]

    if not invalid:
        return float("nan")

    return sum(r["decision"] == "PASS" for r in invalid) / len(invalid)


def false_rejection_rate(rows: list[dict]) -> float:
    valid = [r for r in rows if r["expected"] == "VALID"]

    if not valid:
        return float("nan")

    return sum(r["decision"] != "PASS" for r in valid) / len(valid)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    fields = list(rows[0].keys())

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-parents", type=int, default=50)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261207)

    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    parents = load_records(
        args.records,
        args.expected_parents
    )

    adapter = load_adapter(args.adapter)

    results = []

    for parent in parents:
        valid_record = copy.deepcopy(parent)

        valid_record["record_id"] = (
            f'{parent["parent_id"]}__valid'
        )

        valid_status, valid_reason = evaluate(
            adapter, valid_record
        )

        results.append({
            "record_id": valid_record["record_id"],
            "parent_id": parent["parent_id"],
            "corruption": "none",
            "expected": "VALID",
            "decision": valid_status,
            "reason_code": valid_reason,
        })

        for corruption in CORRUPTIONS:
            corrupted = corrupt_record(parent, corruption)

            status, reason = evaluate(adapter, corrupted)

            results.append({
                "record_id": corrupted["record_id"],
                "parent_id": parent["parent_id"],
                "corruption": corruption,
                "expected": "INVALID",
                "decision": status,
                "reason_code": reason,
            })

    valid_rows = [
        r for r in results if r["expected"] == "VALID"
    ]

    invalid_rows = [
        r for r in results if r["expected"] == "INVALID"
    ]

    far = false_acceptance_rate(results)
    frr = false_rejection_rate(results)

    per_class = []

    for corruption in CORRUPTIONS:
        group = [
            r for r in invalid_rows
            if r["corruption"] == corruption
        ]

        per_class.append({
            "corruption": corruption,
            "n": len(group),
            "false_acceptances": sum(
                r["decision"] == "PASS" for r in group
            ),
            "FAR": sum(
                r["decision"] == "PASS" for r in group
            ) / len(group),
            "abstentions": sum(
                r["decision"] == "ABSTAIN" for r in group
            ),
            "rejections": sum(
                r["decision"] == "REJECT" for r in group
            ),
            "errors": sum(
                r["decision"] == "ERROR" for r in group
            ),
        })

    overall = {
        "parent_count": len(parents),
        "total_records": len(results),
        "valid_records": len(valid_rows),
        "invalid_records": len(invalid_rows),
        "overall_FAR": far,
        "overall_FRR": frr,
        "valid_PASS": sum(
            r["decision"] == "PASS" for r in valid_rows
        ),
        "invalid_PASS": sum(
            r["decision"] == "PASS" for r in invalid_rows
        ),
        "abstentions": sum(
            r["decision"] == "ABSTAIN" for r in results
        ),
        "errors": sum(
            r["decision"] == "ERROR" for r in results
        ),
        "interpretation": (
            "Only PASS counts as acceptance. REJECT, ABSTAIN, "
            "and ERROR all count as non-acceptance. Errors are "
            "reported separately and must not be described as "
            "successful abstentions."
        ),
    }

    bootstrap_far = clustered_bootstrap(
        invalid_rows,
        false_acceptance_rate,
        args.bootstrap,
        args.seed,
    )

    bootstrap_frr = clustered_bootstrap(
        valid_rows,
        false_rejection_rate,
        args.bootstrap,
        args.seed + 1,
    )

    bootstrap_results = {
        "FAR": bootstrap_far,
        "FRR": bootstrap_frr,
        "resampling_unit": "parent structure",
        "interval": "percentile 95% bootstrap interval",
    }

    write_csv(args.out / "gate_stress_records.csv", results)
    write_csv(args.out / "per_corruption_metrics.csv", per_class)

    (args.out / "gate_stress_summary.json").write_text(
        json.dumps(overall, indent=2),
        encoding="utf-8"
    )

    (args.out / "parent_cluster_bootstrap.json").write_text(
        json.dumps(bootstrap_results, indent=2),
        encoding="utf-8"
    )

    manifest = {
        "input_records_sha256": sha256_file(args.records),
        "random_seed": args.seed,
        "bootstrap_iterations": args.bootstrap,
        "parent_count": len(parents),
        "corruption_classes": CORRUPTIONS,
        "outputs": {},
    }

    for filename in [
        "gate_stress_records.csv",
        "per_corruption_metrics.csv",
        "gate_stress_summary.json",
        "parent_cluster_bootstrap.json",
    ]:
        manifest["outputs"][filename] = sha256_file(
            args.out / filename
        )

    (args.out / "manifest.sha256.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(overall, indent=2))
    print(f"\nResults written to: {args.out.resolve()}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        raise SystemExit(1)

