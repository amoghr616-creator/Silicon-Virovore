#!/usr/bin/env python3
"""Run one real candidate through Stage 1 evidence -> structural features -> M3.

This is a software integration smoke test using the TEST_ONLY 1A3N hemoglobin
assembly evidence bundle. It is not peptide-ligand or HERV-K binding evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

# Make project imports independent of the caller working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(REPO_ROOT))

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

from src.mutation_context import MutationContextLedger, SINGLE_SUBSTITUTION
from src.mutation_credit import generate_position_weighted_population
from src.p4_integrated_gate import verify_structural_validation_receipt
from src.p4_live_m2m3_adapter import LiveAssessmentLedger, LiveM2M3Adapter
from src.population_runner import generate_candidates
from src.target_spec import TargetSpec, TargetSubunitSpec, sha256_file
from src.target_structural_ingestion import (
    extract_target_mutation_features,
    verify_target_mutation_receipt,
    with_derived_chain_residue_crosswalk,
)

CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")
GENERATION = 1


def _as_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [str(item) for item in (value or [])]


def read_author_chain_sequences(path: Path) -> dict[str, str]:
    """Read author-chain polymer sequences from the actual mmCIF file."""
    data = MMCIF2Dict(str(path))

    def column(key: str) -> list[str]:
        raw = data.get(key, [])
        return [str(raw)] if isinstance(raw, str) else [str(value) for value in raw]

    chain_key = "_pdbx_poly_seq_scheme.pdb_strand_id"
    seq_key = "_pdbx_poly_seq_scheme.seq_id"
    mon_key = "_pdbx_poly_seq_scheme.mon_id"
    chains, positions, components = column(chain_key), column(seq_key), column(mon_key)
    if not chains or not (len(chains) == len(positions) == len(components)):
        raise ValueError("1A3N mmCIF polymer sequence columns are missing or inconsistent")

    rows: dict[str, dict[int, str]] = {}
    for chain, raw_pos, component in zip(chains, positions, components):
        chain = chain.strip()
        if not chain or chain in {".", "?"}:
            continue
        try:
            position = int(raw_pos)
        except ValueError as exc:
            raise ValueError(f"Invalid polymer index {raw_pos!r} for chain {chain}") from exc
        aa = seq1(component.strip().upper(), custom_map={"MSE": "M"})
        if len(aa) != 1 or aa not in CANONICAL:
            raise ValueError(f"Noncanonical component {component!r} in chain {chain}")
        prior = rows.setdefault(chain, {}).get(position)
        if prior is not None and prior != aa:
            raise ValueError(f"Conflicting polymer residues at {chain}:{position}")
        rows[chain][position] = aa

    result: dict[str, str] = {}
    for chain, residue_map in rows.items():
        ordered = sorted(residue_map)
        if ordered != list(range(1, len(ordered) + 1)):
            raise ValueError(f"Non-contiguous polymer sequence indices in chain {chain}")
        result[chain] = "".join(residue_map[index] for index in ordered)
    return result


def build_spec(bundle: dict[str, Any], structure_path: Path) -> TargetSpec:
    identity = bundle["candidate_identity"]
    sequences = read_author_chain_sequences(structure_path)
    target_chains = tuple(_as_list(identity["target_chains"]))
    partner_chains = tuple(_as_list(identity["partner_chains"]))
    if not {"A", "B", "C", "D"}.issubset(sequences):
        raise ValueError("Expected author chains A/B/C/D in the 1A3N structure")
    actual_hash = sha256_file(structure_path)
    expected_hash = str(identity["source_structure_sha256"]).lower()
    if actual_hash != expected_hash:
        raise ValueError("1A3N structure SHA-256 does not match the saved Stage 1 evidence bundle")

    spec = TargetSpec(
        target_id=str(bundle["target_id"]),
        target_sequence=None,
        structure_path=structure_path.resolve(),
        structure_sha256=actual_hash,
        structure_source_method="experimental",
        target_chains=target_chains,
        partner_chains=partner_chains,
        target_subunits=(
            TargetSubunitSpec("alpha", sequences["A"], ("A",)),
            TargetSubunitSpec("beta", sequences["B"], ("B",)),
        ),
    )
    return with_derived_chain_residue_crosswalk(spec)


def find_deterministic_seed(parent: str, position_zero_based: int, max_seed: int = 50000) -> tuple[int, str]:
    """Find a generator seed producing exactly one substitution at the receipt site."""
    mutation_rate = 1.0 / len(parent)
    for candidate_seed in range(max_seed):
        # generate_candidates() adds generation*1_000_003 on its first batch.
        generated = generate_position_weighted_population(
            parent,
            pop_size=1,
            mutation_rate=mutation_rate,
            probabilities=None,
            seed=candidate_seed + GENERATION * 1_000_003,
        )
        if len(generated) != 1:
            continue
        child = str(generated[0]).upper()
        differences = [i for i, (a, b) in enumerate(zip(parent, child)) if a != b]
        if (
            len(child) == len(parent)
            and differences == [position_zero_based]
            and child[position_zero_based] in CANONICAL
            and child[position_zero_based] != parent[position_zero_based]
        ):
            return candidate_seed, child
    raise RuntimeError(
        f"Could not find a one-substitution generator seed at zero-based position {position_zero_based}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--evidence-bundle",
        default="results/phase6/real_heteromer_1a3n_targetspec_v3/1a3n_stage1_evidence_bundle_TEST_ONLY.json",
    )
    parser.add_argument(
        "--structure",
        default="prototype4/data/structures/heteromeric/1a3n.cif",
    )
    parser.add_argument(
        "--output-dir",
        default="results/phase6/live_m3_1a3n_smoke_v1",
    )
    args = parser.parse_args()

    bundle_path = Path(args.evidence_bundle).resolve()
    structure_path = Path(args.structure).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite smoke-test output: {output_dir}")

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if bundle.get("test_only") is not True or bundle.get("not_peptide_binding_evidence") is not True:
        raise ValueError("Expected the explicitly TEST_ONLY 1A3N evidence bundle")

    base_identity = dict(bundle["candidate_identity"])
    receipt = dict(bundle["structural_receipt"])
    expected_hash = str(base_identity["source_structure_sha256"]).lower()
    if str(receipt.get("source_structure_sha256", "")).lower() != expected_hash:
        raise ValueError("Receipt and candidate identity structure hashes differ")

    # The persisted stage1_verification block is a verification summary and,
    # by schema, does not necessarily duplicate the receipt_sha256 field. The
    # receipt's own digest is checked independently by the authoritative gate
    # below. Compare a summary digest only when a producer explicitly supplies it.
    stage1_summary = bundle.get("stage1_verification", {})
    if stage1_summary.get("valid") is not True or stage1_summary.get("status") != "PASS":
        raise ValueError("Evidence bundle does not record a successful Stage 1 verification")
    summary_structure_hash = stage1_summary.get("source_structure_sha256")
    if summary_structure_hash is not None and str(summary_structure_hash).lower() != expected_hash:
        raise ValueError("Stage 1 summary and candidate identity structure hashes differ")
    summary_receipt_hash = stage1_summary.get("receipt_sha256")
    if summary_receipt_hash is not None and str(summary_receipt_hash).lower() != str(receipt.get("receipt_sha256", "")).lower():
        raise ValueError("Optional Stage 1 summary receipt hash differs from saved receipt")
    if not receipt.get("receipt_sha256"):
        raise ValueError("Saved Stage 1 receipt is missing its digest")

    stage1 = verify_structural_validation_receipt(receipt, base_identity)
    if not stage1.get("valid") or stage1.get("status") != "PASS":
        raise RuntimeError(f"Saved Stage 1 receipt no longer verifies: {stage1}")

    spec = build_spec(bundle, structure_path)
    sequence_position_1based = int(bundle["sequence_position_1based"])
    position_zero_based = sequence_position_1based - 1
    resolution_identity = dict(base_identity)
    target_check = verify_target_mutation_receipt(
        spec,
        receipt=receipt,
        candidate_record=resolution_identity,
        sequence_position_1based=sequence_position_1based,
    )
    if not target_check.get("valid") or target_check.get("status") != "PASS":
        raise RuntimeError(f"TargetSpec receipt verification failed: {target_check}")

    # Explicit negative controls: changed WT and changed target partition must fail.
    bad_wt = dict(resolution_identity)
    bad_wt["wt_aa"] = "A" if str(bad_wt["wt_aa"]) != "A" else "G"
    bad_wt_result = verify_target_mutation_receipt(
        spec, receipt=receipt, candidate_record=bad_wt,
        sequence_position_1based=sequence_position_1based,
    )
    if bad_wt_result.get("valid") or bad_wt_result.get("status") == "PASS":
        raise AssertionError("Negative control failed: mismatched WT was accepted")

    bad_partition = dict(resolution_identity)
    bad_partition["partner_chains"] = ["A"]
    bad_partition_result = verify_target_mutation_receipt(
        spec, receipt=receipt, candidate_record=bad_partition,
        sequence_position_1based=sequence_position_1based,
    )
    if bad_partition_result.get("valid") or bad_partition_result.get("status") == "PASS":
        raise AssertionError("Negative control failed: mismatched target/partner partition was accepted")

    full_chain_sequence = read_author_chain_sequences(structure_path)[str(base_identity["author_chain"])]
    if len(full_chain_sequence) < sequence_position_1based:
        raise ValueError("Receipt position is outside the mapped target-chain sequence")
    if full_chain_sequence[position_zero_based] != str(base_identity["wt_aa"]).upper():
        raise ValueError("Stage 1 WT residue does not match selected target-chain sequence")

    # The native peptide evaluator intentionally accepts exactly 21 residues.
    # Use the 21-residue target-chain window ending at the verified author site;
    # do not relax or bypass the production sequence-length contract.
    peptide_length = 21
    window_start_zero_based = position_zero_based - (peptide_length - 1)
    if window_start_zero_based < 0:
        raise ValueError(
            f"Target site {sequence_position_1based} is too close to the N-terminus "
            f"for a {peptide_length}-residue window ending at the site"
        )
    parent = full_chain_sequence[window_start_zero_based:position_zero_based + 1]
    local_position_zero_based = position_zero_based - window_start_zero_based
    if len(parent) != peptide_length or local_position_zero_based != peptide_length - 1:
        raise RuntimeError("Failed to construct the exact 21-residue target-chain window")
    occurrences = [i for i in range(len(full_chain_sequence)) if full_chain_sequence.startswith(parent, i)]
    if occurrences != [window_start_zero_based]:
        raise ValueError(
            "The 21-residue parent window does not map uniquely to the selected author chain: "
            f"occurrences={occurrences}"
        )

    seed, expected_child = find_deterministic_seed(parent, local_position_zero_based)
    print(
        f"[INFO] Found deterministic candidate seed={seed}; "
        f"structure position={sequence_position_1based}; "
        f"21-aa window positions={window_start_zero_based + 1}-{sequence_position_1based}; "
        f"candidate position={local_position_zero_based + 1}; "
        f"{parent[local_position_zero_based]}>{expected_child[local_position_zero_based]}"
    )

    def evidence_provider(*, candidate, context, run_id, generation, parent_candidate_id):
        # The 21-aa parent must map uniquely to this exact structure window and site.
        if (
            context.mutation_classification != SINGLE_SUBSTITUTION
            or context.sequence_position_zero_based != local_position_zero_based
            or context.wt_aa != str(base_identity["wt_aa"]).upper()
            or context.parent_sequence != parent
        ):
            return None

        candidate_record = dict(base_identity)
        candidate_record.update({
            "mut_aa": context.mut_aa,
            "mut": context.mut_aa,
            "wt": context.wt_aa,
        })
        extracted = extract_target_mutation_features(
            spec,
            sequence_position_1based=sequence_position_1based,
            receipt=receipt,
            candidate_record=candidate_record,
        )
        if extracted.status != "STRUCTURAL_FEATURES_PASS" or not isinstance(extracted.descriptors, dict):
            raise RuntimeError(
                "Stage 1 passed but structural feature extraction did not: "
                f"{extracted.status}:{extracted.receipt_error_code}:{extracted.reason}"
            )

        identity = dict(candidate_record)
        identity.update({
            "candidate_id": context.candidate_id,
            "parent_candidate_id": context.parent_candidate_id,
            "parent_sequence_sha256": context.parent_sequence_sha256,
            "child_sequence_sha256": context.child_sequence_sha256,
            "sequence_position_zero_based": context.sequence_position_zero_based,
            "target_id": spec.target_id,
            "wt_aa": context.wt_aa,
            "mut_aa": context.mut_aa,
        })
        features = dict(extracted.descriptors)
        features.update({
            "feature_status": "PASS",
            "target_id": spec.target_id,
            "pdb_id": str(base_identity["pdb_id"]).upper(),
            "structure_sha256": expected_hash,
            "author_chain": str(base_identity["author_chain"]),
            "author_residue_number": int(base_identity["author_residue_number"]),
            "author_insertion_code": str(base_identity.get("author_insertion_code", "")),
            "wt_aa": context.wt_aa,
            "partner_chain_ids": _as_list(base_identity["partner_chains"]),
        })
        return {
            "candidate_identity": identity,
            "structural_receipt": receipt,
            "structural_features": features,
            "provenance": {
                "provider": "TargetSpec-v3 + verified 1A3N Stage1 bundle",
                "target_id": spec.target_id,
                "descriptor_sha256": extracted.descriptor_sha256,
                "receipt_sha256": receipt["receipt_sha256"],
                "test_scope": "protein-assembly interface; TEST_ONLY; not peptide-binding evidence",
            },
        }

    adapter = LiveM2M3Adapter(fit_id="live-m3-1a3n-smoke-v1")
    assessment_ledger = LiveAssessmentLedger()
    context_ledger = MutationContextLedger()
    root_id = "live-m3-1a3n-smoke:root"
    candidates = generate_candidates(
        parent,
        population_size=1,
        mutation_rate=1.0 / len(parent),
        arise_enabled=False,
        cache_enabled=False,
        mutation_guidance_mode="uniform_matched",
        generation=GENERATION,
        run_id="live-m3-1a3n-smoke",
        random_seed=seed,
        enable_mutation_context=True,
        parent_candidate_id=root_id,
        mutation_context_ledger=context_ledger,
        live_m2m3_adapter=adapter,
        live_assessment_ledger=assessment_ledger,
        live_structural_evidence_provider=evidence_provider,
    )

    if len(candidates) != 1 or len(assessment_ledger.records) != 1:
        raise RuntimeError("Expected exactly one generated candidate and one live assessment")
    candidate = candidates[0]
    context = candidate.metadata.get("mutation_context", {})
    assessment = assessment_ledger.records[0]
    if candidate.sequence != expected_child:
        raise RuntimeError("Generated sequence differs from the deterministic seed-search sequence")
    if assessment.m3_status != "M3_PASS" or assessment.structure_receipt_status != "PASS":
        raise RuntimeError(
            f"End-to-end M3 smoke did not PASS: m3={assessment.m3_status}; "
            f"receipt={assessment.structure_receipt_status}; reason={assessment.reason}"
        )

    output_dir.mkdir(parents=True)
    report = {
        "schema_version": "amphimize-live-m3-smoke-v1",
        "test_scope": "1A3N hemoglobin protein-assembly interface; software integration only",
        "not_peptide_binding_evidence": True,
        "not_hervk_validation": True,
        "stage1_receipt_status": stage1["status"],
        "stage1_receipt_sha256": receipt["receipt_sha256"],
        "structure_sha256": expected_hash,
        "target_id": spec.target_id,
        "candidate_id": assessment.candidate_id,
        "parent_candidate_id": assessment.parent_candidate_id,
        "parent_sequence_sha256": assessment.parent_sequence_sha256,
        "child_sequence_sha256": assessment.child_sequence_sha256,
        "structure_sequence_position_1based": sequence_position_1based,
        "candidate_sequence_length": len(parent),
        "candidate_sequence_position_1based": local_position_zero_based + 1,
        "candidate_window_start_structure_position_1based": window_start_zero_based + 1,
        "candidate_window_end_structure_position_1based": sequence_position_1based,
        "wt_aa": parent[local_position_zero_based],
        "mut_aa": expected_child[local_position_zero_based],
        "m2_status": assessment.m2_status,
        "m2_prediction": assessment.m2_prediction,
        "m3_status": assessment.m3_status,
        "m3_prediction": assessment.m3_prediction,
        "structure_receipt_status": assessment.structure_receipt_status,
        "structure_descriptor_sha256": assessment.structure_descriptor_sha256,
        "identity_negative_controls": {
            "wrong_wt_abstained": True,
            "wrong_partition_abstained": True,
            "wrong_wt_error": bad_wt_result.get("error_code"),
            "wrong_partition_error": bad_partition_result.get("error_code"),
        },
        "provider_provenance": candidate.metadata.get("live_structural_evidence_provenance", {}),
        "assessment_provenance": assessment.provenance,
    }
    report_path = output_dir / "live_m3_1a3n_smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    print(f"\n[PASS] Generated candidate reached {assessment.m3_status}; report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
