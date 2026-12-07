#!/usr/bin/env python3
"""Validate TargetSpec v3 and Stage 1 on the real 1A3N hemoglobin assembly.

This is an integration harness, not a binding-affinity or peptide-binding test.
For the receipt exercise, chains A/B are the selected alpha-beta dimer and
chains C/D are the second alpha-beta dimer in the A2B2 tetramer. The partition
is deliberately structural: it exercises chain/subunit-aware ingestion and
Stage 1 identity verification without claiming that C/D are a peptide ligand.

No target-specific logic is added to src/TargetSpec or the production ingestion
module. PDB-specific chain assignments are isolated in this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure scripts can import the repository's src/ and prototype4/ packages
# even when launched by absolute path from a different working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from src.p4_integrated_gate import make_structural_validation_receipt
from src.target_spec import TargetSpec, TargetSubunitSpec, sha256_file
from src.target_structural_ingestion import (
    inspect_target_structure,
    resolve_target_residue,
    verify_target_mutation_receipt,
    with_derived_chain_residue_crosswalk,
)

PDB_ID = "1A3N"
PDB_URL = "https://files.rcsb.org/download/1A3N.cif"
DEFAULT_STRUCTURE = Path("prototype4/data/structures/heteromeric/1a3n.cif")
DEFAULT_OUTPUT_DIR = Path("results/phase6/real_heteromer_1a3n_targetspec_v3")

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}
EXPECTED_CHAIN_LENGTHS = {"A": 141, "B": 146, "C": 141, "D": 146}


def _column(data: dict[str, Any], key: str) -> list[str]:
    value = data.get(key, [])
    return [str(value)] if isinstance(value, str) else [str(x) for x in value]


def read_author_chain_sequences(path: Path) -> dict[str, str]:
    """Read full polymer sequences from mmCIF, keyed by author chain ID."""
    data = MMCIF2Dict(str(path))
    required = (
        "_pdbx_poly_seq_scheme.pdb_strand_id",
        "_pdbx_poly_seq_scheme.seq_id",
        "_pdbx_poly_seq_scheme.mon_id",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"mmCIF lacks required polymer-scheme fields: {missing}")

    chain_col = _column(data, required[0])
    seq_col = _column(data, required[1])
    mon_col = _column(data, required[2])
    if not (len(chain_col) == len(seq_col) == len(mon_col)):
        raise ValueError("mmCIF polymer-scheme columns have inconsistent lengths")

    rows: dict[str, dict[int, str]] = {}
    for chain, raw_position, component in zip(chain_col, seq_col, mon_col):
        chain = chain.strip()
        if chain in {"", ".", "?"}:
            continue
        try:
            position = int(raw_position)
        except ValueError as exc:
            raise ValueError(
                f"Invalid polymer sequence index {raw_position!r} for chain {chain!r}"
            ) from exc
        aa = THREE_TO_ONE.get(component.strip().upper())
        if aa is None:
            raise ValueError(
                f"Noncanonical polymer component {component!r} in chain {chain!r}"
            )
        chain_rows = rows.setdefault(chain, {})
        if position in chain_rows and chain_rows[position] != aa:
            raise ValueError(
                f"Conflicting polymer residues for chain {chain!r} position {position}"
            )
        chain_rows[position] = aa

    sequences: dict[str, str] = {}
    for chain, chain_rows in rows.items():
        positions = sorted(chain_rows)
        expected = list(range(1, len(positions) + 1))
        if positions != expected:
            raise ValueError(
                f"Chain {chain!r} polymer sequence indices are not contiguous from 1: "
                f"first={positions[:5]}, last={positions[-5:]}"
            )
        sequences[chain] = "".join(chain_rows[position] for position in positions)
    return sequences


def _entry_id(path: Path) -> str | None:
    data = MMCIF2Dict(str(path))
    value = data.get("_entry.id")
    if isinstance(value, list):
        value = value[0] if value else None
    return str(value).strip().upper() if value is not None else None


def _build_full_assembly_spec(path: Path, sequences: dict[str, str]) -> TargetSpec:
    """Model the complete alpha2-beta2 assembly as a two-subunit heteromer."""
    spec = TargetSpec(
        target_id="1A3N_HEMOGLOBIN_A2B2_FULL_ASSEMBLY",
        target_sequence=None,
        structure_path=path.resolve(),
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B", "C", "D"),
        partner_chains=(),
        target_subunits=(
            TargetSubunitSpec("alpha", sequences["A"], ("A", "C")),
            TargetSubunitSpec("beta", sequences["B"], ("B", "D")),
        ),
    )
    return with_derived_chain_residue_crosswalk(spec)


def _build_stage1_partition_spec(path: Path, sequences: dict[str, str]) -> TargetSpec:
    """Define AB as the heteromeric target half and CD as interface context."""
    spec = TargetSpec(
        target_id="1A3N_HEMOGLOBIN_A2B2_STAGE1_PARTITION",
        target_sequence=None,
        structure_path=path.resolve(),
        structure_sha256=sha256_file(path),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        partner_chains=("C", "D"),
        target_subunits=(
            TargetSubunitSpec("alpha", sequences["A"], ("A",)),
            TargetSubunitSpec("beta", sequences["B"], ("B",)),
        ),
    )
    return with_derived_chain_residue_crosswalk(spec)


def _heavy_atom_coordinates(residue: Any) -> np.ndarray:
    coords = [
        atom.coord.astype(float)
        for atom in residue.get_atoms()
        if str(getattr(atom, "element", "")).strip().upper() not in {"H", "D"}
    ]
    return np.asarray(coords, dtype=float) if coords else np.empty((0, 3), dtype=float)


def _select_complete_interface_residue(
    structure_path: Path,
    spec: TargetSpec,
    inspection: Any,
) -> tuple[Any, int, float]:
    """Select the strongest complete target-site contact to the declared partner group."""
    from prototype4.extract_p6_structural_features_v3 import load_structure

    _structure, model = load_structure(structure_path)
    partner_coords = [
        _heavy_atom_coordinates(residue)
        for chain_id in spec.partner_chains
        for residue in model[chain_id].get_residues()
    ]
    partner_coords = [coords for coords in partner_coords if len(coords)]
    if not partner_coords:
        raise RuntimeError("No partner heavy-atom coordinates were found in declared partner chains")
    all_partner = np.concatenate(partner_coords, axis=0)

    candidates: list[tuple[int, float, int, Any]] = []
    chain_order = {chain: i for i, chain in enumerate(spec.target_chains)}
    for audit in inspection.chain_residue_audits:
        if (
            audit.coordinate_status != "COMPLETE"
            or audit.author_residue_number is None
            or audit.chain_id not in spec.target_chains
        ):
            continue
        residue_id = (" ", audit.author_residue_number, audit.insertion_code or " ")
        residue = model[audit.chain_id].child_dict.get(residue_id)
        if residue is None:
            continue
        target_coords = _heavy_atom_coordinates(residue)
        if not len(target_coords):
            continue
        distances = np.linalg.norm(target_coords[:, None, :] - all_partner[None, :, :], axis=2)
        contacts = int(np.count_nonzero(distances <= 4.5))
        if contacts:
            minimum = float(np.min(distances))
            candidates.append((contacts, minimum, -chain_order[audit.chain_id], audit))

    if not candidates:
        raise RuntimeError(
            "No COMPLETE target residue has a heavy-atom contact <=4.5 A to the declared partner chains"
        )
    contacts, minimum, _chain_rank, selected = max(
        candidates, key=lambda item: (item[0], -item[1], item[2])
    )
    return selected, contacts, minimum


def validate_heteromeric_structure(
    structure_path: Path,
    *,
    pdb_id: str = PDB_ID,
    output_dir: Path | None = None,
    enforce_reference_lengths: bool = True,
    enforce_entry_id: bool = True,
) -> dict[str, Any]:
    """Run real-structure inspection, subunit resolution, and Stage 1 receipt verification."""
    structure_path = Path(structure_path).expanduser().resolve()
    if not structure_path.is_file():
        raise FileNotFoundError(f"Structure file does not exist: {structure_path}")
    if structure_path.suffix.lower() not in {".cif", ".mmcif"}:
        raise ValueError("This integration harness requires an mmCIF (.cif/.mmcif) file")

    observed_entry_id = _entry_id(structure_path)
    if enforce_entry_id and observed_entry_id != pdb_id.upper():
        raise ValueError(
            f"Expected mmCIF entry {pdb_id.upper()}, observed {observed_entry_id!r}"
        )

    sequences = read_author_chain_sequences(structure_path)
    required_chains = ("A", "B", "C", "D")
    missing = [chain for chain in required_chains if chain not in sequences]
    if missing:
        raise ValueError(f"1A3N validation requires author chains A-D; missing {missing}")

    if sequences["A"] != sequences["C"]:
        raise ValueError("Expected alpha-chain copies A and C to have identical polymer sequences")
    if sequences["B"] != sequences["D"]:
        raise ValueError("Expected beta-chain copies B and D to have identical polymer sequences")
    if sequences["A"] == sequences["B"]:
        raise ValueError("Expected a heteromer: alpha and beta subunit sequences must differ")

    if enforce_reference_lengths and {
        chain: len(sequences[chain]) for chain in required_chains
    } != EXPECTED_CHAIN_LENGTHS:
        raise ValueError(
            "1A3N sequence lengths differ from the published chain assignment: "
            f"observed={ {chain: len(sequences[chain]) for chain in required_chains} }"
        )

    structure_hash = sha256_file(structure_path)
    full_spec = _build_full_assembly_spec(structure_path, sequences)
    full_inspection = inspect_target_structure(full_spec)
    if full_inspection.status != "STRUCTURE_VALIDATION_CHAIN_CROSSWALK_PASS":
        raise RuntimeError(
            "Full A2B2 TargetSpec inspection did not PASS: "
            f"{full_inspection.status}: {full_inspection.reason}"
        )

    stage1_spec = _build_stage1_partition_spec(structure_path, sequences)
    stage1_inspection = inspect_target_structure(stage1_spec)
    if stage1_inspection.status != "STRUCTURE_VALIDATION_CHAIN_CROSSWALK_PASS":
        raise RuntimeError(
            "Stage 1 partition TargetSpec inspection did not PASS: "
            f"{stage1_inspection.status}: {stage1_inspection.reason}"
        )
    if not stage1_inspection.partner_context_available:
        raise RuntimeError("Stage 1 partition unexpectedly has no partner context")

    selected, contact_pairs, min_distance = _select_complete_interface_residue(
        structure_path, stage1_spec, stage1_inspection
    )
    chain = selected.chain_id
    position = selected.sequence_position_1based
    resolution_without_chain = resolve_target_residue(stage1_spec, position)
    if resolution_without_chain.status != "CHAIN_REQUIRED_FOR_HETEROMER":
        raise RuntimeError(
            "Heteromeric mutation resolution should require an explicit chain; observed "
            f"{resolution_without_chain.status}"
        )

    resolution = resolve_target_residue(
        stage1_spec,
        position,
        chain_id=chain,
        expected_wt_aa=selected.expected_wt_aa,
    )
    if resolution.status != "MAPPING_PASS":
        raise RuntimeError(f"Selected subunit residue did not resolve: {resolution.to_dict()}")

    # This is an explicitly test-only Stage 1 identity record, not a production
    # candidate and not an optimized or recommended amino-acid substitution.
    raw_id = f"TARGETSPEC_V3_1A3N_STAGE1_SMOKE_{chain}_{position:03d}"
    candidate_record = {
        "raw_id": raw_id,
        "pdb_id": pdb_id.upper(),
        "source_structure_path": str(structure_path),
        "structure_sha256": structure_hash,
        "source_structure_sha256": structure_hash,
        "target_chains": list(stage1_spec.target_chains),
        "partner_chains": list(stage1_spec.partner_chains),
        "author_chain": resolution.author_chain,
        "author_residue_number": resolution.author_residue_number,
        "author_insertion_code": resolution.insertion_code or "",
        "wt_aa": resolution.observed_wt_aa,
    }
    receipt = make_structural_validation_receipt(
        raw_id=raw_id,
        pdb_id=pdb_id.upper(),
        source_structure_path=structure_path,
        source_structure_sha256=structure_hash,
        target_chains=list(stage1_spec.target_chains),
        partner_chains=list(stage1_spec.partner_chains),
        author_chain=str(resolution.author_chain),
        author_residue_number=int(resolution.author_residue_number),
        author_insertion_code=resolution.insertion_code or "",
        wt_aa=str(resolution.observed_wt_aa),
        validator_version="targetspec-v3-real-structure-stage1-smoke-v1",
        validation_timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )
    stage1_result = verify_target_mutation_receipt(
        stage1_spec,
        receipt=receipt,
        candidate_record=candidate_record,
        sequence_position_1based=position,
    )
    if not stage1_result.get("valid") or stage1_result.get("status") != "PASS":
        raise RuntimeError(
            "Stage 1 receipt verification did not PASS: "
            f"{stage1_result.get('error_code')}: {stage1_result.get('reason')}"
        )

    tampered_candidate = dict(candidate_record)
    tampered_candidate["wt_aa"] = "A" if candidate_record["wt_aa"] != "A" else "G"
    negative_control = verify_target_mutation_receipt(
        stage1_spec,
        receipt=receipt,
        candidate_record=tampered_candidate,
        sequence_position_1based=position,
    )
    if negative_control.get("valid") or negative_control.get("status") == "PASS":
        raise RuntimeError("Stage 1 accepted a deliberately mismatched WT identity control")

    full_status_counts = Counter(
        (audit.chain_id, audit.coordinate_status)
        for audit in full_inspection.chain_residue_audits
    )
    chain_mapping_metadata: dict[str, Any] = {}
    for chain_id in required_chains:
        chain_audits = [
            audit for audit in full_inspection.chain_residue_audits
            if audit.chain_id == chain_id
        ]
        label_ids = sorted({
            audit.label_chain_id for audit in chain_audits
            if audit.label_chain_id is not None
        })
        subunit_ids = sorted({
            audit.subunit_id for audit in chain_audits
            if audit.subunit_id is not None
        })
        chain_mapping_metadata[chain_id] = {
            "subunit_ids": subunit_ids,
            "label_asym_ids": label_ids,
            "residue_audit_count": len(chain_audits),
            "coordinate_status_counts": dict(sorted(
                Counter(audit.coordinate_status for audit in chain_audits).items()
            )),
        }
    report: dict[str, Any] = {
        "schema_version": "targetspec-v3-real-heteromer-stage1-validation-v1",
        "pdb_id": pdb_id.upper(),
        "pdb_entry_id_observed": observed_entry_id,
        "structure_path": str(structure_path),
        "structure_sha256": structure_hash,
        "structure_source_method": "experimental",
        "reference_context": {
            "protein": "human deoxyhemoglobin",
            "assembly": "heterotetramer A2B2",
            "resolution_angstrom": 1.80,
            "alpha_chains": ["A", "C"],
            "beta_chains": ["B", "D"],
            "alpha_sequence_length": len(sequences["A"]),
            "beta_sequence_length": len(sequences["B"]),
        },
        "chain_sequence_sha256": {
            chain: hashlib.sha256(sequences[chain].encode("ascii")).hexdigest()
            for chain in required_chains
        },
        "author_to_label_chain_mapping": chain_mapping_metadata,
        "identical_subunit_copy_checks": {
            "alpha_A_equals_C": sequences["A"] == sequences["C"],
            "beta_B_equals_D": sequences["B"] == sequences["D"],
            "alpha_differs_from_beta": sequences["A"] != sequences["B"],
        },
        "full_assembly_target_spec": {
            "target_chains": list(full_spec.target_chains),
            "partner_chains": list(full_spec.partner_chains),
            "subunits": [subunit.to_dict() for subunit in full_spec.target_subunits],
            "inspection_status": full_inspection.status,
            "sequence_match_chains": list(full_inspection.target_sequence_match_chains),
            "sequence_mismatch_chains": list(full_inspection.target_sequence_mismatch_chains),
            "chain_crosswalk_entries": full_inspection.chain_crosswalk_entries,
            "verified_chain_crosswalk_entries": full_inspection.verified_chain_crosswalk_entries,
            "expected_chain_crosswalk_entries": full_inspection.expected_chain_crosswalk_entries,
            "coordinate_status_counts": {
                f"{chain}:{status}": count
                for (chain, status), count in sorted(full_status_counts.items())
            },
        },
        "stage1_partition": {
            "target_chains": list(stage1_spec.target_chains),
            "partner_chains": list(stage1_spec.partner_chains),
            "target_subunits": [subunit.to_dict() for subunit in stage1_spec.target_subunits],
            "inspection_status": stage1_inspection.status,
            "target_sequence_match_chains": list(stage1_inspection.target_sequence_match_chains),
            "partner_context_available": stage1_inspection.partner_context_available,
            "crosswalk_entries": stage1_inspection.chain_crosswalk_entries,
            "verified_crosswalk_entries": stage1_inspection.verified_chain_crosswalk_entries,
        },
        "subunit_aware_resolution": {
            "no_chain_selection_status": resolution_without_chain.status,
            "selected_subunit_id": resolution.subunit_id,
            "selected_chain": resolution.author_chain,
            "sequence_position_1based": position,
            "author_residue_number": resolution.author_residue_number,
            "author_insertion_code": resolution.insertion_code or "",
            "wt_aa": resolution.observed_wt_aa,
            "coordinate_status": selected.coordinate_status,
            "heavy_atom_contact_pairs_le_4_5A": contact_pairs,
            "minimum_partner_heavy_atom_distance_A": min_distance,
        },
        "stage1_receipt": {
            "raw_id": raw_id,
            "receipt_sha256": receipt["receipt_sha256"],
            "valid": stage1_result.get("valid"),
            "status": stage1_result.get("status"),
            "error_code": stage1_result.get("error_code"),
        },
        "tampered_wt_negative_control": {
            "valid": negative_control.get("valid"),
            "status": negative_control.get("status"),
            "error_code": negative_control.get("error_code"),
        },
        "interpretation": (
            "This validates actual mmCIF subunit sequence mapping, coordinate inspection, "
            "chain-specific residue resolution, and the Stage 1 structural receipt verifier. "
            "The AB versus CD partition divides the A2B2 hemoglobin tetramer into two "
            "heterodimer halves for an integration test. It is not a peptide-bound complex, "
            "does not validate peptide binding, and does not establish M3 model performance."
        ),
    }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        # Persist the exact test-only receipt and candidate identity that were
        # independently verified above. The summary report intentionally stores
        # only the receipt hash; this sidecar makes the verified payload reusable
        # by downstream integration smoke tests without synthesizing a new one.
        evidence_bundle = {
            "schema_version": "amphimize-stage1-test-evidence-bundle-v1",
            "test_only": True,
            "not_peptide_binding_evidence": True,
            "pdb_id": pdb_id.upper(),
            "target_id": stage1_spec.target_id,
            "sequence_position_1based": position,
            "candidate_identity": candidate_record,
            "structural_receipt": receipt,
            "stage1_verification": stage1_result,
            "interpretation": (
                "Test-only 1A3N heteromer assembly-interface evidence. Chains A/B "
                "are the selected target half and C/D are the other hemoglobin "
                "half; this is not a peptide ligand or HERV-K validation."
            ),
        }
        evidence_path = output_dir / "1a3n_stage1_evidence_bundle_TEST_ONLY.json"
        evidence_path.write_text(
            json.dumps(evidence_bundle, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        evidence_hash = sha256_file(evidence_path)
        (output_dir / "1a3n_stage1_evidence_bundle_TEST_ONLY.sha256.txt").write_text(
            f"{evidence_hash}  {evidence_path.name}\n", encoding="utf-8"
        )

        report_path = output_dir / "1a3n_targetspec_v3_stage1_validation.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        report_hash = sha256_file(report_path)
        (output_dir / "1a3n_targetspec_v3_stage1_validation.sha256.txt").write_text(
            f"{report_hash}  {report_path.name}\n", encoding="utf-8"
        )
        report["report_path"] = str(report_path.resolve())
        report["report_sha256"] = report_hash

    return report


def download_1a3n(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        PDB_URL,
        headers={"User-Agent": "AmphiMize-TargetSpec-v3-validation/1.0"},
    )
    temporary = path.with_suffix(path.suffix + ".download")
    try:
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as handle:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                handle.write(block)
        if not temporary.is_file() or temporary.stat().st_size < 10_000:
            raise RuntimeError("Downloaded mmCIF is unexpectedly small")
        observed_id = _entry_id(temporary)
        if observed_id != PDB_ID:
            raise RuntimeError(f"Expected downloaded PDB entry {PDB_ID}, observed {observed_id!r}")
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", type=Path, default=DEFAULT_STRUCTURE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--download", action="store_true",
        help="download the official RCSB 1A3N mmCIF if the local file is absent",
    )
    args = parser.parse_args(argv)

    structure = args.structure
    if not structure.is_file() and args.download:
        print(f"Downloading PDB {PDB_ID} from the RCSB PDB archive: {PDB_URL}")
        structure = download_1a3n(structure)
    if not structure.is_file():
        print(
            f"Structure file not found: {structure}\n"
            "Run again with --download, or save the official 1A3N mmCIF at this path.",
            file=sys.stderr,
        )
        return 2

    report = validate_heteromeric_structure(
        structure,
        pdb_id=PDB_ID,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print("\n[PASS] TargetSpec v3 real heteromer ingestion + Stage 1 receipt validation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
