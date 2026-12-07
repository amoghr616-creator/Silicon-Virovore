"""P4 candidate-level integration gate.

Combines target-specific structural evidence, calibrated reliability
evidence, and family-validated epistasis evidence.

No synthetic measurements, inferred affinity, or arbitrary weighted
scores are generated. Missing evidence causes abstention.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


SEQUENCE_KEYS = (
    "candidate_sequence",
    "peptide_sequence",
    "sequence",
)

TARGET_KEYS = (
    "target_specific_score",
    "target_score",
    "docking_score",
)

UNCERTAINTY_KEYS = (
    "calibrated_expected_abs_error_kcal_mol",
    "predicted_error_upper_kcal_mol",
    "prediction_uncertainty",
    "uncertainty",
)

EPISTASIS_KEYS = (
    "predicted_delta_epsilon",
    "delta_epsilon_pred",
    "epistasis_prediction",
)

STRUCTURAL_RECEIPT_SCHEMA_VERSION = "structural-validation-receipt-v1"

REQUIRED_BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O"})
STRUCTURAL_RECEIPT_FIELDS = frozenset({
    "raw_id",
    "pdb_id",
    "source_structure_path",
    "source_structure_sha256",
    "target_chains",
    "partner_chains",
    "canonical_split",
    "chain_disjointness_verified",
    "all_declared_chains_exist",
    "author_chain",
    "author_residue_number",
    "author_insertion_code",
    "wt_aa",
    "validator_version",
    "validation_timestamp_utc",
    "receipt_schema_version",
    "receipt_sha256",
})


def _canonical_split(target_chains: list[str], partner_chains: list[str]) -> str:
    return (
        f"target:{','.join(target_chains)}"
        f"|partner:{','.join(partner_chains)}"
    )


def _canonical_receipt_payload(receipt: dict) -> str:
    payload = {
        key: value
        for key, value in receipt.items()
        if key != "receipt_sha256"
    }
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def structural_receipt_sha256(receipt: dict) -> str:
    """Return the tamper-evident digest for a structural receipt."""
    return hashlib.sha256(
        _canonical_receipt_payload(receipt).encode("utf-8")
    ).hexdigest()


def make_structural_validation_receipt(
    *,
    raw_id: str,
    pdb_id: str,
    source_structure_path: str | Path,
    source_structure_sha256: str,
    target_chains: list[str],
    partner_chains: list[str],
    author_chain: str,
    author_residue_number: int,
    author_insertion_code: str,
    wt_aa: str,
    validator_version: str = "p6-structural-validator-v3",
    validation_timestamp_utc: str = "",
) -> dict:
    """Build a canonical receipt; verification remains the gate's authority."""
    target = [str(value) for value in target_chains]
    partner = [str(value) for value in partner_chains]
    receipt = {
        "raw_id": str(raw_id),
        "pdb_id": str(pdb_id).upper(),
        "source_structure_path": str(Path(source_structure_path).resolve()),
        "source_structure_sha256": str(source_structure_sha256).lower(),
        "target_chains": target,
        "partner_chains": partner,
        "canonical_split": _canonical_split(target, partner),
        "chain_disjointness_verified": True,
        "all_declared_chains_exist": True,
        "author_chain": str(author_chain),
        "author_residue_number": int(author_residue_number),
        "author_insertion_code": str(author_insertion_code),
        "wt_aa": str(wt_aa).upper(),
        "validator_version": str(validator_version),
        "validation_timestamp_utc": str(validation_timestamp_utc),
        "receipt_schema_version": STRUCTURAL_RECEIPT_SCHEMA_VERSION,
    }
    receipt["receipt_sha256"] = structural_receipt_sha256(receipt)
    return receipt


def _receipt_failure(code: str, reason: str, **extra: Any) -> dict:
    return {"valid": False, "status": "FAIL", "error_code": code, "reason": reason, **extra}


def _p6_structure_helpers():
    return importlib.import_module(
        "prototype4.extract_p6_structural_features_v3"
    )


def verify_structural_validation_receipt(
    receipt: dict | None,
    candidate: dict | None = None,
) -> dict:
    """Independently verify receipt bytes, structure, partition, and residue."""
    if not isinstance(receipt, dict):
        return _receipt_failure(
            "STRUCTURAL_RECEIPT_MISSING",
            "A structural validation receipt is required.",
        )

    missing = sorted(STRUCTURAL_RECEIPT_FIELDS - set(receipt))
    unexpected = sorted(set(receipt) - STRUCTURAL_RECEIPT_FIELDS)
    if missing:
        return _receipt_failure(
            "STRUCTURAL_RECEIPT_FIELDS_MISSING",
            f"Missing receipt fields: {','.join(missing)}",
        )
    if unexpected:
        return _receipt_failure(
            "STRUCTURAL_RECEIPT_FIELDS_UNEXPECTED",
            f"Unexpected receipt fields: {','.join(unexpected)}",
        )
    if receipt.get("receipt_schema_version") != STRUCTURAL_RECEIPT_SCHEMA_VERSION:
        return _receipt_failure(
            "STRUCTURAL_RECEIPT_SCHEMA_UNSUPPORTED",
            "Receipt schema version is not supported.",
        )
    string_fields = (
        "raw_id",
        "pdb_id",
        "source_structure_path",
        "source_structure_sha256",
        "author_chain",
        "author_insertion_code",
        "wt_aa",
        "validator_version",
        "validation_timestamp_utc",
        "receipt_sha256",
    )
    malformed = [
        field for field in string_fields
        if not isinstance(receipt[field], str)
        or (field != "author_insertion_code" and not receipt[field])
    ]
    if malformed:
        return _receipt_failure(
            "STRUCTURAL_RECEIPT_FIELD_MALFORMED",
            f"Malformed receipt fields: {','.join(malformed)}",
        )
    if not re.fullmatch(r"[0-9a-fA-F]{64}", receipt["source_structure_sha256"]):
        return _receipt_failure(
            "STRUCTURAL_RECEIPT_SOURCE_HASH_INVALID",
            "source_structure_sha256 is not a SHA-256 hexadecimal digest.",
        )
    if not re.fullmatch(r"[0-9a-fA-F]{64}", receipt["receipt_sha256"]):
        return _receipt_failure(
            "STRUCTURAL_RECEIPT_DIGEST_INVALID",
            "receipt_sha256 is not a SHA-256 hexadecimal digest.",
        )
    if not isinstance(receipt["author_residue_number"], int) or isinstance(
        receipt["author_residue_number"], bool
    ):
        return _receipt_failure(
            "AUTHOR_RESIDUE_NUMBER_INVALID",
            "Author residue number must be an integer.",
        )

    try:
        recomputed = structural_receipt_sha256(receipt)
    except (TypeError, ValueError, OverflowError) as exc:
        return _receipt_failure(
            "STRUCTURAL_RECEIPT_NONCANONICAL",
            f"Receipt cannot be canonically serialized: {exc}",
        )
    if receipt.get("receipt_sha256") != recomputed:
        return _receipt_failure(
            "STRUCTURAL_RECEIPT_DIGEST_MISMATCH",
            "Receipt digest does not match its canonical payload.",
        )

    target = receipt.get("target_chains")
    partner = receipt.get("partner_chains")
    if (
        not isinstance(target, list)
        or not isinstance(partner, list)
        or not target
        or not partner
        or any(not isinstance(value, str) or not value for value in target + partner)
    ):
        return _receipt_failure(
            "STRUCTURAL_PARTITION_INVALID",
            "Target and partner chain groups must be nonempty string lists.",
        )
    if len(set(target)) != len(target) or len(set(partner)) != len(partner):
        return _receipt_failure(
            "STRUCTURAL_PARTITION_DUPLICATE_CHAIN",
            "Duplicate chain identifiers are not permitted.",
        )
    if set(target) & set(partner):
        return _receipt_failure(
            "STRUCTURAL_PARTITION_OVERLAP",
            "Target and partner chain groups overlap.",
        )
    if receipt.get("canonical_split") != _canonical_split(target, partner):
        return _receipt_failure(
            "STRUCTURAL_PARTITION_CANONICAL_SPLIT_MISMATCH",
            "Canonical split does not match the declared chain groups.",
        )
    if receipt.get("chain_disjointness_verified") is not True:
        return _receipt_failure(
            "STRUCTURAL_PARTITION_DISJOINTNESS_UNVERIFIED",
            "Receipt does not positively verify chain disjointness.",
        )
    if receipt.get("all_declared_chains_exist") is not True:
        return _receipt_failure(
            "STRUCTURAL_PARTITION_CHAIN_EXISTENCE_UNVERIFIED",
            "Receipt does not positively verify declared chain existence.",
        )

    path = Path(str(receipt["source_structure_path"])).expanduser()
    if not path.is_file():
        return _receipt_failure(
            "STRUCTURE_FILE_MISSING",
            f"Source structure does not exist: {path}",
        )
    try:
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        return _receipt_failure(
            "STRUCTURE_FILE_UNREADABLE",
            f"Source structure cannot be read: {exc}",
        )
    if actual_hash != receipt["source_structure_sha256"]:
        return _receipt_failure(
            "STRUCTURE_HASH_MISMATCH",
            "Source structure hash does not match the receipt.",
        )

    if candidate is not None:
        expected_path = candidate.get(
            "source_structure_path",
            candidate.get("structure_file"),
        )
        if not expected_path:
            return _receipt_failure(
                "CANDIDATE_STRUCTURE_PATH_MISSING",
                "Candidate does not identify the expected structure path.",
            )
        if Path(str(expected_path)).expanduser().resolve() != path.resolve():
            return _receipt_failure(
                "CANDIDATE_STRUCTURE_PATH_MISMATCH",
                "Receipt structure path does not match the candidate.",
            )

        identity_fields = (
            ("raw_id", candidate.get("raw_id"), receipt["raw_id"]),
            ("pdb_id", str(candidate.get("pdb_id", "")).upper(), receipt["pdb_id"]),
            ("author_chain", candidate.get("author_chain"), receipt["author_chain"]),
            (
                "author_residue_number",
                candidate.get("author_residue_number"),
                receipt["author_residue_number"],
            ),
            (
                "author_insertion_code",
                str(candidate.get("author_insertion_code", "")),
                receipt["author_insertion_code"],
            ),
            (
                "wt_aa",
                str(candidate.get("wt_aa", candidate.get("wt", ""))).upper(),
                receipt["wt_aa"],
            ),
        )
        for field, actual, expected in identity_fields:
            if field == "author_residue_number":
                try:
                    actual = int(actual)
                except (TypeError, ValueError):
                    pass
            if actual != expected:
                return _receipt_failure(
                    "CANDIDATE_RECEIPT_IDENTITY_MISMATCH",
                    f"Candidate field {field} does not match the receipt.",
                )
        for field in ("target_chains", "partner_chains"):
            if field in candidate:
                if list(candidate[field]) != list(receipt[field]):
                    return _receipt_failure(
                        "CANDIDATE_RECEIPT_PARTITION_MISMATCH",
                        f"Candidate field {field} does not match the receipt.",
                    )
        for key in ("structure_sha256", "source_structure_sha256"):
            if key in candidate and candidate[key] != receipt["source_structure_sha256"]:
                return _receipt_failure(
                    "CANDIDATE_STRUCTURE_HASH_MISMATCH",
                    f"Candidate field {key} does not match the receipt.",
                )

    try:
        p6 = _p6_structure_helpers()
        _structure, model = p6.load_structure(path)
    except Exception as exc:
        return _receipt_failure(
            "STRUCTURE_PARSE_FAILED",
            f"Source structure could not be parsed: {type(exc).__name__}: {exc}",
        )

    declared = set(target + partner)
    observed = set(model.child_dict)
    if not declared.issubset(observed):
        return _receipt_failure(
            "DECLARED_CHAIN_MISSING",
            f"Declared chains absent from structure: {sorted(declared - observed)}",
        )
    author_chain = receipt["author_chain"]
    if (author_chain in target) == (author_chain in partner):
        return _receipt_failure(
            "MUTATION_CHAIN_NOT_EXACTLY_ONE_GROUP",
            "Mutation-bearing chain is not in exactly one declared group.",
        )
    try:
        residue = p6.get_residue_by_author_id(
            model[author_chain],
            {
                "wt": receipt["wt_aa"],
                "chain": author_chain,
                "position": receipt["author_residue_number"],
                "icode": receipt["author_insertion_code"] or " ",
                "mut": "A",
            },
        )
    except Exception as exc:
        text = str(exc)
        if text.startswith("WT_RESIDUE_MISMATCH"):
            code = "WT_RESIDUE_MISMATCH"
        elif text.startswith("MUTATION_POSITION_MISSING"):
            code = "AUTHOR_RESIDUE_MISSING"
        else:
            code = "AUTHOR_RESIDUE_INVALID"
        return _receipt_failure(code, text)

    observed_atom_names = {
        atom.get_name().strip().upper()
        for atom in residue.get_atoms()
    }

    missing_backbone_atoms = sorted(
        REQUIRED_BACKBONE_ATOMS - observed_atom_names
    )

    if missing_backbone_atoms:
        return _receipt_failure(
            "AUTHOR_RESIDUE_BACKBONE_ATOMS_MISSING",
            (
                "Mutation-bearing residue is missing required "
                "backbone atoms: "
                + ",".join(missing_backbone_atoms)
            ),
            missing_atoms=missing_backbone_atoms,
            required_atoms=sorted(REQUIRED_BACKBONE_ATOMS),
        )

    return {
        "valid": True,
        "status": "PASS",
        "error_code": None,
        "reason": "Structure-bound receipt and author residue validated.",
        "receipt_schema_version": receipt["receipt_schema_version"],
        "source_structure_sha256": actual_hash,
    }


def canonical_sequence(record: dict) -> str | None:
    for key in SEQUENCE_KEYS:
        value = record.get(key)
        if isinstance(value, str):
            sequence = re.sub(r"\s+", "", value).upper()
            if sequence and re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", sequence):
                return sequence
    return None


def sequence_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def number(record: dict, keys: tuple) -> float | None:
    for key in keys:
        try:
            value = float(record.get(key))
            if math.isfinite(value):
                return value
        except (TypeError, ValueError):
            pass
    return None


def flag(value: Any) -> bool:
    return value is True or (
        isinstance(value, str)
        and value.strip().lower() in {"true", "yes", "1"}
    )


def family_validation(record: dict) -> bool:
    split = str(
        record.get("validation_split_unit", record.get("split_unit", ""))
    ).lower().replace("-", "_")

    status = str(record.get("validation_status", "")).lower()

    return (
        split in {"family", "family_lofo", "lofo"}
        or status in {
            "family_held_out",
            "family_held_out_validated",
            "lofo_validated",
        }
    )


def index_evidence(rows: list[dict]) -> dict[str, dict]:
    indexed = {}
    duplicates = defaultdict(int)

    for row in rows:
        sequence = canonical_sequence(row)
        if not sequence:
            continue

        digest = sequence_hash(sequence)
        duplicates[digest] += 1

        # Duplicate evidence is not silently overwritten.
        if digest not in indexed:
            indexed[digest] = row
        else:
            indexed[digest] = {
                "__duplicate_evidence__": True,
                "__records__": [indexed[digest], row],
            }

    return indexed


def assess_target(record: dict | None, candidate: dict | None = None) -> dict:
    if not record:
        return {"valid": False, "reason": "No candidate-matched target evidence"}

    if record.get("__duplicate_evidence__"):
        return {"valid": False, "reason": "Ambiguous duplicate target records"}

    receipt = record.get("structural_validation_receipt")
    if receipt is None:
        receipt = record.get("structural_receipt")
    receipt_required = bool((candidate or {}).get("require_structural_receipt"))
    if receipt is not None or receipt_required:
        receipt_result = verify_structural_validation_receipt(receipt, candidate)
        if not receipt_result["valid"]:
            return {
                "valid": False,
                "reason": receipt_result["reason"],
                "error_code": receipt_result["error_code"],
                "evidence_type": "target_specific_structural_geometry",
                "receipt_status": receipt_result["status"],
                "receipt": receipt_result,
                "affinity_inferred": False,
            }

    def residue_numbers(value: Any) -> set[str]:
        text = str(value)
        found = set()
        token = ""
        for char in text:
            if char.isdigit():
                token += char
            elif token:
                found.add(token)
                token = ""
        if token:
            found.add(token)
        return found

    # Native P4 schema: geometry and hotspot evidence attached to the
    # exact candidate sequence by apply_p4_target_objective().
    native = record.get("p4_target_evidence")
    if isinstance(native, dict):
        pdb = str(
            native.get("target_structure_id", "")
        ).upper().strip()
        geometry = number(native, ("target_geometry_score_mean",))
        distances = native.get("hotspot_distances_A_mean", {})
        distances = distances if isinstance(distances, dict) else {}

        observed = set()
        for label, distance in distances.items():
            if number({"value": distance}, ("value",)) is not None:
                observed.update(residue_numbers(label))

        required = {"203", "205"}
        missing = sorted(required - observed)
        valid = (
            native.get("status") == "success"
            and pdb == "9SYA"
            and geometry is not None
            and not missing
            and native.get("target_chain_assignment_valid") is not False
        )

        reasons = []
        if native.get("status") != "success":
            reasons.append("Native target scoring did not succeed")
        if pdb != "9SYA":
            reasons.append("Target is not 9SYA")
        if geometry is None:
            reasons.append("Finite target geometry score missing")
        if missing:
            reasons.append(
                "Missing Arg203/Arg205 geometry: " + ",".join(missing)
            )
        if native.get("target_chain_assignment_valid") is False:
            reasons.append("Target chain assignment failed validation")

        return {
            "valid": valid,
            "reason": (
                "Exact-sequence 9SYA structural geometry validated"
                if valid else "; ".join(reasons)
            ),
            "pdb_id": pdb,
            "target_score": geometry,
            "evidence_type": "target_specific_structural_geometry",
            "hotspots_verified": sorted(required - set(missing)),
            "affinity_inferred": False,
            "receipt_status": "PASS" if receipt is not None else "NOT_REQUIRED",
        }

    # Original evidence schema retained for backward compatibility.
    pdb = str(
        record.get("target_pdb_id", record.get("pdb_id", ""))
    ).upper().replace(" ", "")

    target_specific = flag(record.get("docking_score_is_target_specific"))
    anchor = number(record, ("strongest_anchor_delta_g",))
    score = number(record, TARGET_KEYS)

    hotspot_value = record.get(
        "hotspot_residues",
        record.get("target_hotspots", record.get("hotspots", [])),
    )
    hotspot_numbers = residue_numbers(hotspot_value)

    required = {"203", "205"}
    missing = sorted(required - hotspot_numbers)
    valid = (
        pdb == "9SYA"
        and target_specific
        and anchor is not None
        and not missing
    )

    reasons = []
    if pdb != "9SYA":
        reasons.append("Target is not explicitly identified as 9SYA")
    if not target_specific:
        reasons.append("Target-specific scoring flag absent")
    if anchor is None:
        reasons.append("Strongest anchor delta missing")
    if missing:
        reasons.append("Missing hotspot evidence: " + ",".join(missing))

    return {
        "valid": valid,
        "reason": "Target evidence validated" if valid else "; ".join(reasons),
        "pdb_id": pdb,
        "target_score": score,
        "strongest_anchor_delta_g": anchor,
        "hotspots_verified": sorted(required - set(missing)),
        "affinity_inferred": False,
        "receipt_status": "PASS" if receipt is not None else "NOT_REQUIRED",
    }


def assess_reliability(record: dict | None) -> dict:
    if not record:
        return {"valid": False, "reason": "No candidate-matched reliability prediction"}

    if record.get("__duplicate_evidence__"):
        return {"valid": False, "reason": "Ambiguous duplicate reliability records"}

    dimension = record.get("feature_dimension")
    uncertainty = number(record, UNCERTAINTY_KEYS)

    calibration = str(record.get("calibration_status", "")).lower()
    applicability = str(
        record.get("applicability_domain_status", "")
    ).lower()

    calibrated = (
        calibration in {"calibrated", "validated", "family_calibrated"}
        or flag(record.get("uncertainty_calibrated"))
    )

    in_domain = applicability in {"in_domain", "accepted", "within_domain"}

    valid = (
        dimension == 410
        and uncertainty is not None
        and calibrated
        and in_domain
        and family_validation(record)
    )

    reasons = []
    if dimension != 410:
        reasons.append("410-dimensional feature provenance missing")
    if uncertainty is None:
        reasons.append("Candidate uncertainty estimate missing")
    if not calibrated:
        reasons.append("Calibration not verified")
    if not in_domain:
        reasons.append("Candidate applicability domain not verified")
    if not family_validation(record):
        reasons.append("Family-held-out validation provenance missing")

    return {
        "valid": valid,
        "reason": "Reliability evidence validated" if valid else "; ".join(reasons),
        "feature_dimension": dimension,
        "uncertainty": uncertainty,
        "applicability_domain": applicability,
    }


def assess_epistasis(record: dict | None) -> dict:
    if not record:
        return {"valid": False, "reason": "No candidate-matched epistasis prediction"}

    if record.get("__duplicate_evidence__"):
        return {"valid": False, "reason": "Ambiguous duplicate epistasis records"}

    delta = number(record, EPISTASIS_KEYS)
    model_hash = str(
        record.get("epistasis_model_sha256", record.get("model_sha256", ""))
    )

    family_count = record.get(
        "validation_family_count",
        record.get("n_validation_families", 0),
    )

    try:
        family_count = int(family_count)
    except (TypeError, ValueError):
        family_count = 0

    valid = (
        delta is not None
        and bool(re.fullmatch(r"[0-9a-fA-F]{64}", model_hash))
        and family_count >= 10
        and family_validation(record)
    )

    reasons = []
    if delta is None:
        reasons.append("Candidate epistasis prediction missing")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", model_hash):
        reasons.append("Epistasis model provenance hash missing")
    if family_count < 10:
        reasons.append("Insufficient documented validation families")
    if not family_validation(record):
        reasons.append("Family-held-out validation not documented")

    return {
        "valid": valid,
        "reason": "Epistasis evidence validated" if valid else "; ".join(reasons),
        "predicted_delta_epsilon": delta,
        "validation_family_count": family_count,
        "model_sha256": model_hash or None,
    }


def adjudicate_candidate(
    candidate: dict,
    target_index: dict[str, dict],
    reliability_index: dict[str, dict],
    epistasis_index: dict[str, dict],
) -> dict:
    sequence = canonical_sequence(candidate)

    if not sequence:
        return {
            "candidate_id": candidate.get("candidate_id", "unknown"),
            "decision": "ABSTAIN",
            "reason": "Candidate sequence missing or invalid",
        }

    digest = sequence_hash(sequence)

    target = assess_target(target_index.get(digest), candidate)
    reliability = assess_reliability(reliability_index.get(digest))
    epistasis = assess_epistasis(epistasis_index.get(digest))

    complete = (
        target["valid"]
        and reliability["valid"]
        and epistasis["valid"]
    )

    return {
        "candidate_id": candidate.get(
            "candidate_id", candidate.get("uid", digest[:12])
        ),
        "sequence_sha256": digest,
        "sequence_length": len(sequence),
        "decision": (
            "ELIGIBLE_FOR_MULTI_OBJECTIVE_REVIEW"
            if complete else "ABSTAIN"
        ),
        "target_optimization": target,
        "reliability": reliability,
        "epistasis": epistasis,
        "scalar_fitness_generated": False,
        "pruned": False,
    }


def adjudicate_population(
    candidates: list[dict],
    target_rows: list[dict],
    reliability_rows: list[dict],
    epistasis_rows: list[dict],
) -> list[dict]:
    target_index = index_evidence(target_rows)
    reliability_index = index_evidence(reliability_rows)
    epistasis_index = index_evidence(epistasis_rows)

    return [
        adjudicate_candidate(
            candidate,
            target_index,
            reliability_index,
            epistasis_index,
        )
        for candidate in candidates
    ]

def adjudicate_candidate_objects(candidates: list[Any]) -> list[dict]:
    """Adjudicate live Candidate objects using their attached P4 evidence.

    Missing or uncalibrated channels abstain. This gate does not generate
    scalar fitness and does not remove candidates from the legacy optimizer.
    """
    candidate_rows = []
    target_by_sequence = {}
    reliability_by_sequence = {}
    epistasis_by_sequence = {}

    def add_evidence(index: dict, sequence: str, record: dict) -> None:
        previous = index.get(sequence)
        if previous is None:
            index[sequence] = record
        elif previous != record:
            if isinstance(previous, list):
                previous.append(record)
            else:
                index[sequence] = [previous, record]

    for candidate in candidates:
        sequence = str(getattr(candidate, "sequence", "")).upper()
        candidate_id = getattr(candidate, "metadata", {}).get(
            "candidate_id", "unknown"
        )
        metadata = getattr(candidate, "metadata", {})
        candidate_row = {
            "sequence": sequence,
            "candidate_id": candidate_id,
        }
        if isinstance(metadata, dict):
            for key in (
                "require_structural_receipt",
                "raw_id",
                "pdb_id",
                "source_structure_path",
                "structure_file",
                "source_structure_sha256",
                "structure_sha256",
                "author_chain",
                "author_residue_number",
                "author_insertion_code",
                "wt_aa",
                "wt",
                "target_chains",
                "partner_chains",
            ):
                if key in metadata:
                    candidate_row[key] = metadata[key]
        candidate_rows.append(candidate_row)

        if not isinstance(metadata, dict) or not sequence:
            continue

        target = metadata.get("p4_target_evidence")
        if isinstance(target, dict) and target:
            target_record = {
                "sequence": sequence,
                "p4_target_evidence": target,
            }
            if "structural_validation_receipt" in target:
                target_record["structural_validation_receipt"] = target[
                    "structural_validation_receipt"
                ]
            if "structural_receipt" in target:
                target_record["structural_receipt"] = target[
                    "structural_receipt"
                ]
            add_evidence(
                target_by_sequence,
                sequence,
                target_record,
            )

        reliability = metadata.get("p4_reliability")
        if isinstance(reliability, dict) and reliability:
            add_evidence(
                reliability_by_sequence,
                sequence,
                {"sequence": sequence, **reliability},
            )

        epistasis = metadata.get("p4_epistasis_evidence")
        if isinstance(epistasis, dict) and epistasis:
            add_evidence(
                epistasis_by_sequence,
                sequence,
                {"sequence": sequence, **epistasis},
            )

    def flatten(index: dict) -> list[dict]:
        rows = []
        for value in index.values():
            rows.extend(value if isinstance(value, list) else [value])
        return rows

    return adjudicate_population(
        candidate_rows,
        flatten(target_by_sequence),
        flatten(reliability_by_sequence),
        flatten(epistasis_by_sequence),
    )



def recommendation_eligible_candidates(candidates: list[Any]) -> list[Any]:
    """Return evidence-qualified candidates in their original ranking order.

    This creates a separate review shortlist. It does not modify optimizer
    fitness, candidate ranking, or evolutionary parent selection.
    """
    eligible = []
    for candidate in candidates:
        metadata = getattr(candidate, "metadata", None)
        if not isinstance(metadata, dict):
            continue
        gate = metadata.get("p4_integrated_gate")
        if (
            isinstance(gate, dict)
            and gate.get("decision") == "ELIGIBLE_FOR_MULTI_OBJECTIVE_REVIEW"
        ):
            eligible.append(candidate)
    return eligible
