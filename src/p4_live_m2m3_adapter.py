"""Shadow-only inference adapter for the frozen P6.2 M2/M3 models.

The adapter is deliberately separate from the frozen trainer and evaluator.
It performs retrospective model inference and provenance recording only.  It
never changes candidate fitness, ranking, ARISE state, or ALE policies.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.mutation_context import (
    CONTRACT_VERSION,
    MULTIPLE_SUBSTITUTIONS,
    SINGLE_SUBSTITUTION,
    STRUCTURAL_RECEIPT_PASS,
    MutationContext,
    structural_context_from_receipt,
)


ROOT = Path(__file__).resolve().parents[1]
TRAINING_PATH = ROOT / "prototype4" / "results" / "phase6" / "integrated_training_v1" / "p6_experimental_structural_training_v1.csv"
TRAINING_SOURCE_PATH = ROOT / "prototype4" / "train_p6_2.py"
DEFAULT_OUTPUT = ROOT / "prototype4" / "results" / "phase6" / "grand_protocol_v1" / "live_arise_v2_shadow_v1"
EXPECTED_TRAINING_SHA256 = "0fb765919b2d8159eb43f13e5ee2069cfcd966d707c5d7ea13168ed92bd7c218"
EXPECTED_TRAINING_SOURCE_SHA256 = "8b7d1a31d3461bc3cd5fbc2e8fea669d8d8642f3e81b1ece2b9a9808a877c039"
EXPECTED_RECORDS = 218
EXPECTED_COMPONENTS = 19
LABEL = "ddG_mutation_kcal_mol"
GROUP = "if30_group"
RAW_ID = "raw_id"
STRUCTURAL_DESCRIPTORS = (
    "relative_sasa_isolated",
    "relative_sasa_complex",
    "min_partner_heavy_atom_distance_A",
    "heavy_atom_contact_pairs_4_5A",
    "partner_residue_contacts_4_5A",
    "polar_NO_atom_pairs_3_5A",
    "min_polar_NO_distance_A",
)
MODEL_STATUSES = {
    "M2_PASS",
    "M2_ABSTAIN_INVALID_LINEAGE",
    "M2_ABSTAIN_MULTI_MUTATION",
    "M2_ABSTAIN_UNSUPPORTED_FEATURES",
    "M2_ABSTAIN_TRAINING_OVERLAP",
    "M2_ABSTAIN_MODEL_UNAVAILABLE",
}
M3_STATUSES = {
    "M3_PASS",
    "M3_ABSTAIN_NO_STRUCTURE",
    "M3_ABSTAIN_INVALID_RECEIPT",
    "M3_ABSTAIN_RESIDUE_MISMATCH",
    "M3_ABSTAIN_CHAIN_MISMATCH",
    "M3_ABSTAIN_HASH_MISMATCH",
    "M3_ABSTAIN_INCOMPLETE_FEATURES",
    "M3_ABSTAIN_FEATURE_IDENTITY_MISMATCH",
    "M3_ABSTAIN_SEQUENCE_STRUCTURE_MAPPING",
    "M3_ABSTAIN_MULTI_MUTATION",
    "M3_ABSTAIN_MODEL_UNAVAILABLE",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple, set, frozenset)):
        values = [_json_safe(item) for item in value]
        return sorted(values, key=lambda item: json.dumps(item, sort_keys=True)) if isinstance(value, (set, frozenset)) else values
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def candidate_identity_sha256(identity: Mapping[str, Any]) -> str:
    """Hash the complete normalized candidate identity used by Stage 1/M3."""
    return canonical_sha256(_json_safe(dict(identity)))


def _normalize_icode(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip().upper()


@dataclass(frozen=True, slots=True)
class FittedP62Model:
    name: str
    feature_names: tuple[str, ...]
    estimator: Any
    selected_alpha: float
    training_raw_ids: tuple[str, ...]
    training_components: tuple[str, ...]
    excluded_components: tuple[str, ...]
    excluded_raw_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ModelBundle:
    m2: FittedP62Model
    m3: FittedP62Model
    training_sha256: str
    training_source_sha256: str
    model_implementation_sha256: str
    training_record_ids: tuple[str, ...]
    training_components: tuple[str, ...]
    excluded_components: tuple[str, ...]
    fit_id: str
    pdb_component_index: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def provenance(self) -> dict[str, Any]:
        return {
            "training_dataset_sha256": self.training_sha256,
            "training_source_sha256": self.training_source_sha256,
            "model_implementation_sha256": self.model_implementation_sha256,
            "training_record_ids": list(self.training_record_ids),
            "training_components": list(self.training_components),
            "excluded_training_components": list(self.excluded_components),
            "fit_id": self.fit_id,
            "known_training_pdb_ids": sorted(pdb for pdb, _ in self.pdb_component_index),
            # Keep the full PDB→IF30 mapping so downstream proposal policies
            # can verify that every training component associated with a
            # target PDB was excluded, not merely trust a caller-supplied
            # target component label.
            "pdb_component_index": {
                pdb: list(components)
                for pdb, components in self.pdb_component_index
            },
            "m2": {
                "feature_schema": list(self.m2.feature_names),
                "selected_alpha": self.m2.selected_alpha,
                "training_record_count": len(self.m2.training_raw_ids),
            },
            "m3": {
                "feature_schema": list(self.m3.feature_names),
                "selected_alpha": self.m3.selected_alpha,
                "training_record_count": len(self.m3.training_raw_ids),
            },
        }


@dataclass(frozen=True, slots=True)
class LiveAssessment:
    candidate_id: str
    parent_candidate_id: str | None
    mutation_context_version: str
    parent_sequence_sha256: str | None
    child_sequence_sha256: str
    mutation_events: tuple[dict[str, Any], ...]
    mutation_classification: str
    m2_status: str
    m2_prediction: float | None
    m3_status: str
    m3_prediction: float | None
    structure_receipt_status: str | None
    structure_descriptor_sha256: str | None
    training_dataset_sha256: str
    excluded_training_components: tuple[str, ...]
    model_implementation_sha256: str
    arise_assessment_status: str
    ale_integration_status: str
    inference_scope: str
    reason: str | None
    provenance: dict[str, Any] = field(default_factory=dict)
    structural_receipt_sha256: str | None = None
    structural_context_sha256: str | None = None
    candidate_identity_sha256: str | None = None
    verified_structural_context: dict[str, Any] | None = None
    structural_identity: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "parent_candidate_id": self.parent_candidate_id,
            "mutation_context_version": self.mutation_context_version,
            "parent_sequence_sha256": self.parent_sequence_sha256,
            "child_sequence_sha256": self.child_sequence_sha256,
            "mutation_events": list(self.mutation_events),
            "mutation_classification": self.mutation_classification,
            "m2_status": self.m2_status,
            "m2_prediction": self.m2_prediction,
            "m3_status": self.m3_status,
            "m3_prediction": self.m3_prediction,
            "structure_receipt_status": self.structure_receipt_status,
            "structure_descriptor_sha256": self.structure_descriptor_sha256,
            "training_dataset_sha256": self.training_dataset_sha256,
            "excluded_training_components": list(self.excluded_training_components),
            "model_implementation_sha256": self.model_implementation_sha256,
            "arise_assessment_status": self.arise_assessment_status,
            "ale_integration_status": self.ale_integration_status,
            "inference_scope": self.inference_scope,
            "reason": self.reason,
            "provenance": self.provenance,
            "structural_receipt_sha256": self.structural_receipt_sha256,
            "structural_context_sha256": self.structural_context_sha256,
            "candidate_identity_sha256": self.candidate_identity_sha256,
            "verified_structural_context": self.verified_structural_context,
            "structural_identity": self.structural_identity,
        }


def _canonical_training_frame() -> tuple[Any, pd.DataFrame, dict[str, str]]:
    observed_training = sha256_file(TRAINING_PATH)
    observed_source = sha256_file(TRAINING_SOURCE_PATH)
    if observed_training != EXPECTED_TRAINING_SHA256:
        raise ValueError(f"P6_TRAINING_HASH_MISMATCH:{observed_training}")
    if observed_source != EXPECTED_TRAINING_SOURCE_SHA256:
        raise ValueError(f"P6_TRAINING_SOURCE_HASH_MISMATCH:{observed_source}")

    from prototype4 import train_p6_2 as canonical

    frame = pd.read_csv(TRAINING_PATH, dtype={RAW_ID: str, GROUP: str})
    if len(frame) != EXPECTED_RECORDS:
        raise ValueError(f"P6_TRAINING_RECORD_COUNT_MISMATCH:{len(frame)}")
    if frame[RAW_ID].duplicated().any():
        raise ValueError("P6_TRAINING_RAW_ID_NOT_UNIQUE")
    if frame[GROUP].nunique() != EXPECTED_COMPONENTS:
        raise ValueError("P6_TRAINING_COMPONENT_COUNT_MISMATCH")
    if not frame["feature_status"].eq("PASS").all():
        raise ValueError("P6_TRAINING_NONPASSING_FEATURE_ROWS")
    frame = canonical.add_chemistry_features(frame)
    frame = canonical.add_context_interactions(frame)
    hashes = {
        "training_dataset": observed_training,
        "training_source": observed_source,
        "model_implementation": observed_source,
    }
    return canonical, frame, hashes


def prepare_model_bundle(
    *,
    excluded_components: set[str] | frozenset[str] = frozenset(),
    fit_id: str = "deterministic-live-shadow",
) -> ModelBundle:
    canonical, frame, hashes = _canonical_training_frame()
    excluded = {str(value) for value in excluded_components}
    unknown = excluded - set(frame[GROUP].astype(str))
    if unknown:
        raise ValueError(f"UNKNOWN_EXCLUDED_COMPONENTS:{sorted(unknown)}")
    fit_frame = frame.loc[~frame[GROUP].astype(str).isin(excluded)].copy()
    if fit_frame.empty or fit_frame[GROUP].nunique() < canonical.INNER_FOLDS:
        raise ValueError("INSUFFICIENT_GROUPS_AFTER_EXCLUSION")

    y = pd.to_numeric(fit_frame[canonical.TARGET], errors="raise").to_numpy(dtype=float)
    groups = fit_frame[canonical.GROUP].astype(str).to_numpy()
    if not np.isfinite(y).all():
        raise ValueError("NONFINITE_TRAINING_LABELS")

    def fit(name: str) -> FittedP62Model:
        feature_names = tuple(canonical.MODEL_BLOCKS[name])
        alpha, _ = canonical.select_alpha(
            fit_frame,
            y,
            groups,
            list(feature_names),
            f"live_shadow_{fit_id}_{name}",
        )
        estimator = canonical.make_model(list(feature_names), alpha)
        estimator.fit(
            fit_frame[list(feature_names)],
            y,
            ridge__sample_weight=canonical.group_balanced_weights(groups),
        )
        return FittedP62Model(
            name=name,
            feature_names=feature_names,
            estimator=estimator,
            selected_alpha=float(alpha),
            training_raw_ids=tuple(fit_frame[RAW_ID].astype(str)),
            training_components=tuple(sorted(set(groups))),
            excluded_components=tuple(sorted(excluded)),
            excluded_raw_ids=tuple(frame.loc[frame[GROUP].astype(str).isin(excluded), RAW_ID].astype(str)),
        )

    m2 = fit("M2_chemistry")
    m3 = fit("M3_structure")
    pdb_groups: dict[str, set[str]] = {}
    for pdb_id, group_id in zip(frame["pdb_id"].astype(str), frame[GROUP].astype(str)):
        pdb_groups.setdefault(pdb_id.upper(), set()).add(group_id)

    return ModelBundle(
        m2=m2,
        m3=m3,
        training_sha256=hashes["training_dataset"],
        training_source_sha256=hashes["training_source"],
        model_implementation_sha256=hashes["model_implementation"],
        training_record_ids=tuple(fit_frame[RAW_ID].astype(str)),
        training_components=tuple(sorted(set(groups))),
        excluded_components=tuple(sorted(excluded)),
        fit_id=fit_id,
        pdb_component_index=tuple(
            (pdb, tuple(sorted(component_ids)))
            for pdb, component_ids in sorted(pdb_groups.items())
        ),
    )


def _base_row(context: MutationContext) -> dict[str, Any]:
    return {
        RAW_ID: context.candidate_id,
        "wt_aa": context.wt_aa,
        "mut_aa": context.mut_aa,
    }


def _training_overlap_status(
    bundle: ModelBundle,
    candidate_identity: Mapping[str, Any] | None,
) -> bool:
    """Fail closed on record-, component-, or known-PDB-level training overlap."""
    if not candidate_identity:
        return False
    training_ids = set(bundle.training_record_ids)
    if candidate_identity.get(RAW_ID) is not None:
        if str(candidate_identity[RAW_ID]) in training_ids:
            return True

    training_components = set(bundle.training_components)
    component_id = candidate_identity.get(GROUP) or candidate_identity.get("heldout_group")
    if component_id is not None and str(component_id) in training_components:
        return True

    pdb_id = candidate_identity.get("pdb_id")
    if pdb_id is not None:
        pdb_index = dict(bundle.pdb_component_index)
        mapped_components = set(pdb_index.get(str(pdb_id).upper(), ()))
        if mapped_components & training_components:
            # Without an exact interface/component crosswalk, a PDB accession
            # represented in training is conservatively treated as overlap.
            return True
    return False


def _verify_parent_sequence_structure_mapping(
    context: MutationContext,
    *,
    structural_context: Any,
    candidate_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Map the full parent sequence uniquely onto the receipt's author chain.

    This deliberately supports only exact contiguous sequence matches.  It
    does not run a heuristic alignment or infer residue correspondence across
    unresolved residues, insertions, or deletions.
    """
    if context.parent_sequence is None or context.sequence_position_zero_based is None:
        raise ValueError("MUTATION_CONTEXT_SEQUENCE_POSITION_MISSING")

    structure_path = candidate_identity.get(
        "source_structure_path", candidate_identity.get("structure_file")
    )
    if not structure_path:
        raise ValueError("CANDIDATE_STRUCTURE_PATH_MISSING")

    p6 = __import__(
        "prototype4.extract_p6_structural_features_v3",
        fromlist=["load_structure", "residue_one_letter"],
    )
    _structure, model = p6.load_structure(Path(str(structure_path)))
    chain_id = str(structural_context.author_chain)
    if chain_id not in model:
        raise ValueError("MAPPED_AUTHOR_CHAIN_MISSING")

    from Bio.PDB.Polypeptide import is_aa

    residue_rows: list[tuple[Any, str]] = []
    for residue in model[chain_id].get_residues():
        if not is_aa(residue, standard=False):
            continue
        aa = p6.residue_one_letter(residue)
        # Preserve the author-chain coordinate stream. An unsupported amino
        # acid becomes a barrier rather than being silently removed and
        # allowing residues on either side to become falsely adjacent.
        residue_rows.append((residue, aa if aa in set("ACDEFGHIKLMNPQRSTVWY") else "X"))
    chain_sequence = "".join(aa for _, aa in residue_rows)
    parent_sequence = context.parent_sequence
    if not chain_sequence or len(parent_sequence) > len(chain_sequence):
        raise ValueError("PARENT_SEQUENCE_NOT_PRESENT_IN_STRUCTURE_CHAIN")

    starts: list[int] = []
    offset = chain_sequence.find(parent_sequence)
    while offset >= 0:
        starts.append(offset)
        offset = chain_sequence.find(parent_sequence, offset + 1)
    if len(starts) != 1:
        raise ValueError(
            "PARENT_SEQUENCE_STRUCTURE_MAPPING_NOT_UNIQUE"
            if starts else "PARENT_SEQUENCE_NOT_PRESENT_IN_STRUCTURE_CHAIN"
        )

    chain_start = starts[0]
    mapped_index = chain_start + context.sequence_position_zero_based
    if mapped_index >= len(residue_rows):
        raise ValueError("MUTATION_POSITION_OUTSIDE_MAPPED_STRUCTURE_SEQUENCE")
    residue, mapped_wt = residue_rows[mapped_index]
    if mapped_wt != context.wt_aa:
        raise ValueError("MAPPED_STRUCTURE_WT_DOES_NOT_MATCH_MUTATION_CONTEXT")

    residue_number = int(residue.id[1])
    insertion_code = str(residue.id[2]).strip().upper()
    if residue_number != int(structural_context.author_residue_number):
        raise ValueError("MAPPED_AUTHOR_RESIDUE_NUMBER_MISMATCH")
    if insertion_code != str(structural_context.author_insertion_code or "").strip().upper():
        raise ValueError("MAPPED_AUTHOR_INSERTION_CODE_MISMATCH")

    return {
        "author_chain": chain_id,
        "author_residue_number": residue_number,
        "author_insertion_code": insertion_code,
        "sequence_position_zero_based": context.sequence_position_zero_based,
        "parent_sequence_sha256": context.parent_sequence_sha256,
        "chain_sequence_sha256": hashlib.sha256(chain_sequence.encode("ascii")).hexdigest(),
        "chain_sequence_start_zero_based": chain_start,
        "mapped_wt_aa": mapped_wt,
    }


def _validate_structural_feature_identity(
    structural_features: Mapping[str, Any],
    *,
    structural_context: Any,
    candidate_identity: Mapping[str, Any],
    context: MutationContext,
) -> dict[str, Any]:
    """Bind descriptor values to the exact receipt structure and author residue."""
    def required(*names: str) -> Any:
        for name in names:
            if name in structural_features and structural_features[name] not in (None, ""):
                return structural_features[name]
        raise ValueError(f"STRUCTURAL_FEATURE_PROVENANCE_MISSING:{names[0]}")

    feature_pdb = str(required("pdb_id")).upper()
    feature_hash = str(required("structure_sha256", "source_structure_sha256")).lower()
    feature_chain = str(required("author_chain"))
    feature_residue = int(required("author_residue_number"))
    if "author_insertion_code" not in structural_features:
        raise ValueError("STRUCTURAL_FEATURE_PROVENANCE_MISSING:author_insertion_code")
    feature_icode = _normalize_icode(structural_features["author_insertion_code"])
    feature_wt = str(required("wt_aa", "wt")).upper()
    feature_partners = required("partner_chain_ids", "partner_chains")
    if isinstance(feature_partners, str):
        feature_partners = [part.strip() for part in feature_partners.split(",") if part.strip()]
    else:
        feature_partners = list(feature_partners)

    expected_partners = list(structural_context.partner_chain_ids)
    checks = {
        "pdb_id": feature_pdb == str(structural_context.pdb_id).upper(),
        "structure_sha256": feature_hash == str(structural_context.structure_sha256).lower(),
        "author_chain": feature_chain == str(structural_context.author_chain),
        "author_residue_number": feature_residue == int(structural_context.author_residue_number),
        "author_insertion_code": feature_icode == _normalize_icode(structural_context.author_insertion_code),
        "wt_aa": feature_wt == context.wt_aa == structural_context.mapped_wt_aa,
        "partner_chain_ids": sorted(map(str, feature_partners)) == sorted(map(str, expected_partners)),
    }
    identity_hash = candidate_identity.get("source_structure_sha256", candidate_identity.get("structure_sha256"))
    if identity_hash is None or str(identity_hash).lower() != feature_hash:
        checks["candidate_structure_sha256"] = False

    identity_pdb = candidate_identity.get("pdb_id")
    if identity_pdb is None or str(identity_pdb).upper() != feature_pdb:
        checks["candidate_pdb_id"] = False

    failed = [name for name, valid in checks.items() if not valid]
    if failed:
        raise ValueError("STRUCTURAL_FEATURE_IDENTITY_MISMATCH:" + ",".join(failed))

    return {
        "pdb_id": feature_pdb,
        "structure_sha256": feature_hash,
        "author_chain": feature_chain,
        "author_residue_number": feature_residue,
        "author_insertion_code": feature_icode,
        "wt_aa": feature_wt,
        "partner_chain_ids": sorted(map(str, feature_partners)),
    }


def _m3_abstention_from_receipt_error(error: str | None) -> str:
    if error in {"STRUCTURE_HASH_MISMATCH", "CANDIDATE_STRUCTURE_HASH_MISMATCH"}:
        return "M3_ABSTAIN_HASH_MISMATCH"
    if error in {"WT_RESIDUE_MISMATCH", "AUTHOR_RESIDUE_MISSING", "AUTHOR_RESIDUE_INVALID", "CANDIDATE_RECEIPT_IDENTITY_MISMATCH"}:
        return "M3_ABSTAIN_RESIDUE_MISMATCH"
    if error in {"STRUCTURAL_PARTITION_OVERLAP", "STRUCTURAL_PARTITION_DUPLICATE_CHAIN", "CANDIDATE_RECEIPT_PARTITION_MISMATCH", "DECLARED_CHAIN_MISSING", "MUTATION_CHAIN_NOT_EXACTLY_ONE_GROUP"}:
        return "M3_ABSTAIN_CHAIN_MISMATCH"
    return "M3_ABSTAIN_INVALID_RECEIPT"


class LiveM2M3Adapter:
    """Reusable fit-once, shadow-only M2/M3 assessment adapter."""

    def __init__(
        self,
        *,
        excluded_components: set[str] | frozenset[str] = frozenset(),
        fit_id: str = "deterministic-live-shadow",
        model_bundle: ModelBundle | None = None,
    ) -> None:
        self.bundle = model_bundle or prepare_model_bundle(
            excluded_components=excluded_components,
            fit_id=fit_id,
        )

    def assess(
        self,
        context: MutationContext,
        *,
        candidate_identity: Mapping[str, Any] | None = None,
        structural_receipt: Mapping[str, Any] | None = None,
        structural_features: Mapping[str, Any] | None = None,
    ) -> LiveAssessment:
        identity = dict(candidate_identity or {})
        m2_status = "M2_PASS"
        m2_prediction: float | None = None
        m3_status = "M3_ABSTAIN_NO_STRUCTURE"
        m3_prediction: float | None = None
        receipt_status: str | None = None
        descriptor_hash: str | None = None
        reasons: list[str] = []
        structural_context_provenance: dict[str, Any] | None = None
        structural_identity: dict[str, Any] | None = None
        inference_scope = "retrospective_cohort_trained_exploratory"
        training_overlap = _training_overlap_status(self.bundle, identity)

        if context.mutation_classification != SINGLE_SUBSTITUTION:
            if context.mutation_classification == MULTIPLE_SUBSTITUTIONS:
                m2_status = "M2_ABSTAIN_MULTI_MUTATION"
                m3_status = "M3_ABSTAIN_MULTI_MUTATION"
                reasons.append("MULTIPLE_SUBSTITUTIONS_NOT_SUPPORTED")
            else:
                m2_status = "M2_ABSTAIN_INVALID_LINEAGE"
                m3_status = "M3_ABSTAIN_MULTI_MUTATION" if context.mutation_classification in {"INSERTION", "DELETION", "COMPLEX_EDIT"} else "M3_ABSTAIN_NO_STRUCTURE"
                reasons.append(f"MUTATION_CONTEXT_{context.mutation_classification}")
        elif training_overlap:
            m2_status = "M2_ABSTAIN_TRAINING_OVERLAP"
            m3_status = "M3_ABSTAIN_MODEL_UNAVAILABLE"
            reasons.append("CANDIDATE_OVERLAPS_FITTED_TRAINING_RECORD")
        else:
            try:
                row = pd.DataFrame([_base_row(context)])
                transformed = __import__("prototype4.train_p6_2", fromlist=["add_chemistry_features"]).add_chemistry_features(row)
                m2_prediction = float(self.bundle.m2.estimator.predict(transformed[list(self.bundle.m2.feature_names)])[0])
                if not math.isfinite(m2_prediction):
                    raise ValueError("NONFINITE_M2_PREDICTION")
            except Exception as exc:
                m2_status = "M2_ABSTAIN_UNSUPPORTED_FEATURES"
                reasons.append(f"M2_INFERENCE_ERROR:{type(exc).__name__}")

        if context.mutation_classification != SINGLE_SUBSTITUTION:
            pass
        elif training_overlap:
            m3_status = "M3_ABSTAIN_MODEL_UNAVAILABLE"
            reasons.append("CANDIDATE_OVERLAPS_FITTED_TRAINING_RECORD")
        elif structural_receipt is None:
            reasons.append("STRUCTURE_RECEIPT_NOT_PROVIDED")
        elif not identity:
            m3_status = "M3_ABSTAIN_INVALID_RECEIPT"
            reasons.append("STRUCTURE_CANDIDATE_IDENTITY_NOT_PROVIDED")
        else:
            structural = structural_context_from_receipt(
                structural_receipt,
                candidate=identity,
                expected_wt_aa=context.wt_aa,
                sequence_position_zero_based=context.sequence_position_zero_based,
                receipt_reference=str(identity.get("receipt_reference", "")) or None,
            )
            receipt_status = structural.receipt_verification_status
            structural_context_provenance = structural.to_dict()
            if structural.status != STRUCTURAL_RECEIPT_PASS:
                m3_status = _m3_abstention_from_receipt_error(structural.reason)
                reasons.append(structural.reason or "STRUCTURAL_RECEIPT_INVALID")
            elif structural_features is None:
                m3_status = "M3_ABSTAIN_INCOMPLETE_FEATURES"
                reasons.append("STRUCTURAL_DESCRIPTORS_NOT_PROVIDED")
            else:
                missing = [
                    field for field in STRUCTURAL_DESCRIPTORS
                    if field not in structural_features or structural_features[field] in (None, "")
                ]
                if missing or str(structural_features.get("feature_status", "PASS")) != "PASS":
                    m3_status = "M3_ABSTAIN_INCOMPLETE_FEATURES"
                    reasons.append("STRUCTURAL_DESCRIPTORS_INCOMPLETE")
                else:
                    try:
                        mapping = _verify_parent_sequence_structure_mapping(
                            context,
                            structural_context=structural,
                            candidate_identity=identity,
                        )
                    except Exception as exc:
                        m3_status = "M3_ABSTAIN_SEQUENCE_STRUCTURE_MAPPING"
                        reasons.append(f"SEQUENCE_STRUCTURE_MAPPING:{type(exc).__name__}:{exc}")
                        mapping = None

                    if mapping is not None:
                        try:
                            feature_identity = _validate_structural_feature_identity(
                                structural_features,
                                structural_context=structural,
                                candidate_identity=identity,
                                context=context,
                            )
                            structural_identity = dict(feature_identity)
                        except Exception as exc:
                            m3_status = "M3_ABSTAIN_FEATURE_IDENTITY_MISMATCH"
                            reasons.append(str(exc))
                            feature_identity = None
                    else:
                        feature_identity = None

                    if mapping is not None and feature_identity is not None:
                        try:
                            descriptor_values = {
                                field: float(structural_features[field])
                                for field in STRUCTURAL_DESCRIPTORS
                            }
                            if not all(math.isfinite(value) for value in descriptor_values.values()):
                                raise ValueError("STRUCTURAL_DESCRIPTORS_NONFINITE")
                            row = _base_row(context) | descriptor_values
                            canonical = __import__("prototype4.train_p6_2", fromlist=["add_chemistry_features"])
                            frame = canonical.add_context_interactions(
                                canonical.add_chemistry_features(pd.DataFrame([row]))
                            )
                            m3_prediction = float(
                                self.bundle.m3.estimator.predict(
                                    frame[list(self.bundle.m3.feature_names)]
                                )[0]
                            )
                            if not math.isfinite(m3_prediction):
                                raise ValueError("NONFINITE_M3_PREDICTION")
                            descriptor_hash = canonical_sha256({
                                "descriptor_values": descriptor_values,
                                "feature_identity": feature_identity,
                                "sequence_structure_mapping": mapping,
                            })
                            m3_status = "M3_PASS"
                        except Exception as exc:
                            m3_status = "M3_ABSTAIN_MODEL_UNAVAILABLE"
                            reasons.append(f"M3_INFERENCE_ERROR:{type(exc).__name__}:{exc}")

        return LiveAssessment(
            candidate_id=context.candidate_id,
            parent_candidate_id=context.parent_candidate_id,
            mutation_context_version=context.mutation_context_version,
            parent_sequence_sha256=context.parent_sequence_sha256,
            child_sequence_sha256=context.child_sequence_sha256,
            mutation_events=tuple(event.to_dict() for event in context.mutation_events),
            mutation_classification=context.mutation_classification,
            m2_status=m2_status,
            m2_prediction=m2_prediction,
            m3_status=m3_status,
            m3_prediction=m3_prediction,
            structure_receipt_status=receipt_status,
            structure_descriptor_sha256=descriptor_hash,
            training_dataset_sha256=self.bundle.training_sha256,
            excluded_training_components=self.bundle.excluded_components,
            model_implementation_sha256=self.bundle.model_implementation_sha256,
            arise_assessment_status="TELEMETRY_ONLY_NOT_CONNECTED",
            ale_integration_status="ALE_INTEGRATION_BLOCKED_NO_VALIDATED_MAPPING",
            inference_scope=inference_scope,
            reason=";".join(reasons) if reasons else None,
            provenance=self.bundle.provenance(),
            structural_receipt_sha256=(canonical_sha256(dict(structural_receipt)) if isinstance(structural_receipt, Mapping) else None),
            structural_context_sha256=(canonical_sha256(structural_context_provenance) if structural_context_provenance is not None else None),
            candidate_identity_sha256=(candidate_identity_sha256(identity) if identity else None),
            verified_structural_context=structural_context_provenance,
            structural_identity=structural_identity,
        )


def attach_assessment(candidate: Any, assessment: LiveAssessment) -> None:
    metadata = getattr(candidate, "metadata", None)
    if not isinstance(metadata, dict):
        raise ValueError("candidate metadata must be a dictionary")
    metadata["live_m2m3_assessment"] = assessment.to_dict()
    metadata["live_m2m3_shadow"] = True


@dataclass(slots=True)
class LiveAssessmentLedger:
    records: list[LiveAssessment] = field(default_factory=list)

    def add(self, assessment: LiveAssessment) -> None:
        self.records.append(assessment)

    def summary(self) -> dict[str, Any]:
        def count(field: str, value: str) -> int:
            return sum(getattr(record, field) == value for record in self.records)

        m3_pass = count("m3_status", "M3_PASS")
        telemetry_records = count(
            "arise_assessment_status", "TELEMETRY_ONLY_NOT_CONNECTED"
        )
        return {
            "candidate_count": len(self.records),
            "m2_pass": count("m2_status", "M2_PASS"),
            "m2_abstain": sum(record.m2_status != "M2_PASS" for record in self.records),
            "m3_pass": m3_pass,
            "m3_abstain": sum(record.m3_status != "M3_PASS" for record in self.records),
            "m3_production_pass_observed": bool(m3_pass),
            "m3_production_status": (
                "PRODUCTION_M3_PASS_OBSERVED" if m3_pass
                else "PRODUCTION_M3_NOT_DEMONSTRATED_NO_PASS"
            ),
            "receipt_pass": count("structure_receipt_status", "PASS"),
            "receipt_abstain": sum(record.structure_receipt_status not in {None, "PASS"} for record in self.records),
            "receipt_not_provided": count("m3_status", "M3_ABSTAIN_NO_STRUCTURE"),
            "arise_assessment_telemetry_records": telemetry_records,
            "arise_assessments_connected": 0,
            "ale_signals_delivered": 0,
            "ale_integration_status": "ALE_INTEGRATION_BLOCKED_NO_VALIDATED_MAPPING",
            "shadow_fitness_changes": 0,
            "experimental_labels_present": False,
        }

    def write_artifacts(self, output_dir: str | Path, *, context_summary: Mapping[str, Any], runtime_seconds: float | None = None, random_seeds: list[int] | None = None) -> dict[str, Any]:
        output = Path(output_dir).expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"LIVE_SHADOW_OUTPUT_ALREADY_EXISTS:{output}")
        output.mkdir(parents=True)
        paths: list[Path] = []

        provenance = output / "live_model_assessment_provenance.jsonl"
        with provenance.open("w", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(json.dumps(record.to_dict(), sort_keys=True, allow_nan=False) + "\n")
        paths.append(provenance)

        context_path = output / "live_mutation_context_summary.json"
        context_path.write_text(json.dumps(context_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths.append(context_path)

        metrics = output / "live_m2m3_metrics.json"
        metrics.write_text(json.dumps(self.summary(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths.append(metrics)

        decisions = output / "live_gate_decisions.csv"
        fields = ["candidate_id", "m2_status", "m2_prediction", "m3_status", "m3_prediction", "structure_receipt_status", "reason", "arise_assessment_status", "ale_integration_status"]
        with decisions.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in self.records:
                row = record.to_dict()
                writer.writerow({field: row[field] for field in fields})
        paths.append(decisions)

        summary = output / "live_integration_summary.json"
        computed = self.summary()
        summary.write_text(json.dumps({
            "execution_status": "PASS",
            "mode": "SHADOW_ONLY",
            "fitness_changes_attributable_to_shadow": 0,
            "runtime_seconds": runtime_seconds,
            "random_seeds": random_seeds or [],
            "m2_scoring_integration": "SHADOW_SCORING_EXECUTED" if computed["m2_pass"] else "NO_M2_PASS_OBSERVED",
            "m3_scoring_integration": computed["m3_production_status"],
            "arise_assessment_integration": "TELEMETRY_ONLY_NOT_CONNECTED",
            "ale_integration": "BLOCKED",
            "ale_block_reason": "ALE_INTEGRATION_BLOCKED_NO_VALIDATED_MAPPING",
            "experimental_labels_present": False,
            **computed,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths.append(summary)

        manifest = output / "live_integration_manifest.json"
        manifest.write_text(json.dumps({
            "status": "PASS",
            "mode": "SHADOW_ONLY",
            "output_files": [path.name for path in paths] + ["live_integration_manifest.json", "live_integrity_hashes.txt"],
            "model_provenance": self.records[0].provenance if self.records else {},
            "experimental_labels_present": False,
            "m2m3_changes_fitness": False,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths.append(manifest)

        integrity = output / "live_integrity_hashes.txt"
        with integrity.open("w", encoding="utf-8") as handle:
            for path in paths:
                handle.write(f"{sha256_file(path)}  {path.name}\n")
        paths.append(integrity)
        return {"output_dir": str(output), **self.summary()}
