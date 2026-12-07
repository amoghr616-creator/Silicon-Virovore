"""Evidence-gated, mutation-specific ALE proposal policy.

This module is deliberately separate from the legacy positional ALE policy.
It consumes only exact, receipt-verified single-substitution LiveAssessment
records and changes only the probability of that exact (position, WT, MUT)
proposal. Unassessed proposals retain neutral baseline weight.

The policy is experimental and must remain disabled by default.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Mapping, Sequence

from src.mutation_context import (
    SINGLE_SUBSTITUTION,
    MutationContext,
    sha256_sequence,
)


AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
POLICY_VERSION = "mutation-specific-ale-v1"


@dataclass(frozen=True, slots=True)
class MutationSpecificALEConfig:
    """Frozen proposal-policy constants; not fitted on experimental labels."""

    exploration_floor: float = 0.20
    max_weight_ratio: float = 3.0
    clip_abs_m3_ddg: float = 2.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.exploration_floor) or not 0.0 < self.exploration_floor <= 1.0:
            raise ValueError("exploration_floor must be finite and in (0, 1]")
        if not math.isfinite(self.max_weight_ratio) or self.max_weight_ratio < 1.0:
            raise ValueError("max_weight_ratio must be finite and >= 1")
        if not math.isfinite(self.clip_abs_m3_ddg) or self.clip_abs_m3_ddg <= 0:
            raise ValueError("clip_abs_m3_ddg must be finite and positive")


@dataclass(frozen=True, slots=True)
class MutationAssessmentEvidence:
    """A LiveAssessment plus the exact context/receipt used to produce it."""

    context: MutationContext
    assessment: Any
    candidate_identity: Mapping[str, Any]
    structural_receipt: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class MutationProposal:
    position_zero_based: int
    wt_aa: str
    mut_aa: str

    @property
    def key(self) -> tuple[int, str, str]:
        return (self.position_zero_based, self.wt_aa, self.mut_aa)

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_zero_based": self.position_zero_based,
            "position_one_based": self.position_zero_based + 1,
            "wt_aa": self.wt_aa,
            "mut_aa": self.mut_aa,
        }


@dataclass(frozen=True, slots=True)
class MutationProposalDecision:
    position_zero_based: int
    wt_aa: str
    mut_aa: str
    policy_action: str
    proposal_weight: float
    proposal_probability: float
    m2_prediction: float | None
    m3_prediction: float | None
    assessment_candidate_id: str | None
    receipt_sha256: str | None
    descriptor_sha256: str | None
    reason: str | None
    inference_scope: str | None
    candidate_identity_sha256: str | None
    structural_context_sha256: str | None
    training_dataset_sha256: str | None
    model_implementation_sha256: str | None
    policy_version: str
    policy_config_sha256: str
    exploration_floor: float
    max_weight_ratio: float
    clip_abs_m3_ddg: float
    transform_beta: float
    sampling_probability_at_draw: float | None = None
    sampling_draw_index: int | None = None
    remaining_proposal_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _VerifiedEvidence:
    m2_prediction: float | None
    m3_prediction: float
    assessment_candidate_id: str
    receipt_sha256: str
    descriptor_sha256: str
    structure_scope_sha256: str
    run_id: str | None
    generation: int | None
    parent_candidate_id: str | None
    inference_scope: str
    candidate_identity_sha256: str
    structural_context_sha256: str
    training_dataset_sha256: str
    model_implementation_sha256: str


@dataclass(frozen=True, slots=True)
class _RejectedEvidence:
    reason: str
    assessment_candidate_id: str | None = None


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalise_icode(value: Any) -> str:
    if value is None:
        return ""
    try:
        if isinstance(value, float) and math.isnan(value):
            return ""
    except TypeError:
        pass
    return str(value).strip().upper()


def _structure_scope(structural_context: Mapping[str, Any]) -> dict[str, Any]:
    """Identity shared across residues in one target/partner complex."""
    return {
        "pdb_id": str(structural_context.get("pdb_id") or "").upper(),
        "structure_sha256": str(structural_context.get("structure_sha256") or "").lower(),
        "model_id": str(structural_context.get("model_id") or ""),
        "target_chain": str(structural_context.get("target_chain") or ""),
        "author_chain": str(structural_context.get("author_chain") or ""),
        "partner_chain_ids": sorted(str(x) for x in structural_context.get("partner_chain_ids", ())),
    }


def mutation_specific_candidate_id(
    run_id: str | None,
    generation: int,
    parent_sequence: str,
    position_zero_based: int,
    wt_aa: str,
    mut_aa: str,
) -> str:
    """Stable identity for a pre-scored, exact mutation proposal."""
    parent_sha = sha256_sequence(parent_sequence.upper())
    return (
        f"{run_id or 'run'}:g{int(generation)}:mut:"
        f"{parent_sha[:12]}:{int(position_zero_based)}:{wt_aa.upper()}{mut_aa.upper()}"
    )


def _event_key(context: MutationContext) -> tuple[str, int, str, str]:
    if context.mutation_classification != SINGLE_SUBSTITUTION:
        raise ValueError("MUTATION_SPECIFIC_POLICY_REQUIRES_SINGLE_SUBSTITUTION")
    if context.parent_sequence is None or context.parent_sequence_sha256 is None:
        raise ValueError("MUTATION_SPECIFIC_POLICY_PARENT_SEQUENCE_MISSING")
    if context.sequence_position_zero_based is None or context.wt_aa is None or context.mut_aa is None:
        raise ValueError("MUTATION_SPECIFIC_POLICY_EVENT_IDENTITY_MISSING")
    return (
        context.parent_sequence_sha256,
        int(context.sequence_position_zero_based),
        str(context.wt_aa),
        str(context.mut_aa),
    )


class MutationSpecificALEPolicy:
    """Exact-substitution proposal policy with Stage 1 receipt re-verification.

    `assessment_records` are records produced by LiveM2M3Adapter for virtual or
    explicitly generated single-substitution proposals. The current parent
    sequence hash must match exactly. Evidence for A->V cannot affect A->K or
    A->G at the same position.
    """

    def __init__(
        self,
        *,
        config: MutationSpecificALEConfig | None = None,
        receipt_verifier: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self.config = config or MutationSpecificALEConfig()
        self._beta = math.log(self.config.max_weight_ratio) / (2.0 * self.config.clip_abs_m3_ddg)
        self.policy_config_sha256 = _canonical_sha256({
            "policy_version": POLICY_VERSION,
            **asdict(self.config),
            "transform": "exp(beta * clip(-m3_ddg, -clip_abs, +clip_abs))",
            "exploration_mixture": "(1-epsilon)*normalized_weights + epsilon/uniform_count",
        })
        self._receipt_verifier = receipt_verifier or self._default_receipt_verifier
        self._verified: dict[tuple[str, int, str, str], _VerifiedEvidence] = {}
        self._rejected: dict[tuple[str, int, str, str], _RejectedEvidence] = {}
        self._ambiguous_keys: set[tuple[str, int, str, str]] = set()
        self._used_proposals: set[tuple[int, str, str]] = set()
        self.audit: dict[str, int] = {
            "records_seen": 0,
            "records_verified": 0,
            "records_rejected": 0,
            "duplicate_or_conflicting_proposals": 0,
            "m3_guided_proposals": 0,
        }

    @staticmethod
    def _default_receipt_verifier(
        receipt: Mapping[str, Any], candidate_identity: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from src.p4_integrated_gate import verify_structural_validation_receipt

        return verify_structural_validation_receipt(dict(receipt), dict(candidate_identity))

    @staticmethod
    def _is_live_assessment(value: Any) -> bool:
        # Delayed import avoids a module cycle while still requiring the exact
        # adapter result type rather than accepting arbitrary score dictionaries.
        from src.p4_live_m2m3_adapter import LiveAssessment

        return type(value) is LiveAssessment

    def _validate_record(
        self, record: MutationAssessmentEvidence
    ) -> tuple[_VerifiedEvidence | None, str | None, tuple[str, int, str, str] | None]:
        context = record.context
        assessment = record.assessment
        try:
            key = _event_key(context)
        except Exception as exc:
            return None, str(exc), None

        if not self._is_live_assessment(assessment):
            return None, "ASSESSMENT_NOT_LIVE_M2M3_ADAPTER_RESULT", key
        if assessment.m3_status != "M3_PASS":
            return None, f"M3_STATUS_{assessment.m3_status}", key
        if assessment.structure_receipt_status != "PASS":
            return None, "STRUCTURAL_RECEIPT_NOT_PASS", key
        if not isinstance(record.structural_receipt, Mapping):
            return None, "STRUCTURAL_RECEIPT_MISSING", key
        if not isinstance(record.candidate_identity, Mapping) or not record.candidate_identity:
            return None, "CANDIDATE_IDENTITY_MISSING", key
        identity_candidate_id = record.candidate_identity.get("candidate_id")
        if identity_candidate_id is not None and str(identity_candidate_id) != str(context.candidate_id):
            return None, "CANDIDATE_IDENTITY_ID_MISMATCH", key
        try:
            m3_prediction = float(assessment.m3_prediction)
        except (TypeError, ValueError, OverflowError):
            return None, "M3_PREDICTION_MISSING_OR_INVALID", key
        if not math.isfinite(m3_prediction):
            return None, "M3_PREDICTION_NONFINITE", key
        descriptor_sha = str(assessment.structure_descriptor_sha256 or "").lower()
        if len(descriptor_sha) != 64 or any(ch not in "0123456789abcdef" for ch in descriptor_sha):
            return None, "STRUCTURAL_DESCRIPTOR_HASH_INVALID", key
        if not isinstance(assessment.provenance, Mapping):
            return None, "MODEL_PROVENANCE_MISSING", key
        if not isinstance(assessment.inference_scope, str) or not assessment.inference_scope.strip():
            return None, "INFERENCE_SCOPE_MISSING", key

        # The assessment is bound to the exact candidate and mutation event.
        expected_events = tuple(event.to_dict() for event in context.mutation_events)
        if assessment.candidate_id != context.candidate_id:
            return None, "ASSESSMENT_CANDIDATE_ID_MISMATCH", key
        if assessment.parent_candidate_id != context.parent_candidate_id:
            return None, "ASSESSMENT_PARENT_ID_MISMATCH", key
        if assessment.mutation_context_version != context.mutation_context_version:
            return None, "ASSESSMENT_CONTEXT_VERSION_MISMATCH", key
        if assessment.parent_sequence_sha256 != context.parent_sequence_sha256:
            return None, "ASSESSMENT_PARENT_SEQUENCE_HASH_MISMATCH", key
        if assessment.child_sequence_sha256 != context.child_sequence_sha256:
            return None, "ASSESSMENT_CHILD_SEQUENCE_HASH_MISMATCH", key
        if assessment.mutation_classification != context.mutation_classification:
            return None, "ASSESSMENT_MUTATION_CLASSIFICATION_MISMATCH", key
        if tuple(assessment.mutation_events) != expected_events:
            return None, "ASSESSMENT_MUTATION_EVENT_MISMATCH", key

        try:
            from src.p4_live_m2m3_adapter import (
                EXPECTED_TRAINING_SHA256, EXPECTED_TRAINING_SOURCE_SHA256,
            )
            if assessment.training_dataset_sha256 != EXPECTED_TRAINING_SHA256:
                return None, "ASSESSMENT_TRAINING_DATASET_HASH_MISMATCH", key
            if assessment.model_implementation_sha256 != EXPECTED_TRAINING_SOURCE_SHA256:
                return None, "ASSESSMENT_MODEL_IMPLEMENTATION_HASH_MISMATCH", key
            if assessment.provenance.get("training_dataset_sha256") != EXPECTED_TRAINING_SHA256:
                return None, "MODEL_PROVENANCE_TRAINING_DATASET_HASH_MISMATCH", key
            if assessment.provenance.get("model_implementation_sha256") != EXPECTED_TRAINING_SOURCE_SHA256:
                return None, "MODEL_PROVENANCE_IMPLEMENTATION_HASH_MISMATCH", key
        except Exception as exc:
            return None, f"FROZEN_MODEL_PROVENANCE_CHECK_ERROR:{type(exc).__name__}", key

        fitted_components = set(map(str, assessment.provenance.get("training_components", ())))
        excluded_components = set(map(str, assessment.excluded_training_components))
        provenance_excluded = set(map(str, assessment.provenance.get("excluded_training_components", ())))
        if fitted_components != set(map(str, assessment.provenance.get("training_components", ()))):
            return None, "MODEL_TRAINING_COMPONENT_PROVENANCE_INVALID", key
        if excluded_components != provenance_excluded:
            return None, "MODEL_EXCLUDED_COMPONENT_PROVENANCE_MISMATCH", key
        if fitted_components & excluded_components:
            return None, "MODEL_TRAINING_AND_EXCLUDED_COMPONENTS_OVERLAP", key

        # Confirm the target PDB's complete IF30 component set from the
        # adapter's frozen-cohort index. If the target PDB occurs in P6.2,
        # every associated component must be excluded from the fit.
        target_pdb = str(record.candidate_identity.get("pdb_id") or "").upper()
        pdb_component_index = assessment.provenance.get("pdb_component_index")
        if not isinstance(pdb_component_index, Mapping):
            return None, "MODEL_PDB_COMPONENT_INDEX_MISSING", key
        indexed_components = set(map(str, pdb_component_index.get(target_pdb, ())))
        if indexed_components and not indexed_components.issubset(excluded_components):
            return None, "TARGET_PDB_COMPONENTS_NOT_FULLY_EXCLUDED", key

        target_component = (
            record.candidate_identity.get("if30_group")
            or record.candidate_identity.get("heldout_group")
        )
        if target_component is not None:
            target_component = str(target_component)
            if indexed_components and target_component not in indexed_components:
                return None, "TARGET_COMPONENT_PDB_MAPPING_MISMATCH", key
            if target_component in fitted_components:
                return None, "TARGET_COMPONENT_PRESENT_IN_MODEL_TRAINING", key
            if target_component in set(map(str, assessment.provenance.get("pdb_component_index", {}).get(target_pdb, ()))) and target_component not in excluded_components:
                return None, "TARGET_COMPONENT_NOT_DECLARED_EXCLUDED", key

        # These provenance fields are emitted by the hardened adapter. Older
        # LiveAssessment records lacking them deliberately fail closed.
        receipt_sha = _canonical_sha256(dict(record.structural_receipt))
        if getattr(assessment, "structural_receipt_sha256", None) != receipt_sha:
            return None, "ASSESSMENT_RECEIPT_HASH_MISMATCH", key
        verified_context = getattr(assessment, "verified_structural_context", None)
        context_sha = getattr(assessment, "structural_context_sha256", None)
        if not isinstance(verified_context, Mapping) or not context_sha:
            return None, "ASSESSMENT_STRUCTURAL_CONTEXT_PROVENANCE_MISSING", key
        if _canonical_sha256(dict(verified_context)) != context_sha:
            return None, "ASSESSMENT_STRUCTURAL_CONTEXT_HASH_MISMATCH", key
        if verified_context.get("status") != "STRUCTURAL_RECEIPT_PASS" or verified_context.get("receipt_verification_status") != "PASS":
            return None, "ASSESSMENT_STRUCTURAL_CONTEXT_NOT_VERIFIED", key
        if int(verified_context.get("sequence_position_zero_based", -1)) != int(context.sequence_position_zero_based):
            return None, "STRUCTURAL_SEQUENCE_POSITION_MISMATCH", key
        if str(verified_context.get("mapped_wt_aa", "")).upper() != str(context.wt_aa).upper():
            return None, "STRUCTURAL_MAPPED_WT_MISMATCH", key

        # Re-verify Stage 1 at the ALE boundary. This is intentionally not
        # satisfied by a raw receipt or by a caller-supplied PASS string.
        try:
            receipt_result = self._receipt_verifier(
                dict(record.structural_receipt), dict(record.candidate_identity)
            )
        except Exception as exc:
            return None, f"STAGE1_RECEIPT_VERIFIER_ERROR:{type(exc).__name__}", key
        if not isinstance(receipt_result, Mapping) or receipt_result.get("valid") is not True:
            reason = receipt_result.get("error_code") if isinstance(receipt_result, Mapping) else None
            return None, f"STAGE1_RECEIPT_REJECTED:{reason or 'INVALID'}", key

        # Candidate identity hash must match the exact identity used by M3.
        identity_sha = getattr(assessment, "candidate_identity_sha256", None)
        if not identity_sha:
            return None, "ASSESSMENT_CANDIDATE_IDENTITY_HASH_MISSING", key
        try:
            from src.p4_live_m2m3_adapter import candidate_identity_sha256

            if candidate_identity_sha256(record.candidate_identity) != identity_sha:
                return None, "ASSESSMENT_CANDIDATE_IDENTITY_HASH_MISMATCH", key
        except Exception as exc:
            return None, f"CANDIDATE_IDENTITY_FINGERPRINT_ERROR:{type(exc).__name__}", key

        structural_identity = getattr(assessment, "structural_identity", None)
        if not isinstance(structural_identity, Mapping):
            return None, "ASSESSMENT_STRUCTURAL_FEATURE_IDENTITY_MISSING", key

        # Cross-check the descriptor identity against the Stage 1-verified
        # structural context and candidate identity.
        checks = {
            "pdb_id": str(structural_identity.get("pdb_id", "")).upper() == str(verified_context.get("pdb_id", "")).upper(),
            "structure_sha256": str(structural_identity.get("structure_sha256", "")).lower() == str(verified_context.get("structure_sha256", "")).lower(),
            "author_chain": str(structural_identity.get("author_chain", "")) == str(verified_context.get("author_chain", "")),
            "author_residue_number": int(structural_identity.get("author_residue_number", -10**9)) == int(verified_context.get("author_residue_number", 10**9)),
            "author_insertion_code": _normalise_icode(structural_identity.get("author_insertion_code")) == _normalise_icode(verified_context.get("author_insertion_code")),
            "wt_aa": str(structural_identity.get("wt_aa", "")).upper() == str(context.wt_aa).upper(),
            "partner_chain_ids": sorted(map(str, structural_identity.get("partner_chain_ids", ()))) == sorted(map(str, verified_context.get("partner_chain_ids", ()))),
        }
        failed = [name for name, valid in checks.items() if not valid]
        if failed:
            return None, "STRUCTURAL_PROVENANCE_MISMATCH:" + ",".join(failed), key

        # The exact parent sequence hash is part of the proposal key. This
        # stops evidence from transferring to a different sequence background.
        if context.parent_sequence is None or sha256_sequence(context.parent_sequence) != key[0]:
            return None, "PARENT_SEQUENCE_HASH_MISMATCH", key
        expected_candidate_id = mutation_specific_candidate_id(
            context.run_id, context.generation, context.parent_sequence,
            context.sequence_position_zero_based, context.wt_aa, context.mut_aa,
        )
        if context.candidate_id != expected_candidate_id:
            return None, "MUTATION_PROPOSAL_CANDIDATE_ID_MISMATCH", key

        scope = _structure_scope(verified_context)
        if not scope["pdb_id"] or not scope["structure_sha256"] or not scope["author_chain"] or not scope["partner_chain_ids"]:
            return None, "STRUCTURAL_SCOPE_INCOMPLETE", key
        m2_prediction: float | None = None
        if assessment.m2_status == "M2_PASS":
            try:
                candidate_m2 = float(assessment.m2_prediction)
                if math.isfinite(candidate_m2):
                    m2_prediction = candidate_m2
            except (TypeError, ValueError, OverflowError):
                m2_prediction = None
        verified = _VerifiedEvidence(
            m2_prediction=m2_prediction,
            m3_prediction=m3_prediction,
            assessment_candidate_id=str(assessment.candidate_id),
            receipt_sha256=receipt_sha,
            descriptor_sha256=str(assessment.structure_descriptor_sha256),
            structure_scope_sha256=_canonical_sha256(scope),
            run_id=context.run_id,
            generation=context.generation,
            parent_candidate_id=context.parent_candidate_id,
            inference_scope=str(assessment.inference_scope),
            candidate_identity_sha256=str(identity_sha),
            structural_context_sha256=str(context_sha),
            training_dataset_sha256=str(assessment.training_dataset_sha256),
            model_implementation_sha256=str(assessment.model_implementation_sha256),
        )
        return verified, None, key

    def load_assessments(self, records: Sequence[MutationAssessmentEvidence | Mapping[str, Any]]) -> dict[str, int]:
        """Validate and index exact proposal assessments; invalid entries abstain."""
        self._verified.clear()
        self._rejected.clear()
        self._ambiguous_keys.clear()
        self.audit = {
            "records_seen": 0,
            "records_verified": 0,
            "records_rejected": 0,
            "duplicate_or_conflicting_proposals": 0,
            "m3_guided_proposals": 0,
        }
        candidates: dict[tuple[str, int, str, str], list[tuple[_VerifiedEvidence | None, str | None]]] = {}
        for raw in records:
            self.audit["records_seen"] += 1
            if isinstance(raw, MutationAssessmentEvidence):
                record = raw
            elif isinstance(raw, Mapping):
                try:
                    record = MutationAssessmentEvidence(
                        context=raw["context"],
                        assessment=raw["assessment"],
                        candidate_identity=raw["candidate_identity"],
                        structural_receipt=raw.get("structural_receipt"),
                    )
                except Exception:
                    self.audit["records_rejected"] += 1
                    continue
            else:
                self.audit["records_rejected"] += 1
                continue
            try:
                verified, reason, key = self._validate_record(record)
            except Exception as exc:
                # Malformed assessment provenance must produce an explicit
                # fallback decision, never crash the proposal generator.
                try:
                    key = _event_key(record.context)
                except Exception:
                    key = None
                verified = None
                reason = f"ASSESSMENT_VALIDATION_ERROR:{type(exc).__name__}"
            if key is None:
                self.audit["records_rejected"] += 1
                continue
            candidates.setdefault(key, []).append((verified, reason))

        for key, entries in candidates.items():
            if len(entries) != 1:
                self.audit["duplicate_or_conflicting_proposals"] += 1
                self.audit["records_rejected"] += len(entries)
                self._ambiguous_keys.add(key)
                self._rejected[key] = _RejectedEvidence("DUPLICATE_OR_CONFLICTING_PROPOSAL_ASSESSMENTS")
                continue
            verified, reason = entries[0]
            if verified is None:
                self.audit["records_rejected"] += 1
                self._rejected[key] = _RejectedEvidence(reason or "ASSESSMENT_REJECTED")
            else:
                self.audit["records_verified"] += 1
                self._verified[key] = verified

        # Do not combine predictions derived from multiple structural contexts
        # for one parent sequence. Ambiguous scope invalidates those keys.
        scopes_by_parent: dict[str, set[str]] = {}
        for key, evidence in self._verified.items():
            scopes_by_parent.setdefault(key[0], set()).add(evidence.structure_scope_sha256)
        ambiguous_parents = {parent for parent, scopes in scopes_by_parent.items() if len(scopes) > 1}
        if ambiguous_parents:
            for key in list(self._verified):
                if key[0] in ambiguous_parents:
                    del self._verified[key]
                    self._rejected[key] = _RejectedEvidence("MULTIPLE_STRUCTURAL_SCOPES_FOR_PARENT_SEQUENCE")
                    self.audit["records_verified"] -= 1
                    self.audit["records_rejected"] += 1
        self.audit["m3_guided_proposals"] = len(self._verified)
        return dict(self.audit)

    def _weight_for_key(
        self, key: tuple[str, int, str, str], *,
        run_id: str | None, generation: int | None, parent_candidate_id: str | None,
    ) -> tuple[float, str, _VerifiedEvidence | None, str | None]:
        evidence = self._verified.get(key)
        if evidence is not None and (
            evidence.run_id != run_id
            or evidence.generation != generation
            or evidence.parent_candidate_id != parent_candidate_id
        ):
            return 1.0, "ABSTAIN_FALLBACK", None, "ASSESSMENT_RUN_GENERATION_OR_PARENT_MISMATCH"
        if evidence is not None:
            clip = self.config.clip_abs_m3_ddg
            improvement = max(-clip, min(clip, -evidence.m3_prediction))
            weight = math.exp(self._beta * improvement)
            return weight, "M3_GUIDED", evidence, None
        rejected = self._rejected.get(key)
        if rejected is not None:
            return 1.0, "ABSTAIN_FALLBACK", None, rejected.reason
        return 1.0, "ABSTAIN_FALLBACK", None, "NO_VERIFIED_PROPOSAL_ASSESSMENT"

    def distribution(
        self, parent_sequence: str, *, run_id: str | None, generation: int, parent_candidate_id: str | None
    ) -> tuple[list[MutationProposal], list[float], list[MutationProposalDecision]]:
        parent = parent_sequence.upper()
        if not parent or any(aa not in AA_ALPHABET for aa in parent):
            raise ValueError("parent_sequence must contain canonical amino acids")
        parent_sha = sha256_sequence(parent)
        proposals = [
            MutationProposal(position, wt, mut)
            for position, wt in enumerate(parent)
            for mut in AA_ALPHABET
            if mut != wt
        ]
        scored: list[tuple[float, str, _VerifiedEvidence | None, str | None]] = []
        for proposal in proposals:
            key = (parent_sha, *proposal.key)
            scored.append(self._weight_for_key(
                key, run_id=run_id, generation=generation,
                parent_candidate_id=parent_candidate_id,
            ))
        raw_weights = [entry[0] for entry in scored]
        total = sum(raw_weights)
        guided = [weight / total for weight in raw_weights]
        n = len(proposals)
        epsilon = self.config.exploration_floor
        probabilities = [
            (1.0 - epsilon) * p + epsilon / n
            for p in guided
        ]
        # Normalise only for floating-point error; this does not alter the
        # bounded ratio or the explicit uniform exploration mixture.
        norm = sum(probabilities)
        probabilities = [p / norm for p in probabilities]

        decisions: list[MutationProposalDecision] = []
        for proposal, probability, (weight, action, evidence, reason) in zip(proposals, probabilities, scored):
            decisions.append(MutationProposalDecision(
                position_zero_based=proposal.position_zero_based,
                wt_aa=proposal.wt_aa,
                mut_aa=proposal.mut_aa,
                policy_action=action,
                proposal_weight=weight,
                proposal_probability=probability,
                m2_prediction=evidence.m2_prediction if evidence else None,
                m3_prediction=evidence.m3_prediction if evidence else None,
                assessment_candidate_id=evidence.assessment_candidate_id if evidence else None,
                receipt_sha256=evidence.receipt_sha256 if evidence else None,
                descriptor_sha256=evidence.descriptor_sha256 if evidence else None,
                reason=reason,
                inference_scope=evidence.inference_scope if evidence else None,
                candidate_identity_sha256=evidence.candidate_identity_sha256 if evidence else None,
                structural_context_sha256=evidence.structural_context_sha256 if evidence else None,
                training_dataset_sha256=evidence.training_dataset_sha256 if evidence else None,
                model_implementation_sha256=evidence.model_implementation_sha256 if evidence else None,
                policy_version=POLICY_VERSION,
                policy_config_sha256=self.policy_config_sha256,
                exploration_floor=self.config.exploration_floor,
                max_weight_ratio=self.config.max_weight_ratio,
                clip_abs_m3_ddg=self.config.clip_abs_m3_ddg,
                transform_beta=self._beta,
            ))
        return proposals, probabilities, decisions

    def eligible_proposal_count(
        self, parent_sequence: str, *, run_id: str | None, generation: int,
        parent_candidate_id: str | None,
    ) -> int:
        parent_sha = sha256_sequence(parent_sequence.upper())
        return sum(
            key[0] == parent_sha
            and item.run_id == run_id
            and item.generation == generation
            and item.parent_candidate_id == parent_candidate_id
            for key, item in self._verified.items()
        )

    def reset_generation(self) -> None:
        """Reset no-replacement sampling state before a new population."""
        self._used_proposals.clear()

    def generate_population(
        self,
        parent_sequence: str,
        *,
        pop_size: int,
        mutation_rate: float,
        run_id: str | None,
        generation: int,
        parent_candidate_id: str | None,
        seed: int | None = None,
    ) -> tuple[list[str], list[MutationProposalDecision]]:
        """Generate single-substitution candidates from exact proposal weights."""
        if pop_size < 0:
            raise ValueError("pop_size cannot be negative")
        parent = parent_sequence.upper()
        if not parent or any(aa not in AA_ALPHABET for aa in parent):
            raise ValueError("parent_sequence must contain canonical amino acids")
        if not math.isfinite(float(mutation_rate)) or not 0.0 <= float(mutation_rate) <= 1.0:
            raise ValueError("mutation_rate must be finite and within [0, 1]")
        event_budget = int(math.floor(len(parent) * float(mutation_rate) + 0.5))
        if event_budget != 1:
            raise ValueError(
                "MUTATION_SPECIFIC_ALE_REQUIRES_EXACTLY_ONE_SUBSTITUTION_PER_PROPOSAL"
            )
        proposals, probabilities, decisions = self.distribution(
            parent, run_id=run_id, generation=generation,
            parent_candidate_id=parent_candidate_id,
        )
        rng = random.Random(seed) if seed is not None else random
        cumulative: list[float] = []
        running = 0.0
        for probability in probabilities:
            running += probability
            cumulative.append(running)
        children: list[str] = []
        selected_decisions: list[MutationProposalDecision] = []
        for _ in range(pop_size):
            available = [i for i, proposal in enumerate(proposals) if proposal.key not in self._used_proposals]
            if not available:
                raise ValueError("MUTATION_SPECIFIC_ALE_PROPOSAL_SPACE_EXHAUSTED")
            remaining_total = sum(probabilities[i] for i in available)
            draw = rng.random() * remaining_total
            cumulative_remaining = 0.0
            selected_index = available[-1]
            for index in available:
                cumulative_remaining += probabilities[index]
                if draw < cumulative_remaining:
                    selected_index = index
                    break
            proposal = proposals[selected_index]
            self._used_proposals.add(proposal.key)
            child = parent[:proposal.position_zero_based] + proposal.mut_aa + parent[proposal.position_zero_based + 1:]
            children.append(child)
            # Record the actual conditional sampling probability after
            # without-replacement proposals already selected in this batch.
            selected_decisions.append(replace(
                decisions[selected_index],
                sampling_probability_at_draw=probabilities[selected_index] / remaining_total,
                sampling_draw_index=len(children),
                remaining_proposal_count=len(available),
            ))
        return children, selected_decisions
