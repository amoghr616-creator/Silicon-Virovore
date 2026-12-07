"""Versioned mutation lineage and structural-context provenance.

This module records sequence provenance only.  It intentionally does not
score mutations, alter candidate selection, or infer structure.  Existing
mutation operators currently return sequences rather than operation records;
the equal-length fallback is therefore explicitly labelled as reconstructed
from an unambiguous coordinate-preserving sequence difference.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping


CONTRACT_VERSION = "1.0"
AA_POOL = frozenset("ACDEFGHIKLMNPQRSTVWY")

ROOT_NO_PARENT = "ROOT_NO_PARENT"
IDENTICAL_SEQUENCE = "IDENTICAL_SEQUENCE"
SINGLE_SUBSTITUTION = "SINGLE_SUBSTITUTION"
MULTIPLE_SUBSTITUTIONS = "MULTIPLE_SUBSTITUTIONS"
INSERTION = "INSERTION"
DELETION = "DELETION"
COMPLEX_EDIT = "COMPLEX_EDIT"
AMBIGUOUS_LINEAGE = "AMBIGUOUS_LINEAGE"
INVALID_SEQUENCE = "INVALID_SEQUENCE"
UNSUPPORTED_OPERATION = "UNSUPPORTED_OPERATION"

SEQUENCE_CLASSIFICATIONS = frozenset({
    ROOT_NO_PARENT,
    IDENTICAL_SEQUENCE,
    SINGLE_SUBSTITUTION,
    MULTIPLE_SUBSTITUTIONS,
    INSERTION,
    DELETION,
    COMPLEX_EDIT,
    AMBIGUOUS_LINEAGE,
    INVALID_SEQUENCE,
    UNSUPPORTED_OPERATION,
})

STRUCTURE_NOT_PROVIDED = "STRUCTURE_NOT_PROVIDED"
STRUCTURE_MAPPING_PENDING = "STRUCTURE_MAPPING_PENDING"
STRUCTURE_MAPPING_PASS = "STRUCTURE_MAPPING_PASS"
STRUCTURE_MAPPING_FAIL = "STRUCTURE_MAPPING_FAIL"
STRUCTURAL_RECEIPT_PASS = "STRUCTURAL_RECEIPT_PASS"
STRUCTURAL_RECEIPT_ABSTAIN = "STRUCTURAL_RECEIPT_ABSTAIN"

STRUCTURAL_STATUSES = frozenset({
    STRUCTURE_NOT_PROVIDED,
    STRUCTURE_MAPPING_PENDING,
    STRUCTURE_MAPPING_PASS,
    STRUCTURE_MAPPING_FAIL,
    STRUCTURAL_RECEIPT_PASS,
    STRUCTURAL_RECEIPT_ABSTAIN,
})

SEQUENCE_ELIGIBLE = frozenset({SINGLE_SUBSTITUTION})
_LABEL_NAMES = frozenset({"ddG_mutation_kcal_mol", "experimental_ddG"})


class MutationContextError(ValueError):
    """Raised when a supplied mutation context violates the contract."""


def sha256_sequence(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def validate_sequence(sequence: str, *, field_name: str = "sequence") -> str:
    if not isinstance(sequence, str) or not sequence:
        raise MutationContextError(f"{field_name} must be a non-empty string")
    normalized = sequence.upper()
    if normalized != sequence:
        raise MutationContextError(f"{field_name} must use uppercase residues")
    invalid = sorted(set(normalized) - AA_POOL)
    if invalid:
        raise MutationContextError(
            f"{field_name} contains noncanonical residues: {','.join(invalid)}"
        )
    return normalized


def _optional_sequence(sequence: str | None, *, field_name: str) -> str | None:
    if sequence is None:
        return None
    return validate_sequence(sequence, field_name=field_name)


@dataclass(frozen=True, slots=True)
class MutationEvent:
    operation_id: str
    operation_type: str
    parent_position_zero_based: int
    child_position_zero_based: int
    wt_aa: str
    mut_aa: str
    sequence_before: str
    sequence_after: str
    operator_name: str
    operator_version: str | None = None

    def __post_init__(self) -> None:
        if not self.operation_id:
            raise MutationContextError("operation_id is required")
        if not self.operator_name:
            raise MutationContextError("operator_name is required")
        if self.operation_type not in {"SUBSTITUTION", "INSERTION", "DELETION"}:
            raise MutationContextError(
                f"unsupported mutation operation type: {self.operation_type}"
            )
        if self.parent_position_zero_based < 0 or self.child_position_zero_based < 0:
            raise MutationContextError("mutation positions must be nonnegative")
        before = validate_sequence(self.sequence_before, field_name="sequence_before")
        after = validate_sequence(self.sequence_after, field_name="sequence_after")

        if self.operation_type == "SUBSTITUTION":
            if len(self.wt_aa) != 1 or len(self.mut_aa) != 1:
                raise MutationContextError("substitution residues must be one-letter codes")
            if self.wt_aa not in AA_POOL or self.mut_aa not in AA_POOL:
                raise MutationContextError("substitution residues must be canonical")
            if self.wt_aa == self.mut_aa:
                raise MutationContextError("substitution must change the residue")
            if len(before) != len(after):
                raise MutationContextError("substitution cannot change sequence length")
            if self.parent_position_zero_based >= len(before):
                raise MutationContextError("substitution parent position is out of range")
            if self.child_position_zero_based >= len(after):
                raise MutationContextError("substitution child position is out of range")
            if self.parent_position_zero_based != self.child_position_zero_based:
                raise MutationContextError(
                    "coordinate-preserving substitution must use the same parent and child position"
                )
            if before[self.parent_position_zero_based] != self.wt_aa:
                raise MutationContextError("reported wild-type residue does not match sequence_before")
            if after[self.child_position_zero_based] != self.mut_aa:
                raise MutationContextError("reported mutant residue does not match sequence_after")
            expected = (
                before[:self.parent_position_zero_based]
                + self.mut_aa
                + before[self.parent_position_zero_based + 1:]
            )
            if after != expected:
                raise MutationContextError(
                    "substitution event changes residues outside its declared position"
                )

        elif self.operation_type == "INSERTION":
            if not self.mut_aa or any(aa not in AA_POOL for aa in self.mut_aa):
                raise MutationContextError("insertion mutant residues must be canonical")
            if self.wt_aa:
                raise MutationContextError("insertion wild-type residue must be empty")
            if self.parent_position_zero_based > len(before):
                raise MutationContextError("insertion parent position is out of range")
            if self.child_position_zero_based != self.parent_position_zero_based:
                raise MutationContextError("insertion child position must equal insertion boundary")
            expected = (
                before[:self.parent_position_zero_based]
                + self.mut_aa
                + before[self.parent_position_zero_based:]
            )
            if after != expected:
                raise MutationContextError("insertion event does not exactly reconstruct sequence_after")

        else:
            if not self.wt_aa or any(aa not in AA_POOL for aa in self.wt_aa):
                raise MutationContextError("deletion wild-type residues must be canonical")
            if self.mut_aa:
                raise MutationContextError("deletion mutant residue must be empty")
            end = self.parent_position_zero_based + len(self.wt_aa)
            if end > len(before):
                raise MutationContextError("deletion parent span is out of range")
            if self.child_position_zero_based != self.parent_position_zero_based:
                raise MutationContextError("deletion child position must equal deletion boundary")
            if before[self.parent_position_zero_based:end] != self.wt_aa:
                raise MutationContextError("deletion wild-type span does not match sequence_before")
            expected = before[:self.parent_position_zero_based] + before[end:]
            if after != expected:
                raise MutationContextError("deletion event does not exactly reconstruct sequence_after")

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "operation_type": self.operation_type,
            "parent_position_zero_based": self.parent_position_zero_based,
            "child_position_zero_based": self.child_position_zero_based,
            "wt_aa": self.wt_aa,
            "mut_aa": self.mut_aa,
            "sequence_before": self.sequence_before,
            "sequence_after": self.sequence_after,
            "operator_name": self.operator_name,
            "operator_version": self.operator_version,
        }


@dataclass(frozen=True, slots=True)
class StructuralContext:
    status: str = STRUCTURE_NOT_PROVIDED
    pdb_id: str | None = None
    structure_sha256: str | None = None
    model_id: str | None = None
    target_chain: str | None = None
    partner_chain_ids: tuple[str, ...] = ()
    author_chain: str | None = None
    author_residue_number: int | None = None
    author_insertion_code: str = ""
    cleaned_residue_number: int | None = None
    sequence_position_zero_based: int | None = None
    structure_mapping_status: str = STRUCTURE_NOT_PROVIDED
    receipt_reference: str | None = None
    receipt_verification_status: str | None = None
    structural_feature_schema_version: str | None = None
    mapped_wt_aa: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.status not in STRUCTURAL_STATUSES:
            raise MutationContextError(f"unsupported structural context status: {self.status}")
        if self.structure_mapping_status not in STRUCTURAL_STATUSES:
            raise MutationContextError(
                f"unsupported structure_mapping_status: {self.structure_mapping_status}"
            )
        if self.sequence_position_zero_based is not None and self.sequence_position_zero_based < 0:
            raise MutationContextError("sequence_position_zero_based must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "pdb_id": self.pdb_id,
            "structure_sha256": self.structure_sha256,
            "model_id": self.model_id,
            "target_chain": self.target_chain,
            "partner_chain_ids": list(self.partner_chain_ids),
            "author_chain": self.author_chain,
            "author_residue_number": self.author_residue_number,
            "author_insertion_code": self.author_insertion_code,
            "cleaned_residue_number": self.cleaned_residue_number,
            "sequence_position_zero_based": self.sequence_position_zero_based,
            "structure_mapping_status": self.structure_mapping_status,
            "receipt_reference": self.receipt_reference,
            "receipt_verification_status": self.receipt_verification_status,
            "structural_feature_schema_version": self.structural_feature_schema_version,
            "mapped_wt_aa": self.mapped_wt_aa,
            "reason": self.reason,
        }


def structural_context_from_receipt(
    receipt: Mapping[str, Any] | None,
    *,
    candidate: Mapping[str, Any],
    expected_wt_aa: str | None = None,
    sequence_position_zero_based: int | None = None,
    receipt_reference: str | None = None,
) -> StructuralContext:
    """Reuse the public Stage 1 receipt verifier without weakening it."""
    from src.p4_integrated_gate import verify_structural_validation_receipt

    result = verify_structural_validation_receipt(
        dict(receipt) if isinstance(receipt, Mapping) else receipt,
        dict(candidate),
    )
    if not result.get("valid"):
        return StructuralContext(
            status=STRUCTURAL_RECEIPT_ABSTAIN,
            structure_mapping_status=STRUCTURE_MAPPING_FAIL,
            receipt_reference=receipt_reference,
            receipt_verification_status="FAIL",
            reason=str(result.get("error_code") or "STRUCTURAL_RECEIPT_INVALID"),
        )
    receipt_value = dict(receipt or {})
    mapped_wt = str(receipt_value.get("wt_aa", "")).upper()
    if expected_wt_aa is not None and mapped_wt != expected_wt_aa.upper():
        return StructuralContext(
            status=STRUCTURAL_RECEIPT_ABSTAIN,
            structure_mapping_status=STRUCTURE_MAPPING_FAIL,
            receipt_reference=receipt_reference,
            receipt_verification_status="FAIL",
            mapped_wt_aa=mapped_wt,
            reason="STRUCTURAL_CONTEXT_WT_MISMATCH",
        )
    return StructuralContext(
        status=STRUCTURAL_RECEIPT_PASS,
        pdb_id=receipt_value["pdb_id"],
        structure_sha256=receipt_value["source_structure_sha256"],
        target_chain=receipt_value["author_chain"],
        partner_chain_ids=tuple(receipt_value["partner_chains"]),
        author_chain=receipt_value["author_chain"],
        author_residue_number=receipt_value["author_residue_number"],
        author_insertion_code=receipt_value["author_insertion_code"],
        sequence_position_zero_based=sequence_position_zero_based,
        structure_mapping_status=STRUCTURE_MAPPING_PASS,
        receipt_reference=receipt_reference,
        receipt_verification_status="PASS",
        structural_feature_schema_version="p6-structural-features-v3",
        mapped_wt_aa=mapped_wt,
    )


@dataclass(frozen=True, slots=True)
class MutationContext:
    mutation_context_version: str
    candidate_id: str
    run_id: str | None
    generation: int | None
    parent_candidate_id: str | None
    parent_sequence_sha256: str | None
    child_sequence_sha256: str
    parent_sequence: str | None
    child_sequence: str
    mutation_events: tuple[MutationEvent, ...]
    mutation_classification: str
    sequence_position_zero_based: int | None
    sequence_position_one_based: int | None
    wt_aa: str | None
    mut_aa: str | None
    sequence_level_eligible: bool
    structural_context: StructuralContext
    operator_name: str
    operator_version: str | None
    operator_event_source: str
    rejection_reason: str | None = None
    pipeline_provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mutation_context_version != CONTRACT_VERSION:
            raise MutationContextError("unsupported mutation context version")
        if not self.candidate_id:
            raise MutationContextError("candidate_id is required")
        if self.mutation_classification not in SEQUENCE_CLASSIFICATIONS:
            raise MutationContextError("unsupported mutation classification")
        if self.sequence_level_eligible != (self.mutation_classification in SEQUENCE_ELIGIBLE):
            raise MutationContextError("sequence-level eligibility does not match classification")
        if self.sequence_position_one_based is not None:
            if self.sequence_position_zero_based is None:
                raise MutationContextError("one-based position requires zero-based position")
            if self.sequence_position_one_based != self.sequence_position_zero_based + 1:
                raise MutationContextError("zero-based and one-based positions disagree")
        if self.parent_sequence is not None:
            validate_sequence(self.parent_sequence, field_name="parent_sequence")
            if self.parent_sequence_sha256 != sha256_sequence(self.parent_sequence):
                raise MutationContextError("parent sequence hash mismatch")
        validate_sequence(self.child_sequence, field_name="child_sequence")
        if self.child_sequence_sha256 != sha256_sequence(self.child_sequence):
            raise MutationContextError("child sequence hash mismatch")
        if (
            self.structural_context.status == STRUCTURAL_RECEIPT_PASS
            and self.wt_aa is not None
            and self.structural_context.mapped_wt_aa is not None
            and self.wt_aa != self.structural_context.mapped_wt_aa
        ):
            raise MutationContextError("structural context wild-type residue mismatch")

    @property
    def structural_eligible(self) -> bool:
        return (
            self.sequence_level_eligible
            and self.structural_context.status == STRUCTURAL_RECEIPT_PASS
            and self.structural_context.receipt_verification_status == "PASS"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mutation_context_version": self.mutation_context_version,
            "candidate_id": self.candidate_id,
            "run_id": self.run_id,
            "generation": self.generation,
            "parent_candidate_id": self.parent_candidate_id,
            "parent_sequence_sha256": self.parent_sequence_sha256,
            "child_sequence_sha256": self.child_sequence_sha256,
            "parent_sequence": self.parent_sequence,
            "child_sequence": self.child_sequence,
            "mutation_events": [event.to_dict() for event in self.mutation_events],
            "mutation_classification": self.mutation_classification,
            "sequence_position_zero_based": self.sequence_position_zero_based,
            "sequence_position_one_based": self.sequence_position_one_based,
            "wt_aa": self.wt_aa,
            "mut_aa": self.mut_aa,
            "sequence_level_eligible": self.sequence_level_eligible,
            "structural_eligible": self.structural_eligible,
            "structural_context": self.structural_context.to_dict(),
            "operator_name": self.operator_name,
            "operator_version": self.operator_version,
            "operator_event_source": self.operator_event_source,
            "rejection_reason": self.rejection_reason,
            "pipeline_provenance": self.pipeline_provenance,
        }


def deterministic_root_candidate_id(run_id: str, sequence: str) -> str:
    sequence = validate_sequence(sequence)
    return f"{run_id or 'run'}:root:{sha256_sequence(sequence)[:16]}"


def deterministic_candidate_id(run_id: str, generation: int, ordinal: int) -> str:
    if generation < 1 or ordinal < 1:
        raise MutationContextError("generation and ordinal must be positive")
    return f"{run_id or 'run'}:g{generation}:c{ordinal}"


def _single_substitution_events(
    parent: str,
    child: str,
    *,
    candidate_id: str,
    operator_name: str,
    operator_version: str | None,
) -> tuple[MutationEvent, ...]:
    current = parent
    events: list[MutationEvent] = []
    for index, (wt, mut) in enumerate(zip(parent, child)):
        if wt == mut:
            continue
        updated = list(current)
        updated[index] = mut
        after = "".join(updated)
        events.append(MutationEvent(
            operation_id=f"{candidate_id}:op:{index + 1}",
            operation_type="SUBSTITUTION",
            parent_position_zero_based=index,
            child_position_zero_based=index,
            wt_aa=wt,
            mut_aa=mut,
            sequence_before=current,
            sequence_after=after,
            operator_name=operator_name,
            operator_version=operator_version,
        ))
        current = after
    if current != child:
        raise MutationContextError("reconstructed substitution events do not reproduce child")
    return tuple(events)


def _unambiguous_indel_event(
    parent: str,
    child: str,
    *,
    candidate_id: str,
    operator_name: str,
    operator_version: str | None,
) -> tuple[str, tuple[MutationEvent, ...]]:
    """Return an indel event only when its coordinate is uniquely determined.

    Repeated residues can make several insertion/deletion positions produce
    the same child sequence.  In that case, choosing a prefix/suffix boundary
    would fabricate a coordinate, so the change is classified as COMPLEX_EDIT.
    """
    if len(child) > len(parent):
        inserted_length = len(child) - len(parent)
        candidates: list[tuple[int, str]] = []
        for position in range(len(parent) + 1):
            inserted = child[position:position + inserted_length]
            reconstructed = parent[:position] + inserted + parent[position:]
            if reconstructed == child:
                candidates.append((position, inserted))
        if len(candidates) == 1:
            position, inserted = candidates[0]
            event = MutationEvent(
                operation_id=f"{candidate_id}:op:1",
                operation_type="INSERTION",
                parent_position_zero_based=position,
                child_position_zero_based=position,
                wt_aa="",
                mut_aa=inserted,
                sequence_before=parent,
                sequence_after=child,
                operator_name=operator_name,
                operator_version=operator_version,
            )
            return INSERTION, (event,)
        return COMPLEX_EDIT, ()

    if len(parent) > len(child):
        deleted_length = len(parent) - len(child)
        candidates: list[tuple[int, str]] = []
        for position in range(len(parent) - deleted_length + 1):
            deleted = parent[position:position + deleted_length]
            reconstructed = parent[:position] + parent[position + deleted_length:]
            if reconstructed == child:
                candidates.append((position, deleted))
        if len(candidates) == 1:
            position, deleted = candidates[0]
            event = MutationEvent(
                operation_id=f"{candidate_id}:op:1",
                operation_type="DELETION",
                parent_position_zero_based=position,
                child_position_zero_based=position,
                wt_aa=deleted,
                mut_aa="",
                sequence_before=parent,
                sequence_after=child,
                operator_name=operator_name,
                operator_version=operator_version,
            )
            return DELETION, (event,)
        return COMPLEX_EDIT, ()

    return COMPLEX_EDIT, ()


def _validate_reported_events(
    parent: str,
    child: str,
    events: Iterable[MutationEvent | Mapping[str, Any]],
) -> tuple[MutationEvent, ...]:
    current = parent
    normalized: list[MutationEvent] = []
    seen_operation_ids: set[str] = set()
    for raw in events:
        event = raw if isinstance(raw, MutationEvent) else MutationEvent(**dict(raw))
        if event.operation_id in seen_operation_ids:
            raise MutationContextError("duplicate mutation operation_id")
        seen_operation_ids.add(event.operation_id)
        if event.sequence_before != current:
            raise MutationContextError("reported mutation event sequence_before is inconsistent")
        if event.operation_type == "SUBSTITUTION":
            updated = list(current)
            updated[event.parent_position_zero_based] = event.mut_aa
            expected = "".join(updated)
        elif event.operation_type == "INSERTION":
            expected = current[:event.parent_position_zero_based] + event.mut_aa + current[event.parent_position_zero_based:]
        else:
            end = event.parent_position_zero_based + len(event.wt_aa)
            expected = current[:event.parent_position_zero_based] + current[end:]
        if event.sequence_after != expected:
            raise MutationContextError("reported mutation event does not reproduce sequence_after")
        current = expected
        normalized.append(event)
    if current != child:
        raise MutationContextError("reported mutation events do not reproduce child sequence")
    return tuple(normalized)


def build_mutation_context(
    *,
    candidate_id: str,
    run_id: str | None,
    generation: int | None,
    parent_candidate_id: str | None,
    parent_sequence: str | None,
    child_sequence: str,
    operator_name: str,
    operator_version: str | None = None,
    reported_events: Iterable[MutationEvent | Mapping[str, Any]] | None = None,
    structural_context: StructuralContext | None = None,
    pipeline_provenance: Mapping[str, Any] | None = None,
) -> MutationContext:
    child = validate_sequence(child_sequence, field_name="child_sequence")
    parent = _optional_sequence(parent_sequence, field_name="parent_sequence")
    structural = structural_context or StructuralContext()
    provenance = dict(pipeline_provenance or {})

    if parent is None and parent_candidate_id is None:
        if provenance.get("root_declared") is True:
            return MutationContext(
                CONTRACT_VERSION, candidate_id, run_id, generation, None, None,
                sha256_sequence(child), None, child, (), ROOT_NO_PARENT,
                None, None, None, None, False, structural, operator_name,
                operator_version, "ROOT", None, provenance,
            )
        return MutationContext(
            CONTRACT_VERSION, candidate_id, run_id, generation, None, None,
            sha256_sequence(child), None, child, (), AMBIGUOUS_LINEAGE,
            None, None, None, None, False, structural, operator_name,
            operator_version, "UNAVAILABLE_LINEAGE",
            "parent identity is absent and root status was not explicitly declared", provenance,
        )
    if parent is None or parent_candidate_id is None:
        return MutationContext(
            CONTRACT_VERSION, candidate_id, run_id, generation, parent_candidate_id,
            sha256_sequence(parent) if parent else None, sha256_sequence(child),
            parent, child, (), AMBIGUOUS_LINEAGE, None, None, None, None,
            False, structural, operator_name, operator_version,
            "UNAVAILABLE_LINEAGE", "parent sequence and parent identity are both required", provenance,
        )

    try:
        if reported_events is not None:
            events = _validate_reported_events(parent, child, reported_events)
            event_source = "DIRECT_OPERATOR_EVENT"
        elif parent == child:
            events = ()
            event_source = "SEQUENCE_IDENTITY"
        elif len(parent) == len(child):
            events = _single_substitution_events(
                parent, child, candidate_id=candidate_id,
                operator_name=operator_name, operator_version=operator_version,
            )
            event_source = "RECONSTRUCTED_SEQUENCE_DIFF"
        else:
            classification, events = _unambiguous_indel_event(
                parent, child, candidate_id=candidate_id,
                operator_name=operator_name, operator_version=operator_version,
            )
            event_source = "RECONSTRUCTED_SEQUENCE_DIFF" if events else "UNSUPPORTED_ALIGNMENT"
            return MutationContext(
                CONTRACT_VERSION, candidate_id, run_id, generation, parent_candidate_id,
                sha256_sequence(parent), sha256_sequence(child), parent, child, events,
                classification, None, None, None, None, False, structural, operator_name,
                operator_version, event_source,
                None if events else "indel_or_complex_edit_not_unambiguously_reconstructable",
                provenance,
            )
    except MutationContextError:
        raise
    except (TypeError, ValueError) as exc:
        raise MutationContextError(str(exc)) from exc

    event_types = {event.operation_type for event in events}
    if parent == child:
        classification = IDENTICAL_SEQUENCE
    elif event_types == {"INSERTION"}:
        classification = INSERTION
    elif event_types == {"DELETION"}:
        classification = DELETION
    elif event_types - {"SUBSTITUTION"}:
        classification = COMPLEX_EDIT
    elif len(events) == 1:
        classification = SINGLE_SUBSTITUTION
    elif len(events) > 1:
        classification = MULTIPLE_SUBSTITUTIONS
    else:
        classification = COMPLEX_EDIT

    single = classification == SINGLE_SUBSTITUTION
    event = events[0] if single else None
    return MutationContext(
        CONTRACT_VERSION, candidate_id, run_id, generation, parent_candidate_id,
        sha256_sequence(parent), sha256_sequence(child), parent, child, events,
        classification,
        event.parent_position_zero_based if event else None,
        event.parent_position_zero_based + 1 if event else None,
        event.wt_aa if event else None,
        event.mut_aa if event else None,
        single, structural, operator_name, operator_version, event_source,
        None if classification in {IDENTICAL_SEQUENCE, SINGLE_SUBSTITUTION, MULTIPLE_SUBSTITUTIONS}
        else "unsupported_sequence_change",
        provenance,
    )


def build_root_context(*, candidate_id: str, run_id: str | None, generation: int | None, sequence: str) -> MutationContext:
    return build_mutation_context(
        candidate_id=candidate_id,
        run_id=run_id,
        generation=generation,
        parent_candidate_id=None,
        parent_sequence=None,
        child_sequence=sequence,
        operator_name="root",
        operator_version="1",
        pipeline_provenance={"root_declared": True},
    )


def attach_context(candidate: Any, context: MutationContext) -> None:
    metadata = getattr(candidate, "metadata", None)
    if not isinstance(metadata, dict):
        raise MutationContextError("candidate metadata must be a dictionary")
    metadata["candidate_id"] = context.candidate_id
    metadata["mutation_context_version"] = CONTRACT_VERSION
    metadata["mutation_context"] = context.to_dict()
    metadata["mutation_classification"] = context.mutation_classification
    metadata["mutation_sequence_level_eligible"] = context.sequence_level_eligible


def _sha256_bytes(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(slots=True)
class MutationContextLedger:
    records: list[MutationContext] = field(default_factory=list)
    _candidate_ids: set[str] = field(default_factory=set, init=False, repr=False)
    _candidate_sequences: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _external_parent_anchors: dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def register_parent_anchor(self, *, candidate_id: str, sequence: str) -> None:
        """Register an explicitly supplied generation-boundary parent.

        An anchor verifies the parent ID/sequence pair for descendants created
        in this ledger, but is not represented as a ROOT_NO_PARENT record.
        This avoids inventing ancestry when a generation starts from a parent
        created outside the current ledger/run boundary.
        """
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise MutationContextError("external parent anchor candidate_id is required")
        normalized = validate_sequence(sequence, field_name="external_parent_sequence")
        if candidate_id in self._candidate_sequences:
            if self._candidate_sequences[candidate_id] != normalized:
                raise MutationContextError(
                    f"parent candidate sequence conflict: {candidate_id}"
                )
            return
        previous = self._external_parent_anchors.get(candidate_id)
        if previous is not None and previous != normalized:
            raise MutationContextError(
                f"external parent anchor sequence conflict: {candidate_id}"
            )
        self._external_parent_anchors[candidate_id] = normalized

    def add(self, context: MutationContext) -> None:
        if context.candidate_id in self._candidate_ids:
            raise MutationContextError(f"duplicate candidate_id: {context.candidate_id}")
        if context.candidate_id in self._external_parent_anchors:
            raise MutationContextError(
                f"candidate_id conflicts with registered external parent anchor: {context.candidate_id}"
            )
        if context.parent_candidate_id is not None:
            parent_id = context.parent_candidate_id
            if parent_id in self._candidate_sequences:
                known_parent = self._candidate_sequences[parent_id]
            elif parent_id in self._external_parent_anchors:
                known_parent = self._external_parent_anchors[parent_id]
            else:
                raise MutationContextError(
                    f"unresolved parent candidate id: {parent_id}"
                )
            if known_parent != context.parent_sequence:
                raise MutationContextError(
                    f"parent candidate sequence conflict: {parent_id}"
                )
        self._candidate_ids.add(context.candidate_id)
        self._candidate_sequences[context.candidate_id] = context.child_sequence
        self.records.append(context)

    def status_counts(self) -> dict[str, int]:
        counts = {status: 0 for status in SEQUENCE_CLASSIFICATIONS}
        for record in self.records:
            counts[record.mutation_classification] += 1
        return counts

    def summary(self) -> dict[str, Any]:
        counts = self.status_counts()
        return {
            "mutation_context_version": CONTRACT_VERSION,
            "total_generated_candidates": sum(c.mutation_classification != ROOT_NO_PARENT for c in self.records),
            "total_records": len(self.records),
            "external_parent_anchor_count": len(self._external_parent_anchors),
            "external_parent_anchors": [
                {"candidate_id": candidate_id, "sequence_sha256": sha256_sequence(sequence)}
                for candidate_id, sequence in sorted(self._external_parent_anchors.items())
            ],
            "total_candidates_with_valid_lineage": sum(
                c.mutation_classification not in {AMBIGUOUS_LINEAGE, INVALID_SEQUENCE, UNSUPPORTED_OPERATION}
                for c in self.records
            ),
            "root_candidates": counts[ROOT_NO_PARENT],
            "single_substitutions": counts[SINGLE_SUBSTITUTION],
            "multiple_substitutions": counts[MULTIPLE_SUBSTITUTIONS],
            "insertions": counts[INSERTION],
            "deletions": counts[DELETION],
            "complex_edits": counts[COMPLEX_EDIT],
            "ambiguous_lineage": counts[AMBIGUOUS_LINEAGE],
            "invalid_sequences": counts[INVALID_SEQUENCE],
            "unsupported_operator_paths": counts[UNSUPPORTED_OPERATION],
            "direct_operator_event_records": sum(c.operator_event_source == "DIRECT_OPERATOR_EVENT" for c in self.records),
            "reconstructed_sequence_diff_records": sum(c.operator_event_source == "RECONSTRUCTED_SEQUENCE_DIFF" for c in self.records),
            "sequence_identity_records": sum(c.operator_event_source == "SEQUENCE_IDENTITY" for c in self.records),
            "unavailable_lineage_records": sum(c.operator_event_source == "UNAVAILABLE_LINEAGE" for c in self.records),
            "unsupported_alignment_records": sum(c.operator_event_source == "UNSUPPORTED_ALIGNMENT" for c in self.records),
            "structural_context_present": sum(c.structural_context.status != STRUCTURE_NOT_PROVIDED for c in self.records),
            "structural_context_verified": sum(c.structural_context.status == STRUCTURAL_RECEIPT_PASS for c in self.records),
            "structural_context_missing": sum(c.structural_context.status == STRUCTURE_NOT_PROVIDED for c in self.records),
            "sequence_level_eligible": sum(c.sequence_level_eligible for c in self.records),
            "structural_level_eligible": sum(c.structural_eligible for c in self.records),
        }

    def _operator_rows(self) -> list[dict[str, Any]]:
        operators = sorted({c.operator_name for c in self.records})
        rows = []
        for operator in operators:
            selected = [c for c in self.records if c.operator_name == operator]
            rows.append({
                "operator_name": operator,
                "total_records": len(selected),
                "valid_lineage_records": sum(c.mutation_classification not in {AMBIGUOUS_LINEAGE, INVALID_SEQUENCE, UNSUPPORTED_OPERATION} for c in selected),
                "root_records": sum(c.mutation_classification == ROOT_NO_PARENT for c in selected),
                "single_substitution_records": sum(c.mutation_classification == SINGLE_SUBSTITUTION for c in selected),
                "multiple_substitution_records": sum(c.mutation_classification == MULTIPLE_SUBSTITUTIONS for c in selected),
                "insertion_records": sum(c.mutation_classification == INSERTION for c in selected),
                "deletion_records": sum(c.mutation_classification == DELETION for c in selected),
                "complex_edit_records": sum(c.mutation_classification == COMPLEX_EDIT for c in selected),
                "ambiguous_lineage_records": sum(c.mutation_classification == AMBIGUOUS_LINEAGE for c in selected),
                "direct_operator_event_records": sum(c.operator_event_source == "DIRECT_OPERATOR_EVENT" for c in selected),
                "reconstructed_sequence_diff_records": sum(c.operator_event_source == "RECONSTRUCTED_SEQUENCE_DIFF" for c in selected),
                "sequence_identity_records": sum(c.operator_event_source == "SEQUENCE_IDENTITY" for c in selected),
                "unavailable_lineage_records": sum(c.operator_event_source == "UNAVAILABLE_LINEAGE" for c in selected),
                "unsupported_alignment_records": sum(c.operator_event_source == "UNSUPPORTED_ALIGNMENT" for c in selected),
                "structural_context_present": sum(c.structural_context.status != STRUCTURE_NOT_PROVIDED for c in selected),
                "structural_context_verified": sum(c.structural_context.status == STRUCTURAL_RECEIPT_PASS for c in selected),
            })
        return rows

    def write_artifacts(
        self,
        output_dir: str | Path,
        *,
        source_hashes: Mapping[str, str] | None = None,
        status: str = "PARTIAL",
        coverage_scope: str = "bounded_observed_generation_paths",
    ) -> dict[str, Any]:
        output = Path(output_dir).expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"MUTATION_CONTEXT_OUTPUT_ALREADY_EXISTS:{output}")
        output.mkdir(parents=True)
        paths: list[Path] = []
        provenance = output / "mutation_context_provenance.jsonl"
        with provenance.open("w", encoding="utf-8") as handle:
            for record in self.records:
                payload = record.to_dict()
                if _LABEL_NAMES & set(payload):
                    raise MutationContextError("experimental label entered mutation context record")
                handle.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        paths.append(provenance)

        summary = output / "mutation_context_summary.json"
        summary.write_text(json.dumps(self.summary(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths.append(summary)

        coverage = output / "mutation_context_coverage_by_operator.csv"
        rows = self._operator_rows()
        with coverage.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["operator_name"])
            writer.writeheader()
            writer.writerows(rows)
        paths.append(coverage)

        status_path = output / "mutation_context_status_counts.csv"
        status_rows = [{"status": key, "count": value} for key, value in sorted(self.status_counts().items())]
        with status_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["status", "count"])
            writer.writeheader()
            writer.writerows(status_rows)
        paths.append(status_path)

        manifest = output / "mutation_context_manifest.json"
        manifest_payload = {
            "mutation_context_version": CONTRACT_VERSION,
            "status": status,
            "feature": "mutation_context_only",
            "coverage_scope": coverage_scope,
            "coverage_is_complete": False,
            "model_scoring_enabled": False,
            "m2_enabled": False,
            "m3_enabled": False,
            "experimental_labels_present": False,
            "source_hashes": dict(source_hashes or {}),
            "output_files": [path.name for path in paths] + ["mutation_context_manifest.json", "mutation_context_integrity_hashes.txt"],
            "summary": self.summary(),
        }
        manifest.write_text(json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths.append(manifest)

        integrity = output / "mutation_context_integrity_hashes.txt"
        with integrity.open("w", encoding="utf-8") as handle:
            for path in paths:
                handle.write(f"{_sha256_bytes(path)}  {path.name}\n")
        paths.append(integrity)
        return manifest_payload


def context_for_candidate(
    *,
    run_id: str,
    generation: int,
    ordinal: int,
    parent_candidate_id: str | None,
    parent_sequence: str | None,
    child_sequence: str,
    operator_name: str,
    operator_version: str = "1",
    lineage_available: bool = True,
    pipeline_provenance: Mapping[str, Any] | None = None,
    candidate_id_override: str | None = None,
) -> MutationContext:
    candidate_id = (
        candidate_id_override
        if candidate_id_override is not None
        else deterministic_candidate_id(run_id, generation, ordinal)
    )
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise MutationContextError("candidate_id_override must be a nonempty string")
    if not lineage_available:
        parent_candidate_id = None
        parent_sequence = None
        provenance = dict(pipeline_provenance or {})
        provenance["lineage_unavailable"] = True
    else:
        provenance = dict(pipeline_provenance or {})
    return build_mutation_context(
        candidate_id=candidate_id,
        run_id=run_id,
        generation=generation,
        parent_candidate_id=parent_candidate_id,
        parent_sequence=parent_sequence,
        child_sequence=child_sequence,
        operator_name=operator_name,
        operator_version=operator_version,
        pipeline_provenance=provenance,
    )
