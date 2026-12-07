from __future__ import annotations

import pytest

from src.mutation_context import (
    AMBIGUOUS_LINEAGE,
    COMPLEX_EDIT,
    DELETION,
    INSERTION,
    MutationContextError,
    MutationContextLedger,
    MutationEvent,
    build_mutation_context,
    build_root_context,
)


def _context(parent: str, child: str, *, candidate_id: str = "child"):
    return build_mutation_context(
        candidate_id=candidate_id,
        run_id="strict-tests",
        generation=1,
        parent_candidate_id="parent",
        parent_sequence=parent,
        child_sequence=child,
        operator_name="strict-test-operator",
    )


def test_missing_parent_identity_requires_explicit_root_declaration():
    ambiguous = build_mutation_context(
        candidate_id="unknown-origin",
        run_id="strict-tests",
        generation=1,
        parent_candidate_id=None,
        parent_sequence=None,
        child_sequence="ACDE",
        operator_name="external-pool",
    )
    explicit_root = build_root_context(
        candidate_id="declared-root",
        run_id="strict-tests",
        generation=0,
        sequence="ACDE",
    )
    assert ambiguous.mutation_classification == AMBIGUOUS_LINEAGE
    assert explicit_root.mutation_classification == "ROOT_NO_PARENT"


def test_unique_insertion_is_recorded_with_exact_position():
    record = _context("ACDE", "ACDWE")
    assert record.mutation_classification == INSERTION
    assert len(record.mutation_events) == 1
    event = record.mutation_events[0]
    assert event.parent_position_zero_based == 3
    assert event.mut_aa == "W"
    assert event.sequence_after == "ACDWE"


def test_unique_deletion_is_recorded_with_exact_position():
    record = _context("ACDWE", "ACDE")
    assert record.mutation_classification == DELETION
    assert len(record.mutation_events) == 1
    event = record.mutation_events[0]
    assert event.parent_position_zero_based == 3
    assert event.wt_aa == "W"


@pytest.mark.parametrize(
    ("parent", "child"),
    [("AAAA", "AAAAA"), ("AAAA", "AAA"), ("ACDE", "ACDDE")],
)
def test_non_unique_indel_is_not_assigned_an_arbitrary_coordinate(parent, child):
    record = _context(parent, child)
    assert record.mutation_classification == COMPLEX_EDIT
    assert record.mutation_events == ()
    assert record.sequence_level_eligible is False


def test_substitution_event_requires_coordinate_preserving_positions():
    with pytest.raises(MutationContextError, match="same parent and child position"):
        MutationEvent(
            operation_id="bad-coordinate",
            operation_type="SUBSTITUTION",
            parent_position_zero_based=1,
            child_position_zero_based=2,
            wt_aa="C",
            mut_aa="D",
            sequence_before="ACDE",
            sequence_after="ADDE",
            operator_name="strict-test-operator",
        )


def test_substitution_event_cannot_change_unreported_positions():
    with pytest.raises(MutationContextError, match="outside its declared position"):
        MutationEvent(
            operation_id="extra-change",
            operation_type="SUBSTITUTION",
            parent_position_zero_based=1,
            child_position_zero_based=1,
            wt_aa="C",
            mut_aa="D",
            sequence_before="ACDE",
            sequence_after="ADFE",
            operator_name="strict-test-operator",
        )


def test_substitution_event_rejects_out_of_range_index():
    with pytest.raises(MutationContextError, match="out of range"):
        MutationEvent(
            operation_id="out-of-range",
            operation_type="SUBSTITUTION",
            parent_position_zero_based=99,
            child_position_zero_based=99,
            wt_aa="C",
            mut_aa="D",
            sequence_before="ACDE",
            sequence_after="ACDE",
            operator_name="strict-test-operator",
        )


def test_ledger_rejects_parent_id_that_was_never_registered():
    ledger = MutationContextLedger()
    orphan = build_mutation_context(
        candidate_id="orphan",
        run_id="strict-tests",
        generation=2,
        parent_candidate_id="missing-parent",
        parent_sequence="ACDE",
        child_sequence="ACDF",
        operator_name="test-operator",
    )
    with pytest.raises(MutationContextError, match="unresolved parent candidate id"):
        ledger.add(orphan)


def test_external_parent_anchor_is_not_misclassified_as_root():
    ledger = MutationContextLedger()
    ledger.register_parent_anchor(candidate_id="run-boundary-parent", sequence="ACDE")
    child = build_mutation_context(
        candidate_id="child-from-boundary",
        run_id="strict-tests",
        generation=1,
        parent_candidate_id="run-boundary-parent",
        parent_sequence="ACDE",
        child_sequence="ACDF",
        operator_name="test-operator",
    )
    ledger.add(child)
    summary = ledger.summary()
    assert summary["external_parent_anchor_count"] == 1
    assert summary["root_candidates"] == 0
    assert summary["single_substitutions"] == 1


def test_external_parent_anchor_rejects_sequence_conflict():
    ledger = MutationContextLedger()
    ledger.register_parent_anchor(candidate_id="parent", sequence="ACDE")
    with pytest.raises(MutationContextError, match="external parent anchor sequence conflict"):
        ledger.register_parent_anchor(candidate_id="parent", sequence="ACDF")
