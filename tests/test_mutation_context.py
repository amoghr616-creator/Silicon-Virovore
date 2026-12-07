import hashlib
import json
from pathlib import Path

import pytest

from src.mutation_context import (
    AMBIGUOUS_LINEAGE,
    CONTRACT_VERSION,
    DELETION,
    INSERTION,
    MULTIPLE_SUBSTITUTIONS,
    ROOT_NO_PARENT,
    SINGLE_SUBSTITUTION,
    STRUCTURAL_RECEIPT_ABSTAIN,
    STRUCTURAL_RECEIPT_PASS,
    MutationContextError,
    MutationContextLedger,
    MutationEvent,
    StructuralContext,
    build_mutation_context,
    build_root_context,
    deterministic_root_candidate_id,
    sha256_sequence,
    structural_context_from_receipt,
)
from src.epistasis_entropy import EpistasisEntropyController
from src.p4_integrated_gate import (
    make_structural_validation_receipt,
    structural_receipt_sha256,
)
from src.population_runner import generate_candidates


ROOT = Path(__file__).resolve().parents[1]
STRUCTURE = ROOT / "prototype4" / "data" / "structures" / "mmcif" / "1bj1.cif"
PARENT = "ACDE"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt_for(**overrides):
    receipt = make_structural_validation_receipt(
        raw_id="mutation-context-1",
        pdb_id="1BJ1",
        source_structure_path=STRUCTURE,
        source_structure_sha256=file_hash(STRUCTURE),
        target_chains=["H", "L"],
        partner_chains=["V", "W"],
        author_chain="H",
        author_residue_number=31,
        author_insertion_code="",
        wt_aa="N",
        validation_timestamp_utc="2026-11-28T00:00:00Z",
    )
    receipt.update(overrides)
    receipt["receipt_sha256"] = structural_receipt_sha256(receipt)
    return receipt


def candidate_for(receipt, **overrides):
    candidate = {
        "raw_id": receipt["raw_id"],
        "pdb_id": receipt["pdb_id"],
        "source_structure_path": receipt["source_structure_path"],
        "source_structure_sha256": receipt["source_structure_sha256"],
        "target_chains": list(receipt["target_chains"]),
        "partner_chains": list(receipt["partner_chains"]),
        "author_chain": receipt["author_chain"],
        "author_residue_number": receipt["author_residue_number"],
        "author_insertion_code": receipt["author_insertion_code"],
        "wt": receipt["wt_aa"],
    }
    candidate.update(overrides)
    return candidate


def context(parent, child, *, candidate_id="c1", parent_id="p1", **kwargs):
    return build_mutation_context(
        candidate_id=candidate_id,
        run_id="test-run",
        generation=1,
        parent_candidate_id=parent_id,
        parent_sequence=parent,
        child_sequence=child,
        operator_name="test-operator",
        **kwargs,
    )


def test_root_candidate_receives_explicit_root_status():
    record = build_root_context(
        candidate_id="test-run:root",
        run_id="test-run",
        generation=0,
        sequence=PARENT,
    )
    assert record.mutation_context_version == CONTRACT_VERSION
    assert record.mutation_classification == ROOT_NO_PARENT
    assert record.parent_candidate_id is None
    assert record.sequence_level_eligible is False


def test_valid_parent_child_identity_and_hashes_are_preserved():
    record = context(PARENT, "ACDF")
    assert record.parent_candidate_id == "p1"
    assert record.parent_sequence_sha256 == sha256_sequence(PARENT)
    assert record.child_sequence_sha256 == sha256_sequence("ACDF")


def test_ledger_rejects_conflicting_parent_sequence():
    ledger = MutationContextLedger()
    ledger.add(build_root_context(candidate_id="p1", run_id="r", generation=0, sequence=PARENT))
    ledger.add(context(PARENT, "ACDF", candidate_id="c1"))
    with pytest.raises(MutationContextError, match="parent candidate sequence conflict"):
        ledger.add(context("ACDF", "ACDG", candidate_id="c2"))


def test_single_substitution_records_exact_identity_and_positions():
    record = context(PARENT, "ACDF")
    event = record.mutation_events[0]
    assert record.mutation_classification == SINGLE_SUBSTITUTION
    assert (record.wt_aa, record.mut_aa) == ("E", "F")
    assert record.sequence_position_zero_based == 3
    assert record.sequence_position_one_based == 4
    assert event.sequence_before == PARENT
    assert event.sequence_after == "ACDF"


def test_multiple_substitutions_are_not_single_substitution_eligible():
    record = context(PARENT, "FCDF")
    record = context(record.child_sequence, "FCDG", candidate_id="c2", parent_id="c1")
    assert record.mutation_classification == SINGLE_SUBSTITUTION
    multi = context(PARENT, "FCDF")
    assert multi.mutation_classification == MULTIPLE_SUBSTITUTIONS
    assert multi.sequence_level_eligible is False
    assert len(multi.mutation_events) == 2


def test_identical_sequence_is_not_a_mutation():
    record = context(PARENT, PARENT)
    assert record.mutation_classification == "IDENTICAL_SEQUENCE"
    assert record.mutation_events == ()
    assert record.sequence_level_eligible is False


@pytest.mark.parametrize(
    ("child", "expected"),
    [("ACD", DELETION), ("ACDWE", INSERTION)],
)
def test_uniquely_located_indel_is_not_substitution(child, expected):
    record = context(PARENT, child)
    assert record.mutation_classification == expected
    assert record.sequence_level_eligible is False


def test_repeated_residue_indel_with_multiple_valid_coordinates_is_complex():
    insertion = context("AAAA", "AAAAA", candidate_id="ambiguous-insertion")
    deletion = context("AAAA", "AAA", candidate_id="ambiguous-deletion")
    assert insertion.mutation_classification == "COMPLEX_EDIT"
    assert deletion.mutation_classification == "COMPLEX_EDIT"
    assert insertion.mutation_events == ()
    assert deletion.mutation_events == ()


def test_complex_edit_is_not_silently_aligned():
    record = context(PARENT, "AD")
    assert record.mutation_classification == "COMPLEX_EDIT"
    assert record.mutation_events == ()
    assert record.sequence_level_eligible is False


def test_ambiguous_lineage_is_explicitly_ineligible():
    record = build_mutation_context(
        candidate_id="ambiguous",
        run_id="test-run",
        generation=1,
        parent_candidate_id=None,
        parent_sequence=None,
        child_sequence="ACDF",
        operator_name="external_pool",
        pipeline_provenance={"lineage_unavailable": True},
    )
    assert record.mutation_classification == AMBIGUOUS_LINEAGE
    assert record.sequence_level_eligible is False


def test_missing_parent_is_not_silently_classified_as_root():
    record = build_mutation_context(
        candidate_id="unknown-origin",
        run_id="test-run",
        generation=1,
        parent_candidate_id=None,
        parent_sequence=None,
        child_sequence="ACDF",
        operator_name="external_pool",
    )
    assert record.mutation_classification == AMBIGUOUS_LINEAGE
    assert record.operator_event_source == "UNAVAILABLE_LINEAGE"


def test_invalid_residue_is_rejected():
    with pytest.raises(MutationContextError, match="noncanonical"):
        context(PARENT, "ACDX")


def test_incorrect_reported_wild_type_is_rejected():
    with pytest.raises(MutationContextError, match="reported wild-type"):
        context(
            PARENT,
            "ACDF",
            reported_events=[{
                "operation_id": "op1",
                "operation_type": "SUBSTITUTION",
                "parent_position_zero_based": 3,
                "child_position_zero_based": 3,
                "wt_aa": "D",
                "mut_aa": "F",
                "sequence_before": PARENT,
                "sequence_after": "ACDF",
                "operator_name": "test-operator",
            }],
        )


def test_incorrect_reported_mutant_is_rejected():
    with pytest.raises(MutationContextError, match="reported mutant"):
        context(
            PARENT,
            "ACDF",
            reported_events=[{
                "operation_id": "op1",
                "operation_type": "SUBSTITUTION",
                "parent_position_zero_based": 2,
                "child_position_zero_based": 2,
                "wt_aa": "D",
                "mut_aa": "F",
                "sequence_before": PARENT,
                "sequence_after": "ACDF",
                "operator_name": "test-operator",
            }],
        )


def test_reported_operation_must_reconstruct_child_exactly():
    with pytest.raises(MutationContextError, match="do not reproduce child"):
        context(
            PARENT,
            "ACDF",
            reported_events=[{
                "operation_id": "op1",
                "operation_type": "SUBSTITUTION",
                "parent_position_zero_based": 3,
                "child_position_zero_based": 3,
                "wt_aa": "E",
                "mut_aa": "G",
                "sequence_before": PARENT,
                "sequence_after": "ACDG",
                "operator_name": "test-operator",
            }],
        )


def test_direct_operator_event_is_marked_and_reconstructed():
    event = MutationEvent(
        operation_id="direct-1",
        operation_type="SUBSTITUTION",
        parent_position_zero_based=3,
        child_position_zero_based=3,
        wt_aa="E",
        mut_aa="F",
        sequence_before=PARENT,
        sequence_after="ACDF",
        operator_name="direct-operator",
        operator_version="2",
    )
    record = context(PARENT, "ACDF", reported_events=[event])
    assert record.operator_event_source == "DIRECT_OPERATOR_EVENT"
    assert record.mutation_events == (event,)


@pytest.mark.parametrize(
    "overrides",
    [
        {"parent_position_zero_based": 2, "child_position_zero_based": 3},
        {"sequence_after": "FCDF"},
        {"parent_position_zero_based": 99},
    ],
)
def test_direct_substitution_event_rejects_invalid_coordinate_or_extra_changes(overrides):
    fields = {
        "operation_id": "direct-invalid",
        "operation_type": "SUBSTITUTION",
        "parent_position_zero_based": 3,
        "child_position_zero_based": 3,
        "wt_aa": "E",
        "mut_aa": "F",
        "sequence_before": PARENT,
        "sequence_after": "ACDF",
        "operator_name": "direct-operator",
    }
    fields.update(overrides)
    with pytest.raises(MutationContextError):
        MutationEvent(**fields)


@pytest.mark.parametrize(
    ("field", "value"),
    [("author_residue_number", 999), ("author_insertion_code", "A")],
)
def test_bad_author_mapping_abstains(field, value):
    receipt = receipt_for(**{field: value})
    structural = structural_context_from_receipt(
        receipt,
        candidate=candidate_for(receipt),
        expected_wt_aa="N",
    )
    assert structural.status == STRUCTURAL_RECEIPT_ABSTAIN


def test_bad_author_chain_abstains():
    receipt = receipt_for(author_chain="V")
    structural = structural_context_from_receipt(
        receipt,
        candidate=candidate_for(receipt),
        expected_wt_aa="N",
    )
    assert structural.status == STRUCTURAL_RECEIPT_ABSTAIN


def test_initial_pool_path_is_explicitly_ambiguous():
    parent = "MKLAVFALLVFFAGSSDLIRR"
    ledger = MutationContextLedger()
    candidates = generate_candidates(
        parent,
        population_size=2,
        mutation_rate=0.05,
        arise_enabled=False,
        mutation_guidance_mode="uniform_matched",
        generation=1,
        run_id="initial-pool-test",
        initial_sequences=[parent, "MKLAVFALLVFFAGSSDLIRA"],
        enable_mutation_context=True,
        mutation_context_ledger=ledger,
    )
    assert len(candidates) == 2
    assert all(
        candidate.metadata["mutation_classification"] == AMBIGUOUS_LINEAGE
        for candidate in candidates
    )


@pytest.mark.parametrize(
    "mode",
    ["uniform_matched", "mutation_credit", "uniform"],
)
def test_supported_non_pairwise_generation_modes_emit_reconstructable_context(mode):
    parent = "MKLAVFALLVFFAGSSDLIRR"
    ledger = MutationContextLedger()
    root_id = deterministic_root_candidate_id(f"mode-{mode}", parent)
    ledger.add(build_root_context(candidate_id=root_id, run_id=f"mode-{mode}", generation=0, sequence=parent))
    candidates = generate_candidates(
        parent,
        population_size=3,
        mutation_rate=0.05,
        arise_enabled=mode == "mutation_credit",
        mutation_guidance_mode=mode,
        generation=1,
        run_id=f"mode-{mode}",
        random_seed=23,
        enable_mutation_context=True,
        parent_candidate_id=root_id,
        mutation_context_ledger=ledger,
    )
    assert len(candidates) == 3
    assert all(candidate.metadata["mutation_context"]["operator_name"] for candidate in candidates)


def test_legacy_native_generation_path_emits_explicit_fallback_context():
    parent = "MKLAVFALLVFFAGSSDLIRR"
    ledger = MutationContextLedger()
    root_id = deterministic_root_candidate_id("legacy-test", parent)
    ledger.add(build_root_context(candidate_id=root_id, run_id="legacy-test", generation=0, sequence=parent))
    candidates = generate_candidates(
        parent,
        population_size=3,
        mutation_rate=0.05,
        arise_enabled=False,
        mutation_guidance_mode="legacy",
        generation=1,
        run_id="legacy-test",
        enable_mutation_context=True,
        parent_candidate_id=root_id,
        mutation_context_ledger=ledger,
    )
    assert len(candidates) == 3
    assert all(
        candidate.metadata["mutation_context"]["operator_event_source"] in {
            "RECONSTRUCTED_SEQUENCE_DIFF", "SEQUENCE_IDENTITY"
        }
        for candidate in candidates
    )


def test_pairwise_generation_path_emits_context_for_single_and_double_edits():
    parent = "MKLAVFALLVFFAGSSDLIRR"
    ledger = MutationContextLedger()
    root_id = deterministic_root_candidate_id("pairwise-test", parent)
    ledger.add(build_root_context(candidate_id=root_id, run_id="pairwise-test", generation=0, sequence=parent))
    candidates = generate_candidates(
        parent,
        population_size=6,
        mutation_rate=0.05,
        arise_enabled=False,
        mutation_guidance_mode="uniform_pair_matched",
        generation=1,
        run_id="pairwise-test",
        random_seed=29,
        operator_controller=EpistasisEntropyController(),
        enable_mutation_context=True,
        parent_candidate_id=root_id,
        mutation_context_ledger=ledger,
    )
    assert len(candidates) == 6
    assert all("mutation_context" in candidate.metadata for candidate in candidates)


def test_missing_structure_keeps_sequence_context_valid_but_not_structural():
    record = context(PARENT, "ACDF")
    assert record.sequence_level_eligible is True
    assert record.structural_eligible is False
    assert record.structural_context.status == "STRUCTURE_NOT_PROVIDED"


def test_valid_stage1_receipt_produces_structural_context():
    receipt = receipt_for()
    structural = structural_context_from_receipt(
        receipt,
        candidate=candidate_for(receipt),
        expected_wt_aa="N",
        sequence_position_zero_based=0,
        receipt_reference="receipt-1",
    )
    assert structural.status == STRUCTURAL_RECEIPT_PASS
    assert structural.receipt_verification_status == "PASS"
    assert structural.author_residue_number == 31
    assert structural.partner_chain_ids == ("V", "W")


def test_structural_context_wild_type_mismatch_abstains():
    receipt = receipt_for()
    structural = structural_context_from_receipt(
        receipt,
        candidate=candidate_for(receipt),
        expected_wt_aa="A",
    )
    assert structural.status == STRUCTURAL_RECEIPT_ABSTAIN
    assert structural.reason == "STRUCTURAL_CONTEXT_WT_MISMATCH"


def test_bad_structure_hash_abstains():
    receipt = receipt_for(source_structure_sha256="0" * 64)
    structural = structural_context_from_receipt(
        receipt,
        candidate=candidate_for(receipt),
        expected_wt_aa="N",
    )
    assert structural.status == STRUCTURAL_RECEIPT_ABSTAIN


def test_partition_mismatch_abstains():
    receipt = receipt_for()
    candidate = candidate_for(receipt, partner_chains=["H", "W"])
    structural = structural_context_from_receipt(receipt, candidate=candidate)
    assert structural.status == STRUCTURAL_RECEIPT_ABSTAIN


def test_missing_receipt_abstains():
    structural = structural_context_from_receipt(
        None,
        candidate={"raw_id": "missing"},
    )
    assert structural.status == STRUCTURAL_RECEIPT_ABSTAIN


def test_sequence_and_structural_eligibility_are_distinct():
    structural = StructuralContext(
        status=STRUCTURAL_RECEIPT_PASS,
        structure_mapping_status="STRUCTURE_MAPPING_PASS",
        receipt_verification_status="PASS",
        mapped_wt_aa="E",
    )
    record = context(PARENT, "ACDF", structural_context=structural)
    assert record.sequence_level_eligible is True
    assert record.structural_eligible is True


def test_ledger_artifacts_are_label_free_and_integrity_checked(tmp_path):
    ledger = MutationContextLedger()
    ledger.add(build_root_context(candidate_id="root", run_id="r", generation=0, sequence=PARENT))
    ledger.add(context(PARENT, "ACDF", candidate_id="child", parent_id="root"))
    output = tmp_path / "live_mutation_context_v1"
    manifest = ledger.write_artifacts(output, source_hashes={"test": "hash"})
    assert manifest["m2_enabled"] is False
    assert manifest["m3_enabled"] is False
    records = [json.loads(line) for line in (output / "mutation_context_provenance.jsonl").read_text().splitlines()]
    assert records
    assert all("ddG_mutation_kcal_mol" not in record for record in records)
    for line in (output / "mutation_context_integrity_hashes.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert digest == hashlib.sha256((output / name).read_bytes()).hexdigest()


def test_real_production_generation_path_emits_context():
    parent = "MKLAVFALLVFFAGSSDLIRR"
    ledger = MutationContextLedger()
    root_id = deterministic_root_candidate_id("production-test", parent)
    ledger.add(build_root_context(candidate_id=root_id, run_id="production-test", generation=0, sequence=parent))
    candidates = generate_candidates(
        parent,
        population_size=6,
        mutation_rate=0.05,
        arise_enabled=False,
        cache_enabled=True,
        mutation_guidance_mode="uniform_matched",
        generation=1,
        run_id="production-test",
        random_seed=11,
        enable_mutation_context=True,
        parent_candidate_id=root_id,
        mutation_context_ledger=ledger,
    )
    assert len(candidates) == 6
    assert len(ledger.records) == 7
    assert all(candidate.metadata["mutation_context_version"] == CONTRACT_VERSION for candidate in candidates)
    assert all(candidate.metadata["mutation_context"]["candidate_id"] == candidate.metadata["candidate_id"] for candidate in candidates)


def test_feature_disabled_preserves_candidate_shape_and_metadata():
    parent = "MKLAVFALLVFFAGSSDLIRR"
    disabled = generate_candidates(
        parent,
        population_size=4,
        mutation_rate=0.05,
        arise_enabled=False,
        cache_enabled=True,
        mutation_guidance_mode="uniform_matched",
        generation=1,
        run_id="disabled-test",
        random_seed=17,
        enable_mutation_context=False,
    )
    enabled = generate_candidates(
        parent,
        population_size=4,
        mutation_rate=0.05,
        arise_enabled=False,
        cache_enabled=True,
        mutation_guidance_mode="uniform_matched",
        generation=1,
        run_id="disabled-test",
        random_seed=17,
        enable_mutation_context=True,
        parent_candidate_id="disabled-test:root",
    )
    assert [candidate.sequence for candidate in disabled] == [candidate.sequence for candidate in enabled]
    assert all("mutation_context" not in candidate.metadata for candidate in disabled)


def test_root_candidate_id_is_deterministic():
    assert deterministic_root_candidate_id("r", PARENT) == deterministic_root_candidate_id("r", PARENT)

