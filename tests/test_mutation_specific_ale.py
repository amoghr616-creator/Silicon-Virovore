"""Tests for the feature-flagged exact-substitution ALE policy.

Predicted ddG values in these tests are synthetic fixtures used only to test
policy mechanics; they are not biological or HERV-K results.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from src.mutation_context import build_mutation_context
from src.mutation_specific_ale import (
    MutationAssessmentEvidence,
    MutationSpecificALEConfig,
    MutationSpecificALEPolicy,
    mutation_specific_candidate_id,
)
from src.p4_live_m2m3_adapter import (
    LiveAssessment,
    candidate_identity_sha256,
    canonical_sha256,
)


PARENT = "ACDEFGH" + "A" + "IKLMNPQRSTVWY"
POSITION = 7
STRUCTURE_SHA = "a" * 64


def _record(mut_aa: str, m3_prediction: float | None, *, receipt_mode: str = "valid", candidate_suffix: str | None = None, run_id: str = "synthetic-policy-test", generation: int = 1, parent_candidate_id: str = "parent-1", production_operator: bool = False):
    child = PARENT[:POSITION] + mut_aa + PARENT[POSITION + 1:]
    candidate_id = mutation_specific_candidate_id(run_id, generation, PARENT, POSITION, "A", mut_aa)
    if candidate_suffix:
        candidate_id = f"{candidate_id}:{candidate_suffix}"
    context = build_mutation_context(
        candidate_id=candidate_id,
        run_id=run_id,
        generation=generation,
        parent_candidate_id=parent_candidate_id,
        parent_sequence=PARENT,
        child_sequence=child,
        operator_name="mutation_specific_ale" if production_operator else "hypothetical_test_fixture",
        operator_version="population_runner-v1" if production_operator else "1",
    )
    receipt = {
        "receipt_id": "synthetic-valid-receipt",
        "pdb_id": "1ABC",
        "source_structure_sha256": STRUCTURE_SHA,
        "author_chain": "A",
        "author_residue_number": 8,
        "author_insertion_code": "",
        "partner_chains": ["B"],
        "wt_aa": "A",
        "synthetic_test_fixture": True,
    } if receipt_mode != "missing" else None
    candidate_identity = {
        "candidate_id": candidate_id,
        "pdb_id": "1ABC",
        "structure_sha256": STRUCTURE_SHA,
        "source_structure_sha256": STRUCTURE_SHA,
        "author_chain": "A",
        "author_residue_number": 8,
        "author_insertion_code": "",
        "partner_chain_ids": ["B"],
        "wt_aa": "A",
        "if30_group": "IF30_TEST_COMPONENT",
    }
    verified_context = {
        "status": "STRUCTURAL_RECEIPT_PASS" if receipt_mode == "valid" else "STRUCTURAL_RECEIPT_ABSTAIN",
        "pdb_id": "1ABC",
        "structure_sha256": STRUCTURE_SHA,
        "model_id": "0",
        "target_chain": "A",
        "partner_chain_ids": ["B"],
        "author_chain": "A",
        "author_residue_number": 8,
        "author_insertion_code": "",
        "sequence_position_zero_based": POSITION,
        "receipt_verification_status": "PASS" if receipt_mode == "valid" else "FAIL",
        "mapped_wt_aa": "A",
    }
    structural_identity = {
        "pdb_id": "1ABC",
        "structure_sha256": STRUCTURE_SHA,
        "author_chain": "A",
        "author_residue_number": 8,
        "author_insertion_code": "",
        "wt_aa": "A",
        "partner_chain_ids": ["B"],
    }
    passed = receipt_mode == "valid" and m3_prediction is not None
    assessment = LiveAssessment(
        candidate_id=candidate_id,
        parent_candidate_id=parent_candidate_id,
        mutation_context_version=context.mutation_context_version,
        parent_sequence_sha256=context.parent_sequence_sha256,
        child_sequence_sha256=context.child_sequence_sha256,
        mutation_events=tuple(event.to_dict() for event in context.mutation_events),
        mutation_classification=context.mutation_classification,
        m2_status="M2_PASS",
        m2_prediction=-0.2,
        m3_status="M3_PASS" if passed else "M3_ABSTAIN_INVALID_RECEIPT",
        m3_prediction=m3_prediction if passed else None,
        structure_receipt_status="PASS" if receipt_mode == "valid" else "FAIL",
        structure_descriptor_sha256="b" * 64 if passed else None,
        training_dataset_sha256="0fb765919b2d8159eb43f13e5ee2069cfcd966d707c5d7ea13168ed92bd7c218",
        excluded_training_components=("IF30_TEST_COMPONENT",),
        model_implementation_sha256="8b7d1a31d3461bc3cd5fbc2e8fea669d8d8642f3e81b1ece2b9a9808a877c039",
        arise_assessment_status="TELEMETRY_ONLY_NOT_CONNECTED",
        ale_integration_status="NOT_CONNECTED",
        inference_scope="synthetic_test_fixture",
        reason=None if passed else "SYNTHETIC_MISSING_OR_INVALID_RECEIPT",
        provenance={
            "synthetic_test_fixture": True,
            "training_dataset_sha256": "0fb765919b2d8159eb43f13e5ee2069cfcd966d707c5d7ea13168ed92bd7c218",
            "model_implementation_sha256": "8b7d1a31d3461bc3cd5fbc2e8fea669d8d8642f3e81b1ece2b9a9808a877c039",
            "training_components": [],
            "excluded_training_components": ["IF30_TEST_COMPONENT"],
            "pdb_component_index": {"1ABC": ["IF30_TEST_COMPONENT"]},
        },
        structural_receipt_sha256=canonical_sha256(receipt) if receipt is not None else None,
        structural_context_sha256=canonical_sha256(verified_context) if receipt is not None else None,
        candidate_identity_sha256=candidate_identity_sha256(candidate_identity),
        verified_structural_context=verified_context if receipt is not None else None,
        structural_identity=structural_identity if passed else None,
    )
    return MutationAssessmentEvidence(
        context=context,
        assessment=assessment,
        candidate_identity=candidate_identity,
        structural_receipt=receipt,
    )


def _verifier(receipt, identity):
    valid = (
        receipt.get("synthetic_test_fixture") is True
        and receipt.get("source_structure_sha256") == identity.get("source_structure_sha256")
        and receipt.get("author_chain") == identity.get("author_chain")
        and receipt.get("author_residue_number") == identity.get("author_residue_number")
    )
    return {"valid": valid, "error_code": None if valid else "SYNTHETIC_RECEIPT_MISMATCH"}


def _decision(policy, mut_aa):
    proposals, _probabilities, decisions = policy.distribution(
        PARENT, run_id="synthetic-policy-test", generation=1, parent_candidate_id="parent-1"
    )
    return next(
        decision for proposal, decision in zip(proposals, decisions)
        if proposal.position_zero_based == POSITION and proposal.wt_aa == "A" and proposal.mut_aa == mut_aa
    )


def test_exact_substitution_specificity_and_directional_weights():
    # Synthetic fixture values solely test exact proposal isolation.
    av = _record("V", -1.2)
    ak = _record("K", +2.1)
    ag = _record("G", None, receipt_mode="missing")
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    audit = policy.load_assessments([av, ak, ag])

    d_av = _decision(policy, "V")
    d_ak = _decision(policy, "K")
    d_ag = _decision(policy, "G")

    assert audit["records_verified"] == 2
    assert audit["records_rejected"] == 1
    assert d_av.policy_action == "M3_GUIDED"
    assert d_av.proposal_weight > 1.0
    assert d_ak.policy_action == "M3_GUIDED"
    assert d_ak.proposal_weight < 1.0
    assert d_ag.policy_action == "ABSTAIN_FALLBACK"
    assert d_ag.proposal_weight == 1.0
    assert d_av.position_zero_based == d_ak.position_zero_based == d_ag.position_zero_based == POSITION


def test_missing_receipt_abstains_and_keeps_neutral_weight():
    ag = _record("G", None, receipt_mode="missing")
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    policy.load_assessments([ag])
    decision = _decision(policy, "G")
    assert decision.policy_action == "ABSTAIN_FALLBACK"
    assert decision.proposal_weight == 1.0
    assert decision.m3_prediction is None


def test_tampered_receipt_abstains_even_when_assessment_previously_passed():
    av = _record("V", -1.2)
    tampered_receipt = dict(av.structural_receipt)
    tampered_receipt["source_structure_sha256"] = "0" * 64
    tampered = MutationAssessmentEvidence(
        context=av.context,
        assessment=av.assessment,
        candidate_identity=av.candidate_identity,
        structural_receipt=tampered_receipt,
    )
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    policy.load_assessments([tampered])
    decision = _decision(policy, "V")
    assert decision.policy_action == "ABSTAIN_FALLBACK"
    assert decision.proposal_weight == 1.0
    assert "RECEIPT" in (decision.reason or "")


def test_candidate_or_mutation_identity_mismatch_abstains():
    av = _record("V", -1.2)
    # Reuse a valid assessment against a different candidate context.
    other = _record("K", +1.0)
    bad = MutationAssessmentEvidence(
        context=other.context,
        assessment=av.assessment,
        candidate_identity=av.candidate_identity,
        structural_receipt=av.structural_receipt,
    )
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    policy.load_assessments([bad])
    decision = _decision(policy, "K")
    assert decision.policy_action == "ABSTAIN_FALLBACK"
    assert decision.proposal_weight == 1.0


def test_exploration_floor_and_maximum_weight_ratio_are_enforced():
    records = [
        _record("V", -100.0),
        _record("K", +100.0),
    ]
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    policy.load_assessments(records)
    proposals, probabilities, decisions = policy.distribution(
        PARENT, run_id="synthetic-policy-test", generation=1, parent_candidate_id="parent-1"
    )

    assert math.isclose(sum(probabilities), 1.0, rel_tol=0, abs_tol=1e-12)
    assert min(probabilities) >= policy.config.exploration_floor / len(proposals) - 1e-12
    assert max(d.proposal_weight for d in decisions) / min(d.proposal_weight for d in decisions) <= policy.config.max_weight_ratio + 1e-12
    assert max(probabilities) / min(probabilities) <= policy.config.max_weight_ratio + 1e-12


def test_single_substitution_generator_uses_exact_proposal_assessments():
    av = _record("V", -1.2)
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    policy.load_assessments([av])
    children, decisions = policy.generate_population(
        PARENT,
        pop_size=40,
        mutation_rate=1.0 / len(PARENT),
        run_id="synthetic-policy-test",
        generation=1,
        parent_candidate_id="parent-1",
        seed=42,
    )
    assert len(children) == 40
    assert len(decisions) == 40
    for child, decision in zip(children, decisions):
        changed = [i for i, (a, b) in enumerate(zip(PARENT, child)) if a != b]
        assert len(changed) == 1
        assert changed[0] == decision.position_zero_based
        assert PARENT[changed[0]] == decision.wt_aa
        assert child[changed[0]] == decision.mut_aa
    assert all(len(child) == len(PARENT) for child in children)


def test_policy_requires_single_event_per_candidate():
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    with pytest.raises(ValueError, match="EXACTLY_ONE_SUBSTITUTION"):
        policy.generate_population(PARENT, pop_size=2, mutation_rate=0.20, run_id="synthetic-policy-test", generation=1, parent_candidate_id="parent-1", seed=1)


def test_default_config_keeps_mutation_specific_policy_disabled():
    from src.config import PipelineSettings

    assert PipelineSettings().mutation_specific_ale_policy is False


def test_legacy_positional_ale_resolver_is_unchanged():
    from src.ale_policy import resolve_mutation_policy

    result = resolve_mutation_policy(
        "uniform",
        None,
        enabled=True,
        generation=1,
        total_generations=3,
    )
    assert result["mode"] == "uniform"
    assert result["guided"] is False
    assert result["hotspot_probability"] == 0.0


def test_feature_flag_routes_exact_verified_proposal_through_real_candidate_generator():
    """Exercise the production generate_candidates branch with a synthetic fixture."""
    from src.population_runner import generate_candidates

    run_id = "ale-option-a-generator-test"
    parent_id = "parent-1"
    av = _record(
        "V",
        -1.2,
        run_id=run_id,
        generation=1,
        parent_candidate_id=parent_id,
        production_operator=True,
    )
    engine = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    engine.load_assessments([av])

    selected_seed = None
    for seed in range(5000):
        engine.reset_generation()
        _children, decisions = engine.generate_population(
            PARENT,
            pop_size=1,
            mutation_rate=1.0 / len(PARENT),
            run_id=run_id,
            generation=1,
            parent_candidate_id=parent_id,
            seed=seed + 1_000_003,
        )
        decision = decisions[0]
        if (
            decision.policy_action == "M3_GUIDED"
            and decision.position_zero_based == POSITION
            and decision.wt_aa == "A"
            and decision.mut_aa == "V"
        ):
            selected_seed = seed
            break
    assert selected_seed is not None, "deterministic seed search should find the guided proposal"

    engine.reset_generation()
    candidates = generate_candidates(
        PARENT,
        population_size=1,
        mutation_rate=1.0 / len(PARENT),
        arise_enabled=False,
        cache_enabled=True,
        mutation_guidance_mode="legacy",
        generation=1,
        run_id=run_id,
        random_seed=selected_seed,
        enable_mutation_context=True,
        parent_candidate_id=parent_id,
        mutation_specific_ale_policy=True,
        mutation_specific_ale_policy_engine=engine,
    )

    assert len(candidates) == 1
    candidate = candidates[0]
    decision = candidate.metadata["mutation_specific_ale_proposal"]
    assert decision["policy_action"] == "M3_GUIDED"
    assert decision["position_zero_based"] == POSITION
    assert decision["wt_aa"] == "A"
    assert decision["mut_aa"] == "V"
    assert candidate.metadata["mutation_context"]["candidate_id"] == av.context.candidate_id
    assert candidate.metadata["mutation_specific_ale_policy_active"] is True
    assert candidate.metadata["proposal_operator_used"] == "mutation_specific_ale"
    assert candidate.metadata["changed_positions_count"] == 1


def test_stage1_verifier_is_reinvoked_at_policy_boundary_after_receipt_rehash():
    av = _record("V", -1.2)
    tampered_receipt = dict(av.structural_receipt)
    tampered_receipt["source_structure_sha256"] = "0" * 64
    # Re-hash the modified receipt to bypass the simple stale-hash guard and
    # exercise the Stage 1 verifier itself.
    updated_assessment = replace(
        av.assessment,
        structural_receipt_sha256=canonical_sha256(tampered_receipt),
    )
    tampered = MutationAssessmentEvidence(
        context=av.context,
        assessment=updated_assessment,
        candidate_identity=av.candidate_identity,
        structural_receipt=tampered_receipt,
    )
    calls = {"count": 0}

    def rejecting_verifier(receipt, identity):
        calls["count"] += 1
        return {"valid": False, "error_code": "SYNTHETIC_TAMPER_REJECTED"}

    policy = MutationSpecificALEPolicy(receipt_verifier=rejecting_verifier)
    policy.load_assessments([tampered])
    decision = _decision(policy, "V")
    assert calls["count"] == 1
    assert decision.policy_action == "ABSTAIN_FALLBACK"
    assert decision.proposal_weight == 1.0
    assert "STAGE1_RECEIPT_REJECTED" in (decision.reason or "")


def test_stale_run_generation_or_parent_assessment_never_guides_current_proposal():
    stale = _record(
        "V", -1.2,
        run_id="old-run",
        generation=1,
        parent_candidate_id="old-parent",
    )
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    policy.load_assessments([stale])
    proposals, _probabilities, decisions = policy.distribution(
        PARENT,
        run_id="new-run",
        generation=2,
        parent_candidate_id="new-parent",
    )
    decision = next(
        d for p, d in zip(proposals, decisions)
        if p.position_zero_based == POSITION and p.wt_aa == "A" and p.mut_aa == "V"
    )
    assert decision.policy_action == "ABSTAIN_FALLBACK"
    assert decision.m3_prediction is None
    assert decision.reason == "ASSESSMENT_RUN_GENERATION_OR_PARENT_MISMATCH"
    assert policy.eligible_proposal_count(
        PARENT, run_id="new-run", generation=2, parent_candidate_id="new-parent"
    ) == 0


def test_structural_sequence_position_and_mapped_wt_are_bound_to_mutation_event():
    av = _record("V", -1.2)
    altered_context = dict(av.assessment.verified_structural_context)
    altered_context["sequence_position_zero_based"] = POSITION + 1
    updated_assessment = replace(
        av.assessment,
        structural_context_sha256=canonical_sha256(altered_context),
        verified_structural_context=altered_context,
    )
    bad = MutationAssessmentEvidence(
        context=av.context,
        assessment=updated_assessment,
        candidate_identity=av.candidate_identity,
        structural_receipt=av.structural_receipt,
    )
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    policy.load_assessments([bad])
    decision = _decision(policy, "V")
    assert decision.policy_action == "ABSTAIN_FALLBACK"
    assert decision.reason == "STRUCTURAL_SEQUENCE_POSITION_MISMATCH"


def test_mismatched_candidate_id_in_structural_identity_abstains():
    av = _record("V", -1.2)
    identity = dict(av.candidate_identity)
    identity["candidate_id"] = "different-candidate"
    updated_assessment = replace(
        av.assessment,
        candidate_identity_sha256=candidate_identity_sha256(identity),
    )
    bad = MutationAssessmentEvidence(
        context=av.context,
        assessment=updated_assessment,
        candidate_identity=identity,
        structural_receipt=av.structural_receipt,
    )
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    policy.load_assessments([bad])
    decision = _decision(policy, "V")
    assert decision.policy_action == "ABSTAIN_FALLBACK"
    assert decision.reason == "CANDIDATE_IDENTITY_ID_MISMATCH"


def test_mutation_specific_policy_requires_explicit_parent_identity_in_generator():
    from src.population_runner import generate_candidates

    with pytest.raises(ValueError, match="explicit parent_candidate_id"):
        generate_candidates(
            PARENT,
            population_size=1,
            mutation_rate=1.0 / len(PARENT),
            mutation_specific_ale_policy=True,
            run_id="missing-parent-id",
            random_seed=4,
        )


def test_default_generator_does_not_add_mutation_specific_metadata():
    from src.population_runner import generate_candidates

    candidates = generate_candidates(
        PARENT,
        population_size=3,
        mutation_rate=1.0 / len(PARENT),
        arise_enabled=False,
        cache_enabled=True,
        mutation_guidance_mode="uniform_matched",
        generation=1,
        run_id="legacy-default-metadata-test",
        random_seed=2026,
        mutation_specific_ale_policy=False,
    )
    assert len(candidates) == 3
    for candidate in candidates:
        assert "mutation_specific_ale_policy_active" not in candidate.metadata
        assert "mutation_specific_ale_proposal" not in candidate.metadata


def test_all_training_components_for_target_pdb_must_be_excluded():
    av = _record("V", -1.2)
    provenance = dict(av.assessment.provenance)
    provenance["pdb_component_index"] = {
        "1ABC": ["IF30_TEST_COMPONENT", "IF30_OTHER_COMPONENT"]
    }
    updated_assessment = replace(av.assessment, provenance=provenance)
    record = MutationAssessmentEvidence(
        context=av.context,
        assessment=updated_assessment,
        candidate_identity=av.candidate_identity,
        structural_receipt=av.structural_receipt,
    )
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    policy.load_assessments([record])
    decision = _decision(policy, "V")
    assert decision.policy_action == "ABSTAIN_FALLBACK"
    assert decision.reason == "TARGET_PDB_COMPONENTS_NOT_FULLY_EXCLUDED"


def test_malformed_descriptor_identity_abstains_without_crashing_loader():
    av = _record("V", -1.2)
    malformed_identity = dict(av.assessment.structural_identity)
    malformed_identity["partner_chain_ids"] = None
    updated_assessment = replace(av.assessment, structural_identity=malformed_identity)
    record = MutationAssessmentEvidence(
        context=av.context,
        assessment=updated_assessment,
        candidate_identity=av.candidate_identity,
        structural_receipt=av.structural_receipt,
    )
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    audit = policy.load_assessments([record])
    decision = _decision(policy, "V")
    assert audit["records_rejected"] == 1
    assert decision.policy_action == "ABSTAIN_FALLBACK"
    assert decision.reason.startswith("ASSESSMENT_VALIDATION_ERROR:")


def test_without_replacement_decisions_record_actual_conditional_sampling_probability():
    av = _record("V", -1.2)
    policy = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    policy.load_assessments([av])
    proposals, base_probabilities, _ = policy.distribution(
        PARENT, run_id="synthetic-policy-test", generation=1, parent_candidate_id="parent-1"
    )
    policy.reset_generation()
    _children, decisions = policy.generate_population(
        PARENT,
        pop_size=8,
        mutation_rate=1.0 / len(PARENT),
        run_id="synthetic-policy-test",
        generation=1,
        parent_candidate_id="parent-1",
        seed=71,
    )
    remaining = set(range(len(proposals)))
    for draw_index, decision in enumerate(decisions, start=1):
        selected_idx = next(
            idx for idx, proposal in enumerate(proposals)
            if proposal.key == (decision.position_zero_based, decision.wt_aa, decision.mut_aa)
        )
        denominator = sum(base_probabilities[idx] for idx in remaining)
        expected = base_probabilities[selected_idx] / denominator
        assert math.isclose(decision.sampling_probability_at_draw, expected, rel_tol=0, abs_tol=1e-12)
        assert decision.sampling_draw_index == draw_index
        assert decision.remaining_proposal_count == len(remaining)
        assert decision.policy_version == "mutation-specific-ale-v1"
        assert len(decision.policy_config_sha256) == 64
        if decision.policy_action == "M3_GUIDED":
            assert decision.training_dataset_sha256 == av.assessment.training_dataset_sha256
            assert decision.model_implementation_sha256 == av.assessment.model_implementation_sha256
        else:
            assert decision.training_dataset_sha256 is None
            assert decision.model_implementation_sha256 is None
        remaining.remove(selected_idx)


def test_dynamic_assessment_provider_is_invoked_for_current_parent_generation():
    from src.population_runner import generate_candidates

    run_id = "ale-option-a-provider-test"
    parent_id = "current-parent"
    av = _record(
        "V", -1.2, run_id=run_id, generation=3,
        parent_candidate_id=parent_id, production_operator=True,
    )
    engine = MutationSpecificALEPolicy(receipt_verifier=_verifier)
    engine.load_assessments([av])
    selected_seed = None
    for seed in range(5000):
        engine.reset_generation()
        _children, decisions = engine.generate_population(
            PARENT,
            pop_size=1,
            mutation_rate=1.0 / len(PARENT),
            run_id=run_id,
            generation=3,
            parent_candidate_id=parent_id,
            seed=seed + 3_000_009,
        )
        d = decisions[0]
        if (d.policy_action, d.position_zero_based, d.wt_aa, d.mut_aa) == ("M3_GUIDED", POSITION, "A", "V"):
            selected_seed = seed
            break
    assert selected_seed is not None

    calls = []

    def provider(*, parent_sequence, run_id, generation, parent_candidate_id):
        calls.append((parent_sequence, run_id, generation, parent_candidate_id))
        return [av]

    candidates = generate_candidates(
        PARENT,
        population_size=1,
        mutation_rate=1.0 / len(PARENT),
        arise_enabled=False,
        cache_enabled=True,
        mutation_guidance_mode="legacy",
        generation=3,
        run_id=run_id,
        random_seed=selected_seed,
        enable_mutation_context=True,
        parent_candidate_id=parent_id,
        mutation_specific_ale_policy=True,
        mutation_specific_assessment_provider=provider,
        mutation_specific_ale_policy_engine=MutationSpecificALEPolicy(receipt_verifier=_verifier),
    )
    assert calls == [(PARENT, run_id, 3, parent_id)]
    assert candidates[0].metadata["mutation_specific_ale_proposal"]["policy_action"] == "M3_GUIDED"


def test_default_off_implicit_and_explicit_false_have_identical_outputs():
    from src.population_runner import generate_candidates

    kwargs = dict(
        seed_sequence=PARENT,
        population_size=3,
        mutation_rate=1.0 / len(PARENT),
        arise_enabled=False,
        cache_enabled=True,
        mutation_guidance_mode="uniform_matched",
        generation=1,
        run_id="default-off-parity",
        random_seed=301,
    )
    from c.bridge import clear_evaluation_cache

    clear_evaluation_cache()
    implicit = generate_candidates(**kwargs)
    clear_evaluation_cache()
    explicit = generate_candidates(**kwargs, mutation_specific_ale_policy=False)
    assert [c.sequence for c in implicit] == [c.sequence for c in explicit]
    assert [c.c_score for c in implicit] == [c.c_score for c in explicit]
    assert [c.overall_score for c in implicit] == [c.overall_score for c in explicit]
    assert [c.metadata for c in implicit] == [c.metadata for c in explicit]
