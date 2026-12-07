"""
population_runner.py

Generates candidate peptides using the native C backend or controlled
Python mutation policies.

ARISE's mutation-credit mode learns from eligible, explicitly recorded
parent-child score changes. A missing or invalid structural reward is never
replaced silently with sequence-level fitness.

Modes:
    legacy                  Existing native C mutation generator.
    uniform_matched         Fixed-budget uniform mutation baseline.
    mutation_credit         Fixed-budget mutation-credit adaptive search.
    uniform                 Existing ALE uniform policy.
    hotspot_only            Existing ALE hotspot-only policy.
    hotspot_biased          Existing ALE hotspot-biased policy.
    hotspot_biased_annealed Existing ALE annealed hotspot policy.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any, Callable, Mapping, Sequence

from c.bridge import (
    generate_c_population,
    generate_policy_population,
    process_candidate_peptide,
)

from src.ale_policy import resolve_mutation_policy, mutation_positions
from src.mutation_specific_ale import MutationAssessmentEvidence, MutationSpecificALEPolicy
from src.config import (
    ARISE_ENABLED,
    DIVERSITY_REFILL_ATTEMPTS,
    GENERATIONS,
    MUTATION_RATE,
    POPULATION_SIZE,
    REMOVE_DUPLICATE_CANDIDATES,
)
from src.models import Candidate
from src.epistasis_entropy import (
    EpistasisEntropyController,
    PAIRWISE_MODES,
)
from src.mutation_credit import (
    MutationCreditARISE,
    generate_position_weighted_population,
    mutation_event_budget,
)
from src.mutation_context import (
    MutationContextLedger,
    attach_context,
    context_for_candidate,
)
from src.p4_live_m2m3_adapter import (
    LiveAssessmentLedger,
    LiveM2M3Adapter,
    attach_assessment,
)

logger = logging.getLogger(__name__)


# ==========================================================
# Legacy diagnostic: sequence-position association
# ==========================================================

def estimate_position_effects(
    sequences: list[str],
    scores: list[float],
    *,
    min_group_size: int = 3,
    shrinkage: float = 5.0,
) -> dict[int, float]:
    """
    Estimate the strength of the association between residue identity
    at each position and scores in the supplied candidate set.

    This is an observational association, not a causal mutation effect
    and not evidence of target binding. It is retained for compatibility
    and analysis; mutation_credit mode does not use it as its reward.
    """
    if len(sequences) != len(scores):
        raise ValueError("sequences and scores must have equal length")

    if not sequences:
        return {}

    if min_group_size < 2 or shrinkage < 0:
        raise ValueError("invalid estimator parameters")

    try:
        numeric_scores = [float(score) for score in scores]
    except (TypeError, ValueError) as exc:
        raise ValueError("scores must be numeric and finite") from exc

    if any(not math.isfinite(score) for score in numeric_scores):
        raise ValueError("scores must be finite")

    if any(not isinstance(seq, str) or not seq for seq in sequences):
        raise ValueError("sequences must be nonempty strings")

    normalized_sequences = [seq.upper() for seq in sequences]
    length = len(normalized_sequences[0])

    if any(len(seq) != length for seq in normalized_sequences):
        raise ValueError("all sequences must have equal length")

    ordered = sorted(numeric_scores)

    def quantile(q: float) -> float:
        index = q * (len(ordered) - 1)
        lo = int(index)
        hi = min(lo + 1, len(ordered) - 1)
        fraction = index - lo
        return (
            ordered[lo] * (1.0 - fraction)
            + ordered[hi] * fraction
        )

    median = quantile(0.5)
    scale = max(quantile(0.75) - quantile(0.25), 1e-8)

    standardized = [
        max(-3.0, min(3.0, (score - median) / scale))
        for score in numeric_scores
    ]

    overall = sum(standardized) / len(standardized)
    total_ss = sum((score - overall) ** 2 for score in standardized)

    if total_ss <= 1e-12:
        return {position: 0.0 for position in range(length)}

    effects: dict[int, float] = {}

    for position in range(length):
        groups: dict[str, list[float]] = defaultdict(list)

        for sequence, score in zip(normalized_sequences, standardized):
            groups[sequence[position]].append(score)

        eligible = [
            values
            for values in groups.values()
            if len(values) >= min_group_size
        ]

        if len(eligible) < 2:
            effects[position] = 0.0
            continue

        between_ss = 0.0

        for values in eligible:
            count = len(values)
            group_mean = sum(values) / count
            reliability = count / (count + shrinkage)
            shrunk_mean = overall + reliability * (group_mean - overall)
            between_ss += count * (shrunk_mean - overall) ** 2

        effects[position] = math.sqrt(
            max(0.0, min(1.0, between_ss / total_ss))
        )

    return effects


# ==========================================================
# ARISE mutation-credit engine
# ==========================================================

# The public ARISE_ENGINE name points to the mutation-credit learner.
# Its observe_generation() method accepts only candidates carrying
# explicitly validated, comparable reward metadata.
ARISE_ENGINE = MutationCreditARISE(
    reward_source="validated_target_structural",
    memory_decay=0.90,
    exploration_floor=0.25,
    exploration_c=1.0,
)
# Backward-compatible import name used by existing tests and modules.
ARISEEngine = MutationCreditARISE


# ==========================================================
# Population generation
# ==========================================================

CONTROLLED_MODES = {
    "uniform_matched",
    "mutation_credit",
}

VALID_MODES = {
    "legacy",
    "uniform_matched",
    "mutation_credit",
    "uniform",
    "hotspot_only",
    "hotspot_biased",
    "hotspot_biased_annealed",
    "hotspot_biased_annealed_exploratory",
} | set(PAIRWISE_MODES)


def generate_candidates(
    seed_sequence: str,
    population_size: int = POPULATION_SIZE,
    mutation_rate: float = MUTATION_RATE,
    arise_enabled: bool = ARISE_ENABLED,
    cache_enabled: bool = True,
    hotspot_model: dict | None = None,
    hotspot_enabled: bool = False,
    ale_enabled: bool = False,
    mutation_guidance_mode: str = "legacy",
    generation: int = 1,
    run_id: str = "",
    preserve_sequence: str | None = None,
    total_generations: int | None = None,
    random_seed: int | None = None,
    operator_controller: EpistasisEntropyController | None = None,
    initial_sequences: list[str] | None = None,
    enable_mutation_context: bool = False,
    parent_candidate_id: str | None = None,
    mutation_context_ledger: MutationContextLedger | None = None,
    live_m2m3_adapter: LiveM2M3Adapter | None = None,
    live_assessment_ledger: LiveAssessmentLedger | None = None,
    mutation_specific_ale_policy: bool = False,
    mutation_specific_proposal_assessments: Sequence[MutationAssessmentEvidence | Mapping[str, Any]] | None = None,
    mutation_specific_assessment_provider: Callable[..., Sequence[MutationAssessmentEvidence | Mapping[str, Any]]] | None = None,
    mutation_specific_ale_policy_engine: MutationSpecificALEPolicy | None = None,
    live_structural_evidence_provider: Callable[..., Mapping[str, Any] | None] | None = None,
) -> list[Candidate]:
    """
    Generate and evaluate a population of candidate peptides.

    Controlled comparisons:
        uniform_matched:
            Uses uniform position probabilities with a fixed event budget.

        mutation_credit:
            Uses ARISE's learned position probabilities with the same
            fixed event budget, alphabet, and replacement rule.

    Both controlled modes differ only in the distribution used to select
    mutation positions. The mutation-credit mode learns only when valid,
    comparable parent-child structural reward metadata is supplied by the
    downstream scoring/evaluation layer.

    random_seed:
        Optional deterministic seed. Use the same seed for the baseline and
        adaptive arms of each paired experiment.
    """
    if not isinstance(seed_sequence, str) or not seed_sequence:
        raise ValueError("seed_sequence must be a nonempty string")

    seed_sequence = seed_sequence.upper()

    if population_size <= 0:
        raise ValueError("population_size must be positive")

    if not math.isfinite(float(mutation_rate)):
        raise ValueError("mutation_rate must be finite")

    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be between 0 and 1")

    if mutation_guidance_mode not in VALID_MODES:
        raise ValueError(
            "Unknown mutation_guidance_mode: "
            f"{mutation_guidance_mode!r}. Valid modes: "
            f"{', '.join(sorted(VALID_MODES))}"
        )

    if (
        mutation_guidance_mode == "mutation_credit"
        and not arise_enabled
    ):
        raise ValueError(
            "mutation_credit mode requires arise_enabled=True"
        )

    total_generations = total_generations or GENERATIONS

    if total_generations <= 0:
        raise ValueError("total_generations must be positive")

    if generation <= 0:
        raise ValueError("generation must be positive")

    mode = mutation_guidance_mode

    mutation_specific_active = bool(mutation_specific_ale_policy and initial_sequences is None)
    if mutation_specific_active and not parent_candidate_id:
        raise ValueError(
            "mutation_specific_ale_policy requires an explicit parent_candidate_id; "
            "proposal assessments must be bound to a known parent lineage"
        )
    if mutation_specific_active and mutation_event_budget(len(seed_sequence), mutation_rate) != 1:
        raise ValueError(
            "mutation_specific_ale_policy requires exactly one mutation event per candidate; "
            "the frozen single-substitution M2/M3 models do not support additive multi-mutation guidance"
        )
    context_enabled = (
        enable_mutation_context
        or live_m2m3_adapter is not None
        or mutation_specific_active
    )
    mutation_specific_policy_engine = (
        (mutation_specific_ale_policy_engine or MutationSpecificALEPolicy())
        if mutation_specific_active else None
    )
    mutation_specific_assessment_records = list(mutation_specific_proposal_assessments or ())
    mutation_specific_provider_error: str | None = None
    if mutation_specific_policy_engine is not None:
        if mutation_specific_assessment_provider is not None:
            try:
                provided = mutation_specific_assessment_provider(
                    parent_sequence=seed_sequence,
                    run_id=run_id or "run",
                    generation=generation,
                    parent_candidate_id=parent_candidate_id,
                )
                if provided is None:
                    raise ValueError("ASSESSMENT_PROVIDER_RETURNED_NONE")
                mutation_specific_assessment_records = list(provided)
                audit = mutation_specific_policy_engine.load_assessments(
                    mutation_specific_assessment_records
                )
            except Exception as exc:
                # A failed proposal assessor cannot leak stale records from a
                # previous generation into this one. Clear and fail closed.
                mutation_specific_provider_error = f"{type(exc).__name__}:{exc}"
                audit = mutation_specific_policy_engine.load_assessments(())
                logger.warning(
                    "Mutation-specific ALE assessment provider failed; using neutral fallback: %s",
                    mutation_specific_provider_error,
                )
        elif mutation_specific_proposal_assessments is not None:
            audit = mutation_specific_policy_engine.load_assessments(
                mutation_specific_assessment_records
            )
        else:
            audit = dict(mutation_specific_policy_engine.audit)
        mutation_specific_policy_engine.reset_generation()
        logger.info(
            "Mutation-specific ALE | verified_proposals=%d | rejected=%d | "
            "exploration_floor=%.3f | max_weight_ratio=%.3f | provider_error=%s",
            audit["m3_guided_proposals"],
            audit["records_rejected"],
            mutation_specific_policy_engine.config.exploration_floor,
            mutation_specific_policy_engine.config.max_weight_ratio,
            mutation_specific_provider_error,
        )
    if context_enabled and mutation_context_ledger is None:
        mutation_context_ledger = MutationContextLedger()

    # The caller supplies this generation's parent ID and exact seed sequence.
    # Register that pair as a boundary anchor when its earlier context record
    # is outside this ledger. This is deliberately NOT a declared root: its
    # ancestry may predate the current run or ledger scope.
    if (
        context_enabled
        and mutation_context_ledger is not None
        and parent_candidate_id is not None
        and initial_sequences is None
    ):
        mutation_context_ledger.register_parent_anchor(
            candidate_id=parent_candidate_id,
            sequence=seed_sequence,
        )

    logger.info(
        "Generating candidates | mode=%s | generation=%d/%d | "
        "population_size=%d | mutation_rate=%.4f | random_seed=%s",
        mode,
        generation,
        total_generations,
        population_size,
        mutation_rate,
        random_seed,
    )

    if mutation_specific_active:
        operator_name = "mutation_specific_ale"
        eligible_proposals = (
            mutation_specific_policy_engine.eligible_proposal_count(
                seed_sequence,
                run_id=run_id or "run",
                generation=generation,
                parent_candidate_id=parent_candidate_id,
            )
            if mutation_specific_policy_engine is not None else 0
        )
        policy = {
            "requested_mode": "mutation_specific_ale",
            "mode": "mutation_specific_ale",
            "guided": eligible_proposals > 0,
            "hotspot_start": None,
            "hotspot_end": None,
            "hotspot_discovery_generation": None,
            "hotspot_probability": 0.0,
            "hotspot_positions_used": [],
            "guidance_evidence_status": (
                "verified_mutation_specific_m3"
                if eligible_proposals > 0
                else "no_matching_verified_assessments_uniform_fallback"
            ),
            "eligible_proposal_assessment_count": eligible_proposals,
            "assessment_provider_error": mutation_specific_provider_error,
        }
        probabilities = None
    elif mode in PAIRWISE_MODES:
        operator_name = f"pairwise:{mode}"
        if operator_controller is None:
            raise ValueError(
                f"{mode} requires an EpistasisEntropyController"
            )

        selected = (hotspot_model or {}).get("selected_hotspot")
        hotspot_validated = bool(
            selected
            and (hotspot_model or {}).get(
                "hotspot_significance_validated"
            ) is True
        )
        apply_hotspot = bool(
            mode in {
                "hotspot_epistasis_entropy",
                "hotspot_epistasis_entropy_exploratory",
                "hotspot_entropy_substitution_epistasis_exploratory",
                "hotspot_entropy_substitution_epistasis_exploratory_v2",
                "hotspot_entropy_substitution_epistasis_exploratory_v2_matched",
            }
            and selected
            and (
                hotspot_validated
                or mode in {
                    "hotspot_epistasis_entropy_exploratory",
                    "hotspot_entropy_substitution_epistasis_exploratory",
                    "hotspot_entropy_substitution_epistasis_exploratory_v2",
                    "hotspot_entropy_substitution_epistasis_exploratory_v2_matched",
                }
            )
        )
        hotspot_start = (
            int(selected["start_position"]) if apply_hotspot else None
        )
        hotspot_end = (
            int(selected["end_position"]) if apply_hotspot else None
        )

        policy: dict[str, Any] = {
            "requested_mode": mode,
            "mode": mode,
            "guided": apply_hotspot,
            "hotspot_start": hotspot_start,
            "hotspot_end": hotspot_end,
            "hotspot_discovery_generation": (
                (hotspot_model or {}).get("discovery_generation")
                if apply_hotspot else None
            ),
            # None means not applicable: this method uses a weight multiplier,
            # not the legacy probability-of-guidance schedule.
            "hotspot_probability": None if apply_hotspot else 0.0,
            "hotspot_weight_multiplier": (1.25 if mode in {"hotspot_entropy_substitution_epistasis_exploratory", "hotspot_entropy_substitution_epistasis_exploratory_v2"} else 2.0) if apply_hotspot else 1.0,
            "hotspot_guidance_evidence_status": (
                "validated" if hotspot_validated
                else "exploratory_unvalidated" if apply_hotspot
                else "not_used"
            ),
            "hotspot_positions_used": (
                list(range(hotspot_start, hotspot_end))
                if apply_hotspot else []
            ),
        }
        probabilities = None

    elif mode in CONTROLLED_MODES:
        operator_name = f"controlled:{mode}"
        policy = {
            "requested_mode": mode,
            "mode": mode,
            "guided": mode == "mutation_credit",
            "hotspot_start": None,
            "hotspot_end": None,
            "hotspot_discovery_generation": None,
            "hotspot_probability": 0.0,
        }

        if mode == "uniform_matched":
            probabilities = None
        else:
            probabilities = ARISE_ENGINE.position_probabilities(
                len(seed_sequence)
            )

        logger.info(
            "Controlled mutation policy | mode=%s | budget=%d",
            mode,
            mutation_event_budget(len(seed_sequence), mutation_rate),
        )

    else:
        probabilities = None

        policy = resolve_mutation_policy(
            "uniform" if mode == "legacy" else mode,
            hotspot_model,
            enabled=hotspot_enabled and ale_enabled,
            generation=generation,
            total_generations=total_generations,
        )
        operator_name = (
            "native_c_population"
            if mode == "legacy"
            else f"ale_policy:{policy['mode']}"
        )

        if mode != "legacy":
            logger.info(
                "ALE policy | requested=%s | active=%s | guided=%s | "
                "hotspot=%s:%s | hotspot_probability=%.3f",
                policy["requested_mode"],
                policy["mode"],
                policy["guided"],
                policy["hotspot_start"],
                policy["hotspot_end"],
                policy["hotspot_probability"],
            )

    # Candidate generation can be retried when duplicate removal is active.
            # Candidate generation can be retried when duplicate removal is active.
    # Initialize this BEFORE defining and calling generate_batch.
    attempts = 0
    mutation_specific_decisions_by_sequence: dict[str, dict[str, Any]] = {}

    def generate_batch(size: int) -> list[str]:
        nonlocal attempts

        if mutation_specific_active:
            if mutation_specific_policy_engine is None:
                raise RuntimeError("MUTATION_SPECIFIC_ALE_POLICY_ENGINE_MISSING")
            batch_seed = (
                None
                if random_seed is None
                else int(random_seed) + generation * 1_000_003 + attempts
            )
            generated, decisions = mutation_specific_policy_engine.generate_population(
                seed_sequence,
                pop_size=size,
                mutation_rate=mutation_rate,
                run_id=run_id or "run",
                generation=generation,
                parent_candidate_id=parent_candidate_id,
                seed=batch_seed,
            )
            for child, decision in zip(generated, decisions):
                mutation_specific_decisions_by_sequence[child] = decision.to_dict()
            return generated

        if mode in PAIRWISE_MODES:
            if operator_controller is None:
                raise RuntimeError(
                    f"Missing controller for pairwise mode: {mode}"
                )

            batch_seed = (
                None
                if random_seed is None
                else (
                    int(random_seed)
                    + generation * 1_000_003
                    + attempts
                )
            )

            protected_positions: set[int] = set()
            hotspot_positions: set[int] = set()
            selected = (hotspot_model or {}).get("selected_hotspot")

            # Only the explicitly combined method may consume hotspot data.
            # In particular, do not protect hotspot positions in the entropy
            # ablation: that would silently change its entropy weights.
            if (
                mode in {
                    "hotspot_epistasis_entropy",
                    "hotspot_epistasis_entropy_exploratory",
                    "hotspot_entropy_substitution_epistasis_exploratory",
                    "hotspot_entropy_substitution_epistasis_exploratory_v2",
                    "hotspot_entropy_substitution_epistasis_exploratory_v2_matched",
                }
                and selected
                and (
                    (hotspot_model or {}).get(
                        "hotspot_significance_validated"
                    ) is True
                    or mode in {
                        "hotspot_epistasis_entropy_exploratory",
                        "hotspot_entropy_substitution_epistasis_exploratory",
                        "hotspot_entropy_substitution_epistasis_exploratory_v2",
                        "hotspot_entropy_substitution_epistasis_exploratory_v2_matched",
                    }
                )
            ):
                start = int(selected["start_position"])
                end = int(selected["end_position"])
                hotspot_positions.update(range(start, end))

            population = operator_controller.generate_population(
                seed_sequence,
                pop_size=size,
                seed=batch_seed,
                mode=mode,
                protected_positions=protected_positions,
                hotspot_positions=hotspot_positions,
                hotspot_boost=(
                    1.25
                    if mode in {"hotspot_entropy_substitution_epistasis_exploratory", "hotspot_entropy_substitution_epistasis_exploratory_v2"}
                    else 2.0
                ),
            )

            logger.info(
                "Pair-selection telemetry | generation=%d | mode=%s | "
                "hotspot_positions=%s | hotspot_boost=%.2f | "
                "top_weights=%s | selected_pairs=%s | selected_substitutions=%s",
                generation,
                mode,
                sorted(hotspot_positions),
                2.0 if hotspot_positions else 1.0,
                [
                    (pair, round(weight, 8))
                    for pair, weight
                    in operator_controller.last_pair_weights
                ],
                operator_controller.last_selected_pairs,
                operator_controller.last_selected_substitutions,
            )
            return population

        if mode in CONTROLLED_MODES:
            batch_seed = (
                None
                if random_seed is None
                else (
                    int(random_seed)
                    + generation * 1_000_003
                    + attempts
                )
            )

            return generate_position_weighted_population(
                seed_sequence,
                pop_size=size,
                mutation_rate=mutation_rate,
                probabilities=probabilities,
                seed=batch_seed,
            )

        if mode == "legacy":
            return generate_c_population(
                seed_sequence,
                pop_size=size,
                mutation_rate=mutation_rate,
            )

        return generate_policy_population(
            seed_sequence,
            mutation_rate=mutation_rate,
            guidance_mode=policy["mode"],
            hotspot_start=policy["hotspot_start"],
            hotspot_end=policy["hotspot_end"],
            pop_size=size,
            hotspot_probability=policy["hotspot_probability"],
        )
                    # Generate population and remove duplicates if required.
    sequences: list[str] = []
    seen: set[str] = set()

    if initial_sequences is not None:
        normalized = [
            str(sequence).strip().upper()
            for sequence in initial_sequences
        ]

        if len(normalized) != population_size:
            raise ValueError(
                "Initial pool size must equal population_size: "
                f"{len(normalized)} != {population_size}"
            )

        if len(set(normalized)) != len(normalized):
            raise ValueError("Initial pool contains duplicate sequences.")

        canonical = set("ACDEFGHIKLMNPQRSTVWY")
        for sequence in normalized:
            if len(sequence) != len(seed_sequence):
                raise ValueError(
                    "Initial pool sequence length mismatch: "
                    f"{sequence!r}"
                )
            if not sequence or set(sequence) - canonical:
                raise ValueError(
                    f"Invalid amino-acid sequence in initial pool: {sequence!r}"
                )

        sequences = normalized
        seen = set(normalized)

        logger.info(
            "Shared initial pool injected | candidates=%d | "
            "proposal_operator_active=False",
            len(sequences),
        )

    else:
        max_proposal_batches = max(1, int(DIVERSITY_REFILL_ATTEMPTS))
        total_proposal_budget = population_size * max_proposal_batches
        proposal_budget_used = 0
        proposal_batches = 0

        while (
            len(sequences) < population_size
            and proposal_batches < max_proposal_batches
        ):
            missing = population_size - len(sequences)
            remaining_budget = total_proposal_budget - proposal_budget_used

            if remaining_budget <= 0:
                break

            # Preserve the original first-batch behavior.
            # Oversample only during duplicate-refill batches.
            if REMOVE_DUPLICATE_CANDIDATES and proposal_batches > 0:
                requested_size = min(missing * 4, remaining_budget)
            else:
                requested_size = min(missing, remaining_budget)

            if requested_size <= 0:
                break

            batch = generate_batch(requested_size)

            # Advance the proposal seed for the next batch.
            attempts += 1
            proposal_batches += 1
            proposal_budget_used += requested_size

            before = len(sequences)

            for sequence in batch:
                normalized = str(sequence).strip().upper()

                if not normalized:
                    continue

                if REMOVE_DUPLICATE_CANDIDATES:
                    if normalized in seen:
                        continue
                    seen.add(normalized)

                sequences.append(normalized)

                if len(sequences) >= population_size:
                    break

            logger.debug(
                "Population refill | batch=%d/%d | requested=%d | "
                "accepted=%d | total=%d/%d | proposal_budget=%d/%d",
                proposal_batches,
                max_proposal_batches,
                requested_size,
                len(sequences) - before,
                len(sequences),
                population_size,
                proposal_budget_used,
                total_proposal_budget,
            )

        if len(sequences) != population_size:
            raise RuntimeError(
                "POPULATION_PROPOSAL_EXHAUSTED: could not construct a "
                f"complete population. Expected {population_size}, "
                f"constructed {len(sequences)}; batches={proposal_batches}/"
                f"{max_proposal_batches}; proposals="
                f"{proposal_budget_used}/{total_proposal_budget}; "
                f"duplicate_removal={REMOVE_DUPLICATE_CANDIDATES}."
            )

        logger.info(
            "Population proposal fill complete | population=%d | "
            "batches=%d | proposals=%d/%d",
            population_size,
            proposal_batches,
            proposal_budget_used,
            total_proposal_budget,
        )

    # Preserve the requested elite, if applicable.
    preserved_elite = False

    if (
        initial_sequences is None
        and preserve_sequence
        and preserve_sequence.upper() not in sequences
        and sequences
    ):
        sequences[-1] = preserve_sequence.upper()
        preserved_elite = True

    # Evaluate candidates and attach mutation metadata.
    candidates: list[Candidate] = []
    evaluation_failures = 0

    controlled_budget = mutation_event_budget(
        len(seed_sequence),
        mutation_rate,
    )

    for sequence in sequences:
        sequence = sequence.upper()

        candidate = process_candidate_peptide(
            sequence,
            cache_enabled=cache_enabled,
        )

        if candidate is None:
            evaluation_failures += 1
            logger.warning(
                "Candidate processing returned None; generation will "
                "fail closed if the evaluation budget is not met."
            )
            continue

        if not isinstance(candidate.metadata, dict):
            candidate.metadata = {}

        proposal_decision = mutation_specific_decisions_by_sequence.get(sequence)

        if context_enabled:
            context = context_for_candidate(
                run_id=run_id or "run",
                generation=generation,
                ordinal=len(candidates) + 1,
                parent_candidate_id=parent_candidate_id,
                parent_sequence=seed_sequence,
                child_sequence=sequence,
                operator_name=(
                    "shared_initial_pool"
                    if initial_sequences is not None
                    else operator_name
                ),
                operator_version="population_runner-v1",
                lineage_available=initial_sequences is None,
                candidate_id_override=(
                    proposal_decision.get("assessment_candidate_id")
                    if proposal_decision and proposal_decision.get("policy_action") == "M3_GUIDED"
                    else None
                ),
                pipeline_provenance={
                    "candidate_generation_path": "src.population_runner.generate_candidates",
                    "mutation_guidance_mode": ("mutation_specific_ale" if mutation_specific_active else mode),
                    "initial_sequences_supplied": initial_sequences is not None,
                    "mutation_operations_directly_reported": False,
                    "mutation_operation_fallback": "equal_length_sequence_difference",
                },
            )
            attach_context(candidate, context)
            if mutation_context_ledger is not None:
                mutation_context_ledger.add(context)

            if live_m2m3_adapter is not None:
                # Structural evidence is supplied by an explicit, candidate-scoped
                # provider. The generator never manufactures a Stage 1 receipt or
                # structural descriptors. A provider may return None when there is
                # no compatible, independently validated structure; in that case
                # the adapter retains its normal fail-closed abstention behavior.
                if live_structural_evidence_provider is not None:
                    evidence = live_structural_evidence_provider(
                        candidate=candidate,
                        context=context,
                        run_id=run_id or "run",
                        generation=generation,
                        parent_candidate_id=context.parent_candidate_id,
                    )
                    if evidence is not None:
                        if not isinstance(evidence, Mapping):
                            raise TypeError(
                                "live_structural_evidence_provider must return a mapping or None"
                            )
                        identity = evidence.get("candidate_identity")
                        receipt = evidence.get("structural_receipt")
                        features = evidence.get("structural_features")
                        if not all(isinstance(value, Mapping) for value in (identity, receipt, features)):
                            raise ValueError(
                                "LIVE_STRUCTURAL_EVIDENCE_INCOMPLETE: expected candidate_identity, "
                                "structural_receipt, and structural_features mappings"
                            )
                        identity = dict(identity)
                        receipt = dict(receipt)
                        features = dict(features)

                        # Bind the evidence packet to this exact generated lineage.
                        # These checks are additional to the Stage 1 receipt verifier
                        # and the adapter's residue/feature identity validation.
                        expected_lineage = {
                            "candidate_id": context.candidate_id,
                            "parent_candidate_id": context.parent_candidate_id,
                            "parent_sequence_sha256": context.parent_sequence_sha256,
                            "child_sequence_sha256": context.child_sequence_sha256,
                            "sequence_position_zero_based": context.sequence_position_zero_based,
                        }
                        mismatched_lineage = [
                            key for key, expected in expected_lineage.items()
                            if identity.get(key) != expected
                        ]
                        if mismatched_lineage:
                            raise ValueError(
                                "LIVE_STRUCTURAL_EVIDENCE_LINEAGE_MISMATCH:"
                                + ",".join(mismatched_lineage)
                            )

                        target_id = identity.get("target_id")
                        identity_structure_hash = identity.get(
                            "source_structure_sha256", identity.get("structure_sha256")
                        )
                        receipt_structure_hash = receipt.get("source_structure_sha256")
                        feature_structure_hash = features.get(
                            "structure_sha256", features.get("source_structure_sha256")
                        )
                        if not isinstance(target_id, str) or not target_id.strip():
                            raise ValueError("LIVE_STRUCTURAL_EVIDENCE_TARGET_ID_MISSING")
                        if not identity_structure_hash or not receipt_structure_hash or not feature_structure_hash:
                            raise ValueError("LIVE_STRUCTURAL_EVIDENCE_STRUCTURE_HASH_MISSING")
                        normalized_hashes = {
                            str(identity_structure_hash).lower(),
                            str(receipt_structure_hash).lower(),
                            str(feature_structure_hash).lower(),
                        }
                        if len(normalized_hashes) != 1:
                            raise ValueError("LIVE_STRUCTURAL_EVIDENCE_STRUCTURE_HASH_MISMATCH")
                        if str(features.get("target_id", "")) != target_id:
                            raise ValueError("LIVE_STRUCTURAL_EVIDENCE_TARGET_ID_MISMATCH")
                        if str(receipt.get("raw_id", "")) != str(identity.get("raw_id", "")):
                            raise ValueError("LIVE_STRUCTURAL_EVIDENCE_RECEIPT_RAW_ID_MISMATCH")
                        if str(receipt.get("pdb_id", "")).upper() != str(identity.get("pdb_id", "")).upper():
                            raise ValueError("LIVE_STRUCTURAL_EVIDENCE_PDB_ID_MISMATCH")

                        candidate.metadata["live_structural_identity"] = identity
                        candidate.metadata["structural_validation_receipt"] = receipt
                        candidate.metadata["structural_features"] = features
                        candidate.metadata["live_structural_evidence_provenance"] = dict(
                            evidence.get("provenance", {})
                        ) if isinstance(evidence.get("provenance", {}), Mapping) else {}
                        candidate.metadata["live_structural_evidence_status"] = "PROVIDER_PACKET_BOUND_TO_CANDIDATE"

                assessment = live_m2m3_adapter.assess(
                    context,
                    candidate_identity=candidate.metadata.get(
                        "live_structural_identity"
                    ),
                    structural_receipt=candidate.metadata.get(
                        "structural_validation_receipt"
                    ),
                    structural_features=candidate.metadata.get(
                        "structural_features"
                    ),
                )
                attach_assessment(candidate, assessment)
                if live_assessment_ledger is not None:
                    live_assessment_ledger.add(assessment)

        # Preserve the exact legacy metadata shape when the experimental
        # mutation-specific policy is disabled.
        if mutation_specific_active:
            candidate.metadata["mutation_specific_ale_policy_active"] = True
            candidate.metadata["mutation_specific_ale_proposal"] = proposal_decision

        candidate.metadata['initial_pool_injected'] = (
            initial_sequences is not None
        )
        candidate.metadata['proposal_operator_active'] = (
            initial_sequences is None
        )
        candidate.metadata['proposal_operator_used'] = (
            'shared_initial_pool'
            if initial_sequences is not None
            else ('mutation_specific_ale' if mutation_specific_active else mode)
        )

        changed_positions = mutation_positions(seed_sequence, sequence)

        is_preserved = (
            preserved_elite
            and sequence == (preserve_sequence or "").upper()
        )

        if initial_sequences is not None or is_preserved:
            event_budget = 0
        elif mode in PAIRWISE_MODES:
            event_budget = len(changed_positions)
        elif mutation_specific_active:
            event_budget = 1
        elif mode in CONTROLLED_MODES:
            event_budget = controlled_budget
        else:
            event_budget = round(
                mutation_rate * len(seed_sequence)
            )

        candidate.metadata["changed_positions_count"] = len(
            changed_positions
        )
        candidate.metadata["mutation_event_budget"] = event_budget
        candidate.metadata["mutation_event_count"] = (
            0 if initial_sequences is not None else (
                len(changed_positions)
                if mutation_specific_active or mode == "legacy" or mode in PAIRWISE_MODES
                else event_budget
            )
        )
        candidate.metadata["mutation_origin"] = (
            "pre_generated_shared_pool"
            if initial_sequences is not None
            else "evolutionary_proposal"
        )
        candidate.metadata["root_sequence_distance"] = len(changed_positions)
        candidate.metadata["mutations_proposed_this_generation"] = (
            0 if initial_sequences is not None else len(changed_positions)
        )

        candidate.metadata["mutation_count"] = (
            0 if initial_sequences is not None else len(changed_positions)
        )
        candidate.metadata["mutation_positions"] = changed_positions

        candidate.metadata["parent_sequence"] = seed_sequence
        candidate.metadata["run_id"] = run_id
        candidate.metadata["generation"] = generation

        candidate.metadata["mutation_guidance_mode"] = policy["mode"]
        candidate.metadata["requested_mutation_guidance_mode"] = (
            policy["requested_mode"]
        )
        candidate.metadata["hotspot_guided"] = (
            False if initial_sequences is not None else policy["guided"]
        )
        candidate.metadata["hotspot_probability"] = (
            policy["hotspot_probability"]
        )
        candidate.metadata["hotspot_positions_used"] = list(
            policy.get("hotspot_positions_used", [])
        )
        candidate.metadata["hotspot_weight_multiplier"] = policy.get(
            "hotspot_weight_multiplier", 1.0
        )
        candidate.metadata["hotspot_guidance_evidence_status"] = policy.get(
            "hotspot_guidance_evidence_status", "not_used"
        )
        candidate.metadata["hotspot_discovery_generation"] = (
            policy["hotspot_discovery_generation"]
        )
        candidate.metadata["hotspot_start"] = policy["hotspot_start"]
        candidate.metadata["hotspot_end"] = policy["hotspot_end"]

        candidate.metadata["is_duplicate"] = False
        candidate.metadata["preserved_elite"] = is_preserved

        # Never fabricate structural reward observations.
        candidate.metadata["mutation_reward_source"] = None
        candidate.metadata["mutation_parent_score"] = None
        candidate.metadata["mutation_child_score"] = None
        candidate.metadata["ranking_observation_valid"] = False

        candidates.append(candidate)

    unique_sequence_count = len({
        candidate.sequence for candidate in candidates
    })

    if len(candidates) != population_size:
        raise RuntimeError(
            "POPULATION_EVALUATION_UNDERFILL: refusing to return an "
            f"incomplete population. Expected {population_size}, "
            f"successfully evaluated {len(candidates)}; "
            f"candidate_processing_failures={evaluation_failures}."
        )

    if REMOVE_DUPLICATE_CANDIDATES and unique_sequence_count != population_size:
        raise RuntimeError(
            "POPULATION_DUPLICATES: duplicate sequences remain after "
            f"generation. Expected {population_size} unique candidates, "
            f"got {unique_sequence_count}."
        )

    logger.info(
        "Generated %d candidates (%d unique) | mode=%s | budget=%d",
        len(candidates),
        len({candidate.sequence for candidate in candidates}),
        mode,
        0 if initial_sequences is not None else controlled_budget,
    )

    return candidates
