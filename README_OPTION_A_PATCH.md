# AmphiMize Option A — Mutation-Specific ALE Proposal Policy v1

## What this patch adds

This patch adds a feature-flagged, exact-substitution proposal policy as a separate branch in `generate_candidates()`.

It does **not** modify `src/ale_policy.py` or its positional policy implementation. The new setting defaults to `False`:

```python
PipelineSettings().mutation_specific_ale_policy is False
```

When disabled, the new policy adds no metadata keys and does not alter the existing generator branch.

When enabled, the new policy generates exactly one substitution per child and samples among exact `(position_zero_based, wt_aa, mut_aa)` proposals. It requires an explicit parent-candidate ID. Multi-substitution proposals are rejected because the frozen P6.2 model is a single-mutation model.

## Evidence required for M3 guidance

A proposal receives `M3_GUIDED` only when all of the following match:

- A real `LiveAssessment` object produced by `LiveM2M3Adapter`.
- `m3_status == "M3_PASS"` and `structure_receipt_status == "PASS"`.
- Exact mutation-context version, candidate ID, parent ID, parent/child sequence hashes, mutation class, and mutation-event records.
- Exact parent-sequence hash and `(position, WT, MUT)` proposal.
- Matching run ID, generation, and parent-candidate ID at sampling time.
- Receipt hash and verified structural-context hash.
- Candidate-identity hash.
- Descriptor identity matching the Stage 1 verified PDB, structure hash, author chain, author residue number, insertion code, WT identity, partner chains, and sequence position.
- Stage 1 receipt verification repeated at the proposal-policy boundary.
- Frozen P6.2 training-data and trainer hashes.
- The target PDB's complete IF30 component set excluded from training whenever that PDB occurs in the P6 cohort. The adapter's provenance now includes the PDB-to-component index to support this check.

A raw receipt or a caller-provided `PASS` string is insufficient. Missing, stale, conflicting, malformed, or invalid evidence becomes `ABSTAIN_FALLBACK` with neutral proposal weight.

## Frozen default proposal transform

The default policy parameters are:

- Uniform exploration mixture: `0.20`.
- Maximum raw proposal-weight ratio: `3.0`.
- Clip predicted M3 ΔΔG to `[-2.0, +2.0] kcal/mol`.
- Directional score: `-M3_prediction` (negative predicted ΔΔG is favorable under the P6.2 endpoint convention).
- Raw weight: `exp(beta * clip(-M3_prediction, -2, +2))`, where `beta = ln(3) / 4`.
- Final probability: `0.80 * normalized_weight + 0.20 / proposal_count`.

Unassessed proposals have neutral raw weight `1.0`. The exploration mixture maintains a nonzero probability for every possible canonical single substitution. Sampling is without replacement within a generated population. The decision record includes both the initial proposal probability and the actual conditional sampling probability at its draw, as well as a hash of the policy configuration.

These are fixed software-policy defaults, not values optimized against the P6.2 experimental labels. They do not establish that M3-guided search improves search performance.

## Supplying assessments

`generate_candidates()` accepts either:

- `mutation_specific_proposal_assessments`: a sequence of exact precomputed `MutationAssessmentEvidence` records for the current parent/generation; or
- `mutation_specific_assessment_provider`: a callable invoked once per generation with keyword arguments:
  - `parent_sequence`
  - `run_id`
  - `generation`
  - `parent_candidate_id`

The provider must return a sequence of `MutationAssessmentEvidence` records for the exact current parent and generation. A provider exception, `None` return, or invalid record clears that generation's guidance and falls back neutrally; stale records are not carried forward.

`run_pipeline()` accepts the same optional provider and passes it to each generation. The command-line boolean flag alone does not load or create assessments; without a programmatic provider or precomputed assessment sequence, the enabled sampler uses the neutral uniform fallback. It must not be described as M3-guided in that case.

The provider itself must not fabricate structures or features. It must construct each virtual single-substitution context, use the genuine candidate-compatible structural mapping, obtain complete P6.2 M3 descriptors, and pass the Stage 1 receipt to `LiveM2M3Adapter`. If no compatible verified complex exists, it should return no M3 evidence.

## Files in this patch

- `src/mutation_specific_ale.py` — new exact-substitution evidence validator, bounded proposal distribution, and sampler.
- `src/p4_live_m2m3_adapter.py` — adds frozen-cohort PDB-to-IF30 provenance and complete identity hashes to `LiveAssessment`.
- `src/population_runner.py` — feature-flagged production candidate-generation branch and per-generation assessment-provider hook.
- `src/mutation_context.py` — optional candidate-ID override so a selected proposal retains the exact pre-assessed identity.
- `src/config.py` — default-off `mutation_specific_ale_policy` setting.
- `run_pipeline.py` — run-level provider plumbing and CLI feature flag.
- `tests/test_mutation_specific_ale.py` — synthetic mechanics tests; all prediction/receipt values in this file are test fixtures only.

## Validation performed in the isolated uploaded source bundle

- `python -m py_compile` on all changed Python modules: passed.
- `PYTHONPATH=. python -m pytest -q tests`: **36 passed, 0 failed, 0 skipped**.
- The tests exercise the real `generate_candidates()` branch using the native bridge in the isolated source bundle.
- Tests cover exact-substitution isolation, missing and tampered receipts, repeated Stage 1 verification, identity/mapping mismatch, stale run/generation/parent assessments, full IF30 exclusion for a target PDB, bounded weights, exploration floor, without-replacement sampling probabilities, dynamic per-generation provider invocation, and default-off parity.

These tests use synthetic test fixtures for proposal predictions and a test receipt verifier. They verify policy mechanics, not real structural evidence or HERV-K Env prediction. The uploaded source bundle did not include the full repository, the production Stage 1 gate module, the real 1BJ1 structure, or all full-repository dependencies; those must be tested on the user's complete repository.

## Apply on macOS

Back up or commit your current work first. From the repository root:

```bash
unzip -o ~/Downloads/ale_option_a_patch_v1.zip -d "$HOME/Desktop/Silicon-Virovore"
```

Run focused tests:

```bash
.venv/bin/python -m pytest -q tests/test_mutation_specific_ale.py
```

Then run the full repository suite:

```bash
.venv/bin/python -m pytest -q tests
```

Do not enable the policy for a biological/HERV-K search until genuine, exact, Stage 1-verified proposal assessments exist and the parent/target structural mapping is demonstrated.
