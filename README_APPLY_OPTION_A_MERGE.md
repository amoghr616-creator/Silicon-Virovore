# AmphiMize live integration + Option A merge

This is a surgical merge for the full-suite regression introduced when the live-integration v2 patch replaced `src/population_runner.py` with a version that omitted the previously added mutation-specific ALE generator hook.

## Files included

- `src/population_runner.py`: restores the feature-flagged, default-off mutation-specific ALE proposal branch and its exact per-generation assessment-provider path. It retains the v2 explicit `register_parent_anchor(...)` call, and mutation-context mode remains enabled when the optional policy is active.
- `src/mutation_context.py`: retains v2 parent-anchor validation and adds the `candidate_id_override` field needed to preserve the exact identity of a verified pre-assessed proposal.

No tests, benchmark data, trained models, Stage 1–4 artifacts, configuration, CLI files, or adapter files are overwritten by this patch.

## Apply

From the repository root, first preserve the current versions:

```bash
mkdir -p /tmp/amphimize-option-a-merge-backup
cp src/population_runner.py src/mutation_context.py /tmp/amphimize-option-a-merge-backup/
```

Then extract this ZIP into the repository root, allowing it to replace only the two source files:

```bash
unzip -o ~/Downloads/AmphiMize_option_a_merge_v2.zip -d .
```

## Verify

First run the Option A tests:

```bash
.venv/bin/python -m pytest -q tests/test_mutation_specific_ale.py
```

Then run the four live integration test files:

```bash
.venv/bin/python -m pytest -q \
  tests/test_mutation_context_strict_contract.py \
  tests/test_live_m2m3_integrity_guards.py \
  tests/test_mutation_context.py \
  tests/test_live_m2m3_adapter.py
```

Finally rerun the full suite:

```bash
.venv/bin/python -m pytest -q tests
```

Do not enable mutation-specific ALE for HERV-K or any biological search based solely on synthetic mechanics tests. The policy is default-off, and M3 guidance requires genuine candidate-compatible structural evidence and a verified Stage 1 receipt.
