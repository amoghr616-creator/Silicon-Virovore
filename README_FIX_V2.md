# Live mutation-context patch v2

This patch addresses the five failures shown in the user's local pytest output after applying `live_gap_manual_patch_v1.zip`.

## Fixes

### 1. Explicit generation-boundary parent anchors

`MutationContextLedger` now supports `register_parent_anchor(candidate_id, sequence)`.

An anchor records a caller-supplied parent ID/sequence pair when that parent was created outside the current ledger scope. It is deliberately **not** emitted as a `ROOT_NO_PARENT` record and does not fabricate ancestry. Descendant records can reference the anchor only when their parent sequence matches exactly. Orphan parents remain rejected unless an explicit anchor is registered.

`generate_candidates()` registers the explicit seed parent as a boundary anchor when mutation-context processing is enabled, a `parent_candidate_id` is provided, and the call is not injecting a shared initial pool. Existing pre-registered parent candidate records take precedence and must match the seed sequence.

### 2. Correct parent identity in an existing ledger test

The artifact test registered a root candidate named `root` but created its child with the helper's default parent ID `p1`. The child now explicitly references `root`. This corrects the test fixture without relaxing the ledger's strict unresolved-parent check.

### 3. Blank author insertion-code normalization in the 1BJ1 test fixture

Pandas represents missing insertion codes as `NaN`. The adapter's mapping helper compared the structure's blank insertion code to the literal string `NAN`, causing the fixture to find zero residue matches. The test helper now normalizes missing insertion codes to `""` and uses the normalized value in descriptor metadata.

## Files

- `src/mutation_context.py`
- `src/population_runner.py`
- `tests/test_mutation_context.py`
- `tests/test_live_m2m3_adapter.py`
- `tests/test_mutation_context_strict_contract.py`

## Local application

From the repository root:

```bash
unzip -o ~/Downloads/live_gap_fix_v2.zip -d "$HOME/Desktop/Silicon-Virovore"
```

Then run:

```bash
.venv/bin/python -m pytest -q \
  tests/test_mutation_context_strict_contract.py \
  tests/test_live_m2m3_integrity_guards.py

.venv/bin/python -m pytest -q \
  tests/test_mutation_context.py \
  tests/test_live_m2m3_adapter.py
```

The second command should be run in the complete local repository, where `c.bridge`, `src.epistasis_entropy`, and the 1BJ1 structure are present.

## Verification performed on this patch

- Focused strict-contract and integrity-guard tests: **20 passed** in an isolated source reconstruction.
- Python compilation: passed for the changed Python files.
- The full mutation-context and live-adapter tests were not run in the isolated environment because the uploaded source ZIP did not include `src.epistasis_entropy`, `c.bridge`, or the local 1BJ1 structure. Do not treat the 20-test result as the complete regression suite.

No P6.2 training data, trainer, Stage 1–4 outputs, model results, or structural benchmark artifacts are included in this patch.
