# AmphiMize live integration repair — manual patch v2

This is an overlay patch for the five live integration failures observed after applying the earlier manual patch v1.

## Included changes

- `src/mutation_context.py`: adds explicit external parent anchors. A parent anchor records a caller-supplied candidate ID and exact sequence at a generation boundary; it is not a root record. The ledger still rejects unresolved parent IDs, sequence mismatches, candidate-ID collisions, and duplicate candidates. Additional event validation in this version also checks that declared edits reconstruct the child sequence exactly.
- `src/population_runner.py`: registers the explicitly supplied generation-boundary parent before candidate contexts are added, only when mutation-context tracking is active and an explicit parent ID is provided.
- `tests/test_mutation_context.py`: fixes the artifact test so the child references the root candidate actually registered in its ledger; adds regression coverage for ambiguous indels and absent lineage.
- `tests/test_live_m2m3_adapter.py`: normalizes a missing pandas insertion code (`NaN`) to the blank insertion code `""` in the 1BJ1 fixture; preserves exact one-residue matching and adds a wrong-residue abstention test. The fixture also supplies complete structure/residue identity fields.
- `tests/test_mutation_context_strict_contract.py`: tests explicit root-vs-ambiguous lineage, parent anchors, and strict event coordinate/sequence checks.

## Apply on macOS

1. Make sure the repository is at the state where the v1 patch has already been applied and the five failures are present.
2. From the repository root, back up the files this patch will replace:

```bash
mkdir -p /tmp/amphimize-live-gap-v2-backup/src /tmp/amphimize-live-gap-v2-backup/tests
cp src/mutation_context.py src/population_runner.py /tmp/amphimize-live-gap-v2-backup/src/
cp tests/test_mutation_context.py tests/test_live_m2m3_adapter.py tests/test_mutation_context_strict_contract.py /tmp/amphimize-live-gap-v2-backup/tests/
```

3. Extract this ZIP into the repository root, allowing the listed files to be replaced:

```bash
unzip -o ~/Downloads/AmphiMize_live_gap_fix_v2.zip -d .
```

## Verify

Run the focused tests first:

```bash
.venv/bin/python -m pytest -q \
  tests/test_mutation_context_strict_contract.py \
  tests/test_live_m2m3_integrity_guards.py \
  tests/test_mutation_context.py \
  tests/test_live_m2m3_adapter.py
```

Then, only if the focused command passes, run the complete suite:

```bash
.venv/bin/python -m pytest -q tests
```

Do not treat the isolated checks below as a substitute for those repository commands.

## Checks performed while preparing this bundle

- `tests/test_mutation_context_strict_contract.py`: 12 passed in the available isolated workspace.
- `python -m py_compile src/mutation_context.py src/population_runner.py`: passed.
- The mutation-context and live-adapter tests could not be fully collected in this isolated workspace because the uploaded source snapshot omits `src/epistasis_entropy.py`, `c/bridge.py`, and the 1BJ1 structure file. Your full local checkout is expected to contain those project dependencies; confirm this by running the commands above.

No P6.2 benchmark data, frozen Stage 1–4 artifacts, ProPepBA sealed outputs, or model-training files are included in this patch.
