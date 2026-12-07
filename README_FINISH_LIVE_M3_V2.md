# AmphiMize live M3 smoke-test repair v2

This patch fixes two concrete issues observed on the user's Mac:

1. The Stage 1 evidence bundle stores a verification summary that does not include `receipt_sha256`. The earlier smoke runner incorrectly required that optional summary field. The updated runner checks the summary's `valid/status`, then independently verifies the actual persisted receipt using `verify_structural_validation_receipt` (the authoritative verifier). If the summary does contain a receipt digest, it must match.
2. `scripts/validate_targetspec_v3_1a3n.py` now adds the repository root to `sys.path` before importing `src.*`, so its `--help` CLI test works when invoked from a different current working directory.

The runner also bootstraps its own repository path. It does not create or alter Stage 1 receipts, change target identities, weaken checks, modify model artifacts, or claim peptide/HERV-K binding.

## Apply

From repository root:

```bash
unzip -o ~/Downloads/AmphiMize_finish_live_m3_patch_v2.zip -d .
```

## Run live integration smoke

```bash
.venv/bin/python scripts/run_live_m3_1a3n_smoke.py
```

## Verify CLI import fix

```bash
.venv/bin/python -m pytest -q tests/test_targetspec_v3_1a3n_harness.py
```

## Full regression suite

```bash
.venv/bin/python -m pytest -q tests
```

The 1A3N run is a protein-assembly interface software integration test only. It is not peptide-binding or HERV-K validation.
