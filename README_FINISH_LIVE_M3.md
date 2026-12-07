# AmphiMize: finish the live structural M3 smoke test

This patch adds `scripts/run_live_m3_1a3n_smoke.py`. It uses the existing TEST_ONLY
1A3N Stage 1 evidence bundle and the repository's real `TargetSpec` ingestion,
receipt verifier, structural feature extractor, live M2/M3 adapter, and
`generate_candidates()` candidate-processing path.

The script:

1. Re-verifies the saved Stage 1 receipt against the current 1A3N mmCIF bytes.
2. Rebuilds a two-subunit TargetSpec for target chains A/B and partner chains C/D.
3. Checks negative controls for incorrect WT and chain partition.
4. Finds a deterministic, single-substitution generated sequence at the exact
   mapped residue using the same mutation generator and seed transformation as
   `generate_candidates()`.
5. Calls `generate_candidates()` with a candidate-scoped evidence provider.
6. The provider only supplies evidence for that exact single substitution,
   extracts descriptors after Stage 1 verification, and binds the packet to
   candidate/parent IDs and sequence hashes.
7. Requires the actual live M3 adapter to return `M3_PASS` with receipt `PASS`.
8. Writes a non-overwriting JSON report.

## Run from the repository root

```bash
PYTHONPATH="$PWD" .venv/bin/python scripts/run_live_m3_1a3n_smoke.py
```

Expected output directory:

`results/phase6/live_m3_1a3n_smoke_v1/`

The script deliberately fails if it cannot obtain valid descriptors, if any
identity check fails, or if M3 abstains. Do not weaken those checks to force a
PASS. This is a protein-assembly software integration test only. The 1A3N
hemoglobin chains are not a peptide ligand, and this result is not HERV-K
peptide-binding evidence.

After a successful smoke run, run the full suite:

```bash
.venv/bin/python -m pytest -q tests
```

The user's previous full-suite baseline was 536 passed; this patch should be
accepted only if that remains true.
