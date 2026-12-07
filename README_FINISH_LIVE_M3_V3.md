# AmphiMize 1A3N Live M3 Smoke — v3

## What changed

The previous smoke runner passed the complete 141-residue hemoglobin alpha chain to the production candidate evaluator. The native evaluator correctly enforces the project's 21-amino-acid candidate length and rejected it.

This patch fixes the *test input*, not the evaluator: it extracts the 21-residue window from the selected target chain that ends at the independently verified Stage 1 site (author residue 141). It verifies that this exact window occurs once in the chain, maps the generated mutation at local position 21 back to author residue 141, and then uses the already verified Stage 1 receipt plus freshly extracted structure descriptors.

No sequence-length guard is weakened. No receipt is synthesized. The evidence remains explicitly TEST_ONLY 1A3N hemoglobin assembly-interface evidence, not peptide-ligand or HERV-K evidence.

## Apply

From the repository root:

```bash
unzip -o ~/Downloads/AmphiMize_finish_live_m3_patch_v3.zip -d .
```

## Run

```bash
.venv/bin/python scripts/run_live_m3_1a3n_smoke.py
```

The runner must report `M3_PASS`, a Stage 1 receipt `PASS`, and successful wrong-WT / wrong-partition negative controls. If any check fails, retain the error and do not bypass the gate.

Then run:

```bash
.venv/bin/python -m pytest -q tests
```

Expected interpretation: a generated 21-aa candidate context (a 21-residue window from the hemoglobin target chain) passed through Stage 1 receipt verification, structure descriptor extraction, and the live M3 adapter. This verifies software integration and protein-assembly interface handling only. It does not demonstrate peptide binding, inhibition, or HERV-K-specific activity.
