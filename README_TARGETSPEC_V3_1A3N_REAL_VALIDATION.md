# TargetSpec v3: real heteromeric-structure + Stage 1 validation (1A3N)

## Purpose

This add-on validates the already-installed TargetSpec v3 implementation against the public RCSB PDB entry **1A3N (deoxy human hemoglobin)**. It exercises:

1. independent alpha- and beta-subunit sequence definitions;
2. two coordinate copies per distinct subunit sequence;
3. sequence matching using mmCIF polymer-scheme records;
4. author-chain versus label-asym-chain identity preservation;
5. chain-specific coordinate mapping and residue resolution;
6. real coordinate contact selection across a declared two-group partition;
7. the production Stage 1 structural-receipt verifier, including a deliberately tampered WT-identity negative control.

This does **not** change `src/target_spec.py`, `src/target_structural_ingestion.py`, the Stage 1 gate, M2/M3 model definitions, or any frozen benchmark data. It adds an executable validation harness and tests only.

## Reference structure

RCSB lists 1A3N as deoxy human hemoglobin, determined by X-ray diffraction at 1.80 Å. Its biological assembly is a heterotetramer with A2B2 stoichiometry. The alpha subunit is represented by author chains A and C (141 residues each); the beta subunit is represented by author chains B and D (146 residues each). RCSB's coordinate display distinguishes label-asym IDs E/F/G/H from author chain IDs A/B/C/D; the harness records both identifiers independently.

Official entry: <https://www.rcsb.org/structure/1A3N>
Official mmCIF download: <https://files.rcsb.org/download/1A3N.cif>

## Important interpretation boundary

The full TargetSpec describes all four globin chains as two distinct subunits with two copies each. To exercise Stage 1's target/partner chain partition, the harness separately declares chains A/B as the selected alpha-beta heterodimer and chains C/D as the other alpha-beta half of the tetramer. This is a **protein assembly interface smoke test**. Chains C/D are not a peptide ligand. Passing this harness does not establish peptide binding, candidate efficacy, or M3 prediction performance.

## Installation

Run from the repository root on the machine where the complete Silicon-Virovore checkout and `.venv` are available:

```bash
unzip -o ~/Downloads/targetspec_v3_1a3n_validation_patch.zip \
  -d "$HOME/Desktop/Silicon-Virovore"

shasum -a 256 -c TARGETSPEC_V3_1A3N_VALIDATION_SHA256.txt
```

The checksum manifest deliberately has a unique filename so it does not overwrite the TargetSpec v3 patch's existing `PATCH_SHA256.txt`.

## Run the fixture-level tests

```bash
.venv/bin/python -m pytest -q tests/test_targetspec_v3_1a3n_harness.py
```

These tests use a compact synthetic four-chain mmCIF to exercise the harness logic and negative controls. They are not a substitute for the real-structure run below.

## Run against the real 1A3N experimental coordinates

```bash
.venv/bin/python scripts/validate_targetspec_v3_1a3n.py --download
```

The script downloads the official mmCIF only if the default local file is absent. Default paths:

- Structure: `prototype4/data/structures/heteromeric/1a3n.cif`
- JSON report: `results/phase6/real_heteromer_1a3n_targetspec_v3/1a3n_targetspec_v3_stage1_validation.json`
- Report checksum: `results/phase6/real_heteromer_1a3n_targetspec_v3/1a3n_targetspec_v3_stage1_validation.sha256.txt`

To use an already downloaded mmCIF:

```bash
.venv/bin/python scripts/validate_targetspec_v3_1a3n.py \
  --structure prototype4/data/structures/heteromeric/1a3n.cif
```

The script checks the PDB entry ID, the four expected author chains, identical copy sequences (A=C and B=D), distinct alpha/beta sequences, and the expected polymer lengths. It then executes full-assembly inspection, Stage 1 partition inspection, chain-required mutation resolution, and receipt verification. A changed WT value must fail the negative control.

## Expected result on the real structure

Successful execution ends with:

```text
[PASS] TargetSpec v3 real heteromer ingestion + Stage 1 receipt validation
```

The JSON report should show:

- alpha A/C and beta B/D sequences match within their copy pairs;
- alpha and beta sequences differ;
- full-assembly and Stage 1 partition inspections both return `STRUCTURE_VALIDATION_CHAIN_CROSSWALK_PASS`;
- subunit-aware mutation resolution requires an explicit author chain;
- the valid Stage 1 receipt returns `PASS`;
- the tampered WT-identity negative control is rejected;
- author-chain to label-asym mappings are preserved separately.

The script intentionally chooses a complete target residue with a measured heavy-atom contact to the declared partner group. It does not make a mutation proposal and does not invoke an M2/M3 model prediction.

## Full repository tests

After the harness-specific test passes, run the full local suite:

```bash
.venv/bin/python -m pytest -q tests
```

The patch adds three harness tests. The prior user-reported full-suite baseline was 532 tests; if no other tests or files have changed, 535 passing tests is expected.

## Scope and limitations

- The real 1A3N coordinate download and full integration run must execute on the user's machine. The build environment used to prepare this patch could not resolve external DNS, so no claim is made that the real coordinate file has already passed the harness here.
- The harness validates an existing experimental structure and Stage 1 identity/partition path; it is not a peptide-bound complex.
- The Stage 1 test receipt is explicitly marked as a test-only smoke identity, not a production candidate receipt.
- No source, model weights, frozen data, prior audit outputs, or production pipeline settings are modified.
