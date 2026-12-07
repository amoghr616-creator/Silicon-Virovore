# Silicon Virovore — Phase 5 V5 External Verification

## Purpose

V5 is a **verification layer** around the existing frozen V4 models. It does not change P1–P4, the V4 candidate-generation objective, or the V4 feature set. It is designed to test whether the current P5-A peptide-affinity model transports to an external peptide-affinity dataset and to preserve prospective HERV-K prediction provenance.

V5 does **not** claim that HERV-K Env binding, neutralization, or biological activity has been demonstrated.

## What is implemented

### P5-V5A — ProPepBA external peptide-affinity test

- Uses the existing V4 P5-A feature set: native sequence score plus four frozen peptide descriptors.
- Fits/tunes the V4 wrapper using PEPBI training data only. ProPepBA labels are not used for feature selection or hyperparameter tuning.
- Requires the complete PEPBI reference export (at least 250 records) for overlap and target-homology auditing, in addition to the smaller PEPBI training file used by V4.
- Excludes records using a conservative, record-level, multi-key overlap rule: shared PDB identifier, DOI, PMID, or exact peptide sequence. The counts are non-mutually-exclusive. The original ProPepBA file is never edited; every exclusion is retained in an audit ledger. The code does not assume exactly 329 records will be removed.
- Restricts to standard 20-amino-acid peptide sequences, 9–21 residues, because that is the V4 training population. It requires a usable full target-protein sequence and a reported ProPepBA ΔG value.
- Clusters target sequences with MMseqs2 at the declared identity/coverage thresholds. Target clusters overlapping the PEPBI reference are excluded from the strict test set. These are operational homology clusters, not automatically formal protein families.
- Reports pooled MAE, macro-target-cluster MAE, worst-cluster MAE, group bootstrap comparisons versus the P3 sequence-only wrapper and the training-mean baseline, and assay-stratified results.
- Clearly labels the result as a **cross-target transport test of a target-agnostic peptide score**. V4 does not encode the target protein sequence, so this is not a target-conditioned binding-affinity predictor.
- Reports PEPBI/ProPepBA endpoint and assay heterogeneity. ProPepBA ΔG is calculated from Kd and temperature where available, while PEPBI training values come from ITC thermodynamic data. No Kd-to-ΔG fallback conversion is performed by V5.
- Uses a SHA-256 dataset claim to enforce a single evaluation attempt for the exact external CSV in the ordinary local workflow. A failed run remains claimed. This is an operational guard, not a mathematically immutable control; protect backups and the repository.

### P5-V5H — mutation endpoint separation and independent-source gate

ProPepBA's published ΔΔG is defined for a **peptide-side mutation** (mutant peptide ΔG minus wild-type peptide ΔG). The existing P5-H classifier was trained on **protein-side interface mutations** from SKEMPI. V5 therefore inventories ProPepBA's mutation annotations but refuses to report them as validation of the SKEMPI protein-interface classifier.

V5 identifies the independent NM single-mutation dataset described in DOI `10.1021/ct401022c` as a possible protein-side transfer cohort (reported 242 single mutations across nine complexes). The included `mutation-schema` command only audits headers and schema. It deliberately does not score the model or export outcome values. A human must verify mutation notation, residue/chain numbering, endpoint definition, structure mapping, and compatibility with the frozen 14-feature representation before a one-pass model evaluation is implemented. **No external P5-H score is claimed by this release.**

### P5-V5C — regression uncertainty audit

- Uses group-held-out PEPBI residuals and group-maximum standardized residuals to construct finite-sample interval multipliers.
- Reports empirical ProPepBA coverage, interval width, interval score, cluster-level uncertainty/error association, and risk–coverage summaries.
- Returns unbounded intervals where the finite-sample order statistic is not estimable (for example, 95% coverage with only ten independent calibration groups).
- Does not use classification ECE for a continuous regression interval task.
- Makes no distribution-free out-of-domain coverage guarantee: PEPBI binding groups and ProPepBA target clusters are not established as exchangeable.

### P5-V5E — prospective prediction registry

- Records candidate sequence, prediction score, model version, source CSV hash, target-structure file hash, model-source hash, optional native-backend hash, timestamp, target site, and a SHA-256 hash chain.
- Rejects input columns that appear to contain assay or measured-activity data.
- Does not include wet-lab assay columns. Future supervised assay results must be maintained separately and linked only after independent verification.
- The hash chain is **tamper-evident**, not literally immutable. Keep read-only backups and versioned copies.

## What remains scientifically unestablished

1. **Independent affinity generalization:** not established until the real ProPepBA data are run once and the external results are reported. A lower score, failure to beat baselines, or broad uncertainty is a valid result and must not trigger retuning on this test set.
2. **Independent protein-interface hotspot transfer:** not established by ProPepBA. NM is only a candidate source in this release; no model score is calculated until schema and feature compatibility are verified.
3. **HERV-K candidate experimental activity:** not established and cannot be established by a software-only change. No binding, neutralization, or biological activity should be claimed without independent supervised experimental evidence.

## Required inputs

Place the following under `prototype4/data/external/` (or pass explicit paths):

1. `propepba_canonical.csv` — canonical ProPepBA export. Do not merge its separate modified-peptide export into this file. Include the full target `Protein Sequence` field and the reported `ΔG (kcal/mol)` field.
2. `PEPBI.xlsx` — the complete PEPBI reference export (expected roughly 329 records), used for record overlap and target homology exclusion. The 46-row V4 training CSV alone is not sufficient as the complete reference.
3. The existing V4 PEPBI training file referenced by `prototype4/phase5_predictive_extensions.py` (normally `prototype4/data/pepbi_target_context_external_validation.csv`).
4. `mmseqs` (MMseqs2) installed and available on `PATH`.

Core Python packages are already expected by the project (`numpy`, `pandas`, `scipy`, `scikit-learn`). Excel support may require:

```bash
python3 -m pip install openpyxl xlrd
```

Use the repository's active virtual environment when installing packages and running commands.

## Installation

From the repository root:

```bash
bash ~/Downloads/phase5_v5_upgrade.sh
```

The installer backs up an existing V5 module, installs `prototype4/phase5_v5_external.py`, compiles it, and runs its self-test. It does not modify the V4 modules.

## Run sequence

First verify local dependencies and the module:

```bash
python3 -m prototype4.phase5_v5_external self-test
mmseqs version
```

Run a label-blind preflight. This writes the overlap ledger, target-cluster audit, and label-blind cohort manifest, but does not publish affinity outcomes or model metrics:

```bash
python3 -m prototype4.phase5_v5_external preflight \
  --propepba prototype4/data/external/propepba_canonical.csv \
  --pepbi-reference prototype4/data/external/PEPBI.xlsx \
  --pepbi-train prototype4/data/pepbi_target_context_external_validation.csv \
  --out prototype4/results/phase5/v5_external
```

Inspect at least:

- `p5_v5_preflight_summary.json`
- `propepba_overlap_exclusion_ledger.csv`
- `propepba_strict_external_test_cohort_manifest.csv`
- `target_clustering/`

Only after the preflight is accepted, run the one-shot external evaluation **once**:

```bash
python3 -m prototype4.phase5_v5_external run \
  --propepba prototype4/data/external/propepba_canonical.csv \
  --pepbi-reference prototype4/data/external/PEPBI.xlsx \
  --pepbi-train prototype4/data/pepbi_target_context_external_validation.csv \
  --out prototype4/results/phase5/v5_external \
  --bootstrap-members 100 \
  --seed 20261110
```

Do not run it again against the same ProPepBA source file, including under another output directory. If execution fails after the single-pass dataset claim, preserve the logs and diagnose the failure without reopening the external labels. Use a genuinely new dataset/version only under a separately pre-registered protocol.

## P5-H independent mutation-source schema gate

After obtaining the independent NM single-mutation source from its associated paper/data repository, run the schema-only check (for `.xls`, install `xlrd` if needed):

```bash
python3 -m prototype4.phase5_v5_external mutation-schema \
  --input prototype4/data/external/NM_single.xls \
  --out prototype4/results/phase5/v5h_schema_audit
```

This produces `p5_v5h_independent_mutation_source_schema.json`. It does not train or evaluate a model. Do not describe this as hotspot validation.

## P5-E prospective registry example

The input CSV should contain only candidate sequences and computational prediction columns, such as `Sequence` and `Overall Score`. Do not include assay measurements:

```bash
python3 -m prototype4.phase5_v5_external registry \
  --input prototype4/results/phase5/frozen_candidate_predictions.csv \
  --model-version P5-V4-frozen \
  --prediction-run-id p5v5_20261110_initial \
  --target-structure 9SYA.cif \
  --target-structure-id 9SYA \
  --model-source prototype4/phase5_v4.py
```

Audit the ledger:

```bash
python3 -m prototype4.phase5_v5_external registry-audit
```

## Important interpretation rules

- PEPBI and SKEMPI V4/V5 development results remain exploratory because those datasets were repeatedly used during model development.
- ProPepBA external results are retrospective database validation, not prospective candidate validation and not HERV-K-specific experimental activity.
- The peptide-only V4 architecture does not explicitly encode the target protein sequence.
- NM schema audit is not a model evaluation.
- A cryptographic hash detects changes; it does not prevent deletion or guarantee immutability.
- No experimental binding, neutralization, therapeutic efficacy, or biological activity is established by this release.
