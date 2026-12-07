# Persist the verified 1A3N Stage 1 test receipt

This patch changes only `scripts/validate_targetspec_v3_1a3n.py`. The existing harness already constructs a test-only receipt and verifies it with the Stage 1 verifier, but it previously discarded the payload after writing only its SHA256 summary.

The updated harness writes a separate sidecar pair:

- `results/phase6/real_heteromer_1a3n_targetspec_v3/1a3n_stage1_evidence_bundle_TEST_ONLY.json`
- `results/phase6/real_heteromer_1a3n_targetspec_v3/1a3n_stage1_evidence_bundle_TEST_ONLY.sha256.txt`

The bundle contains the exact candidate identity, receipt payload, and successful Stage 1 verification result produced during the run. It is explicitly marked test-only and not peptide-binding evidence. The existing validation report and its original schema are left unchanged.

## Apply and run

From the repository root:

```bash
mkdir -p /tmp/amphimize-1a3n-script-backup
cp scripts/validate_targetspec_v3_1a3n.py /tmp/amphimize-1a3n-script-backup/
unzip -o ~/Downloads/AmphiMize_1a3n_stage1_receipt_persistence_patch.zip -d .
.venv/bin/python scripts/validate_targetspec_v3_1a3n.py --structure prototype4/data/structures/heteromeric/1a3n.cif
```

Confirm the sidecar exists:

```bash
ls -l results/phase6/real_heteromer_1a3n_targetspec_v3/*evidence_bundle*
```

Do not treat the test-only hemoglobin assembly partition as a peptide ligand, HERV-K complex, or biological binding validation. This patch only preserves the already-verified Stage 1 receipt payload for downstream software integration testing.
