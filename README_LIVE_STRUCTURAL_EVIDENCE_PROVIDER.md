# AmphiMize live structural evidence provider hook v1

## Purpose
Adds an explicit candidate-scoped provider hook to `generate_candidates()`.
The generator does not create Stage 1 receipts or invent structural descriptors.
A provider must return an already-existing Stage 1 receipt, exact candidate identity,
and validated structural descriptors, or return `None` when no valid evidence is available.

## API

```python
def evidence_provider(*, candidate, context, run_id, generation, parent_candidate_id):
    # Return None unless a matching Stage 1 receipt and descriptors already exist.
    return {
        "candidate_identity": {...},
        "structural_receipt": {...},
        "structural_features": {...},
        "provenance": {"provider": "..."},  # optional
    }

candidates = generate_candidates(
    ..., live_m2m3_adapter=adapter,
    live_structural_evidence_provider=evidence_provider,
)
```

Every non-None packet must bind candidate ID, parent ID, parent/child sequence hashes,
mutation position, target ID, structure SHA-256, receipt raw ID, and PDB ID. The actual
Stage 1 receipt verifier and M3 adapter still perform their existing independent checks.
A mismatch raises an explicit error and stops candidate generation; it is not converted
into a PASS. Returning `None` preserves the existing M3 abstention behavior.

This hook does not itself establish HERV-K peptide binding. A 1A3N assembly receipt is
not peptide-ligand evidence, and 9SYA has no bound peptide. Use a target-compatible
peptide-bound complex plus independent binding measurements for HERV-K-specific claims.
