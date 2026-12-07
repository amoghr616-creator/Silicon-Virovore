# TargetSpec v3 — heteromeric target support

## Summary

TargetSpec v3 adds first-class support for targets composed of multiple non-identical protein subunits. Each subunit has its own canonical amino-acid sequence, deterministic sequence SHA-256, stable subunit ID, and one or more author-chain copies. Structural mappings remain chain-specific.

The extension is additive. Existing v1/v2 TargetSpec dictionaries and constructor calls continue to use the legacy single `target_sequence` contract.

## Schema

New public type:

```python
from src.target_spec import TargetSpec, TargetSubunitSpec
```

`TargetSubunitSpec` fields:

- `subunit_id`: stable, nonblank logical subunit identifier.
- `sequence`: whitespace-normalized canonical AA20 sequence.
- `chain_ids`: one or more author-chain IDs representing identical copies of this sequence.
- `sequence_sha256`: computed automatically; a supplied value is validated against the normalized sequence.

For a heteromer, omit the old global `target_sequence` field (or pass `None`). `target_chains` may be omitted and is inferred from the subunit chain partition. When provided, it must exactly equal the disjoint union of all `chain_ids`.

Example:

```python
from pathlib import Path
from src.target_spec import TargetSpec, TargetSubunitSpec, sha256_file

structure = Path("data/complex.cif")

spec = TargetSpec(
    target_id="HETEROMERIC_COMPLEX_001",
    target_subunits=(
        TargetSubunitSpec(
            subunit_id="receptor_alpha",
            sequence="ACDEFGHIK",
            chain_ids=("A", "C"),  # two identical alpha copies
        ),
        TargetSubunitSpec(
            subunit_id="receptor_beta",
            sequence="MNPQRSTVWY",
            chain_ids=("B",),
        ),
    ),
    target_chains=("A", "B", "C"),
    partner_chains=("D",),
    structure_path=structure,
    structure_sha256=sha256_file(structure),
    structure_source_method="experimental",
    binding_regions={
        "receptor_alpha": (2, 7),
        "receptor_beta": (3, 8),
    },
)
```

`target_sequence` is deliberately `None` for a genuinely heteromeric assembly. For v3 assemblies whose subunits all share the same sequence, the property is populated with that common sequence to retain the v2 convenience behavior.

## Mapping and indexing rules

`chain_residue_crosswalk` remains keyed by author chain ID. Sequence-position keys are 1-based within the sequence of the subunit assigned to that chain:

```python
chain_residue_crosswalk = {
    "A": {
        1: {
            "polymer_seq_id": 1,
            "author_residue_number": 17,
            "insertion_code": "",
            "expected_wt_aa": "A",
            "label_chain_id": "X",
        },
    },
    "B": {
        1: {
            "polymer_seq_id": 1,
            "author_residue_number": 42,
            "insertion_code": "",
            "expected_wt_aa": "M",
            "label_chain_id": "Y",
        },
    },
}
```

The wild-type letter is checked against the sequence assigned to that chain, not against a concatenated or global sequence. A legacy, global `residue_crosswalk` is rejected for heteromers; use `chain_residue_crosswalk` instead.

For mmCIF, `derive_chain_residue_crosswalk()` compares each author chain against its own subunit sequence and only derives a mapping for exact, position-preserving matches. `author_residue_number=None` stays `None`; no fallback to `pdb_seq_num` is performed. `inspect_target_structure()` audits sequence correspondence and atom completeness separately for each chain copy and includes the subunit ID in each residue audit.

For PDB files, full polymer sequence reconciliation remains unresolved unless authoritative sequence data are provided by another supported path. Explicit author crosswalks are still checked against observed residues.

## Binding regions

- Existing `binding_region=(start, end)` remains supported for legacy single-sequence specs and v3 homomeric assemblies with one shared sequence.
- Heteromers use `binding_regions={subunit_id: (start, end)}`. Each interval is inclusive and 1-based within that subunit's sequence.

## Mutation resolution and Stage 1

For heteromers, `resolve_target_residue()` requires `chain_id` because position 1 in different subunits refers to different residues. The successful `TargetResidueResolution` includes both `author_chain` and `subunit_id`.

`verify_target_mutation_receipt()` uses the candidate's `author_chain`, resolves the requested position against the assigned subunit, and compares the candidate identity/receipt to the exact mapped WT and structure provenance. A WT value taken from another subunit is rejected. No Stage 1 receipt is synthesized by TargetSpec.

M3 interface features remain gated by the existing receipt verifier, valid target/partner chain partition, and complete mutation-site coordinates. Heteromer support does not imply peptide-binding evidence or make a target-only structure interface-eligible.

## Compatibility

- Old v1/v2 `TargetSpec(...)` constructor calls are unchanged.
- `TargetSpec.from_dict()` accepts legacy dictionaries without a `schema_version` and reconstructs v1/v2 fields.
- `TargetSpec.to_dict()` emits `schema_version: 3`; old single-sequence fields are retained, and v3 subunits plus their sequence hashes are serialized.
- `target_sequence` remains populated for legacy specs and sequence-identical subunit assemblies; it is `None` for heteromers.

## Installation

From the repository root:

```bash
cp src/target_spec.py /tmp/target_spec_v2.py
cp src/target_structural_ingestion.py /tmp/target_structural_ingestion_v2.py
unzip -o ~/Downloads/target_spec_v3_patch.zip -d "$PWD"
shasum -a 256 -c PATCH_SHA256.txt
```

Run focused compatibility and v3 tests:

```bash
.venv/bin/python -m pytest -q \
  tests/test_target_spec.py \
  tests/test_target_structural_ingestion.py \
  tests/test_target_spec_v2_chain_mapping.py \
  tests/test_target_chain_atom_audit_v2.py \
  tests/test_target_spec_v3_heteromer.py \
  tests/test_target_structural_ingestion_v3_heteromer.py
```

The patch's focused test run completed with **87 passed**. Then run the complete repository suite:

```bash
.venv/bin/python -m pytest -q tests
```

The previous user-reported full-suite baseline was 507 tests; this patch adds 25 tests, so 532 passing tests is the expected count if the rest of the repository is unchanged.

## Scope boundaries

This v3 schema supports multiple distinct subunit sequences and repeated identical chain copies. It does not automatically align engineered variants, splice isoforms, or unmatched chain fragments to a subunit sequence. Non-exact or ambiguous chain mappings remain unresolved and must not be silently coerced. Partner chains remain a separate, disjoint role from target subunits.
