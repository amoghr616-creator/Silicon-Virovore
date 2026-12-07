# TargetSpec v2 — chain-specific residue mapping and atom completeness

## Purpose

TargetSpec v2 extends the installed v1 schema without removing the legacy
`residue_crosswalk`. It models each declared target-chain copy independently,
including polymer sequence IDs, optional author residue numbers, insertion
codes, label-chain IDs, and expected wild-type identity.

The structural ingestion layer separately audits actual heavy-atom coverage.
Sequence correspondence is not treated as proof that coordinates exist.

## Files in this patch

- `src/target_spec.py` — adds `ChainResidueCrosswalkEntry` and the optional
  `TargetSpec.chain_residue_crosswalk` field; updates validation and JSON
  round-tripping while preserving v1 compatibility.
- `src/target_structural_ingestion.py` — adds chain-specific mmCIF mapping
  derivation, per-residue atom audits, PDB crosswalk-based atom audits, and a
  strict M3 mutation-site completeness gate.
- `tests/test_target_spec_v2_chain_mapping.py` — schema, validation, and
  serialization tests.
- `tests/test_target_chain_atom_audit_v2.py` — synthetic mmCIF tests covering
  different chain coverage and author-number gaps.
- `tests/test_target_structural_ingestion.py` — extends the v1 tests with PDB
  completeness and M3 abstention tests.

## Schema shape

`chain_residue_crosswalk` is keyed first by author chain, then by 1-based
TargetSpec sequence position:

```python
chain_residue_crosswalk = {
    "A": {
        49: {
            "polymer_seq_id": 49,
            "author_residue_number": None,
            "insertion_code": "",
            "expected_wt_aa": "K",
            "label_chain_id": "A",
        }
    },
    "B": {
        49: {
            "polymer_seq_id": 49,
            "author_residue_number": 144,
            "insertion_code": "",
            "expected_wt_aa": "K",
            "label_chain_id": "B",
        }
    },
}
```

`polymer_seq_id` is a positive 1-based mmCIF polymer index. Author residue
numbers may be negative or zero and may be `None` when the mmCIF author field
is `?` or `.`. A missing author number is never filled from `pdb_seq_num`.
Each mapping must provide either a polymer sequence ID or an author residue
number, and its expected WT must match the TargetSpec sequence.

The old one-map-per-position `residue_crosswalk` remains supported. If both
schemas describe the same chain and position, their author residue, insertion
code, and WT must agree.

## Derive mappings from a local mmCIF

For a sequence-exact mmCIF chain, the helper creates a new immutable TargetSpec
with chain-specific polymer and author mappings:

```python
from pathlib import Path
from tests.fixtures.target_spec_fixtures import make_9sya_fixture
from src.target_structural_ingestion import (
    inspect_target_structure,
    with_derived_chain_residue_crosswalk,
)

root = Path.cwd()
spec = make_9sya_fixture(
    audit_json_path=root / "results/phase6/hervk_9sya_target_audit_v1/9sya_target_audit.json",
    crosswalk_csv_path=root / "results/phase6/hervk_9sya_target_audit_v1/9sya_residue_crosswalk.csv",
    structure_path=root / "prototype4/data/structures/hervk/9sya.cif",
)
spec_v2 = with_derived_chain_residue_crosswalk(spec)
inspection = inspect_target_structure(spec_v2)

print(inspection.status)
print("chain mappings:", inspection.chain_crosswalk_entries)
print("verified chain mappings:", inspection.verified_chain_crosswalk_entries)
for item in inspection.chain_residue_audits:
    if item.sequence_position_1based in {49, 50, 51, 138, 139, 140, 141}:
        print(
            item.chain_id,
            item.sequence_position_1based,
            item.expected_wt_aa,
            item.author_residue_number,
            item.coordinate_status,
            item.observed_atom_names,
            item.missing_heavy_atom_names,
        )
```

The derivation is intentionally conservative: it emits mappings only when a
declared target chain has a unique, complete polymer sequence that matches the
TargetSpec sequence position-for-position. For other structures, supply an
explicit chain-specific crosswalk after auditing the sequence correspondence.

## Coordinate status semantics

- `COMPLETE`: every expected standard heavy atom for the amino acid is present.
- `PARTIAL`: some heavy atoms are present, but one or more expected atoms are
  missing.
- `UNOBSERVED`: the polymer sequence row exists, but no heavy-atom coordinate
  records are present.
- `AMBIGUOUS`: chain mapping or residue component identity cannot be
  established uniquely.

`ChainResidueCoordinateAudit` reports the chain, TargetSpec sequence position,
polymer sequence ID, label chain, author residue number, insertion code,
observed component, observed atom inventory, expected atom inventory, missing
atoms, and status. Atom completeness uses canonical amino-acid heavy-atom
inventories; OXT is not required. MSE is handled as a methionine replacement
with selenium in place of sulfur. Unrecognized modified residues are marked
ambiguous rather than guessed.

For PDB files, atom audits are limited to positions with an explicit legacy or
chain-specific author crosswalk. Complete sequence-wide mapping derivation is
currently implemented for mmCIF.

## Safety of downstream feature extraction

`extract_target_mutation_features` now requires the mutation-site residue to
have `coordinate_status == "COMPLETE"` whenever a residue audit is available.
Otherwise it returns `M3_ABSTAIN_INCOMPLETE_TARGET_RESIDUE` before calculating
P6 descriptors. This prevents a partially modeled side chain from silently
entering structural mutation features. The Stage 1 receipt is still verified
independently and is not synthesized by this patch.

For a homomer with multiple author-mapped chain copies, call
`resolve_target_residue(..., chain_id="B")` or provide the candidate's
`author_chain`. An unspecified chain returns `AMBIGUOUS_CHAIN_MAPPING` when
more than one copy has author numbering. A polymer row with no author number
returns `AUTHOR_RESIDUE_UNAVAILABLE`; the code does not guess an author ID.

## Known limitations

1. TargetSpec still stores one target sequence shared by all `target_chains`.
   This v2 extension supports chain-specific coverage for identical-sequence
   copies (homomers), not heteromeric target assemblies with different subunit
   sequences. Those require a future per-subunit sequence schema.
2. Automatic sequence-wide crosswalk derivation requires an exact full-chain
   sequence match. Mature-chain fragments, unresolved tags, engineered
   sequence changes, and noncanonical residues require an explicit audited
   mapping or a future alignment/construct-provenance layer.
3. `COMPLETE` means all expected standard heavy-atom names are represented in
   the selected model with positive occupancy. It does not validate geometry,
   rotamer quality, B-factors, alternate-conformer consistency, or biological
   relevance of the structure.
4. A target-only structure such as 9SYA still cannot provide peptide-interface
   descriptors. This patch does not create peptide-binding evidence or change
   the meaning of M2/M3 predictions.

## Tests

The patch's relevant test command is:

```bash
.venv/bin/python -m pytest -q \
  tests/test_target_spec.py \
  tests/test_target_structural_ingestion.py \
  tests/test_target_spec_v2_chain_mapping.py \
  tests/test_target_chain_atom_audit_v2.py
```

The source-generation environment ran these 62 directly relevant tests successfully. A complete
project-wide test run must still be performed in the user's full repository
because this patch-generation workspace contains only the relevant source
bundle, not every project module.
