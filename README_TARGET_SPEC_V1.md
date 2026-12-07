# TargetSpec v1 — target-agnostic schema patch

## Included

- `src/target_spec.py`: standard-library-only dataclass and validator.
- `tests/fixtures/target_spec_fixtures.py`: target-specific fixture builders kept outside the core module.
- `tests/test_target_spec.py`: schema, validation, serialization, hash, and fixture tests.

## Schema invariants

- `target_id` is required and nonblank.
- `target_sequence` is normalized to uppercase, with whitespace removed, and restricted to the canonical 20-amino-acid alphabet.
- `target_chains` is nonempty; `partner_chains` may be empty; duplicates and overlap are rejected.
- `residue_crosswalk` maps a **1-based sequence index** to `(author_chain, author_resnum, insertion_code, expected_wt_aa)`.
- Crosswalk entries must map to a declared target chain, preserve integer author numbering/insertion codes, match the target sequence WT, and may not duplicate an author coordinate.
- `binding_region` is an inclusive, 1-based `(start, end)` interval.
- `structural_constraints` must be JSON-serializable.
- Structure path, SHA-256, and source method are all-or-none. Source method is one of `experimental`, `predicted`, `docked`, or `refined` when a structure is supplied. For a sequence-only target all three are `None`; this avoids falsely claiming a structural method when no structure exists.
- `verify_structure_file()` checks the actual local bytes against the declared SHA-256.
- `to_dict()` and `from_dict()` provide JSON-compatible serialization with full revalidation.

## Fixture use

### 1BJ1 VEGF-A fixture

`make_1bj1_fixture()` returns the deposited 102-residue VEGF-A polymer entity 3 sequence. It records author chain IDs: target chains `V`, `W`; antibody partner chains `H`, `L`, `J`, `K`. No residue crosswalk is invented. Supply an actual local structure path to attach a file hash and experimental source method.

### 9SYA target fixture

`make_9sya_fixture(...)` reads the actual outputs of `prototype4/audit_hervk_9sya_target.py`:

- `9sya_target_audit.json`
- `9sya_residue_crosswalk.csv`
- local `9sya.cif`

It uses the audited A-chain polymer sequence, checks that B has the same polymer sequence, records target chains A/B, and retains one representative (A-chain) author-coordinate crosswalk. It verifies that the structure hash matches the audit report. It does not place target-specific biology in `src/target_spec.py` and does not treat the homodimer partner chain as a peptide.

Example:

```python
from pathlib import Path
from tests.fixtures.target_spec_fixtures import make_9sya_fixture, make_1bj1_fixture

root = Path.cwd()
case_9sya = make_9sya_fixture(
    audit_json_path=root / "prototype4/results/phase6/hervk_9sya_target_audit_v1/9sya_target_audit.json",
    crosswalk_csv_path=root / "prototype4/results/phase6/hervk_9sya_target_audit_v1/9sya_residue_crosswalk.csv",
    structure_path=root / "prototype4/data/structures/hervk/9sya.cif",
)

case_1bj1 = make_1bj1_fixture(
    structure_path=root / "prototype4/data/structures/mmcif/1bj1.cif",
)
```

The 1BJ1 crosswalk remains empty until an actual local coordinate mapping is audited. The fixture records author chain inventory from RCSB; it is not a claim that all target residues have been mapped.

## Apply

Copy the included `src/target_spec.py`, `tests/test_target_spec.py`, and `tests/fixtures/` into the repository. No existing modules, frozen models, or benchmark artifacts need modification.

Run:

```bash
.venv/bin/python -m pytest -q tests/test_target_spec.py
```

Then run the full suite:

```bash
.venv/bin/python -m pytest -q tests
```

## Scientific boundary

TargetSpec validates a target description and structural provenance metadata. It does not extract structural features, establish a peptide-binding interface, validate affinity prediction, or demonstrate generalization to unseen targets. It is a schema layer, not a biological predictor.

## Sequence provenance

- 1BJ1 VEGF-A entity 3 sequence and chain inventory: RCSB PDB entry 1BJ1; corroborating deposited sequence listing at IBDC.
- 9SYA sequence/crosswalk: actual local output of the user's 9SYA mmCIF audit script; its file hash is checked at fixture construction.

The core module contains no target accession, protein name, residue number, or chain-specific constant. Target fixtures are isolated in `tests/fixtures/target_spec_fixtures.py`.
