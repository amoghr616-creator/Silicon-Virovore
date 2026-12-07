# TargetSpec → Structural Ingestion → Stage 1 Bridge v1

## Purpose

`src/target_structural_ingestion.py` connects the target-agnostic `TargetSpec`
contract to the existing structural parser/feature extractor and existing
Stage 1 receipt verifier. It does not modify TargetSpec, the Stage 1 gate,
P6.2 model definitions, or frozen Grand Protocol artifacts.

## Public functions

- `inspect_target_structure(spec)` verifies the structure file hash, parses
  the first model using the established P6 structural parser, checks declared
  target/partner chains, and validates every explicitly supplied author-residue
  crosswalk entry against its expected WT amino acid.
- `resolve_target_residue(spec, sequence_position_1based, expected_wt_aa=None)`
  resolves a 1-based TargetSpec sequence coordinate through the declared
  crosswalk and rechecks the actual author coordinate.
- `verify_target_mutation_receipt(...)` checks that a supplied Stage 1
  candidate identity matches the TargetSpec and then invokes the existing
  `src.p4_integrated_gate.verify_structural_validation_receipt` public API.
- `extract_target_mutation_features(...)` requires a verified Stage 1 receipt
  before calling the existing `calculate_structural_features` function. It
  returns the existing P6 structural descriptor schema and a canonical hash.

## Important evidence boundaries

1. A TargetSpec with no structure returns `SEQUENCE_ONLY`.
2. A target-only structure can pass structure/chain/crosswalk inspection but
   cannot produce peptide-interface M3 descriptors without declared partner
   chains. For example, a homodimer reference with both subunits declared as
   target chains and no peptide partner returns `M3_ABSTAIN_NO_PARTNER_CHAINS`.
3. A TargetSpec with target and partner chains but no residue crosswalk reports
   `STRUCTURE_CHAINS_PASS_MAPPING_PENDING`; no automatic alignment is invented.
4. The adapter never manufactures a Stage 1 receipt. It requires the original
   receipt and its matching candidate identity record, including the upstream
   mutation-record `raw_id`. It does not substitute a new arbitrary ID.
5. The supplied candidate record must match structure path/hash, target and
   partner chain lists, author chain, author residue number, insertion code,
   and WT identity from TargetSpec.
6. The receipt must pass the existing Stage 1 gate before structural feature
   extraction occurs.
7. All seven P6.2 M3 structural inputs must be present, numeric, and finite.
   Missing polar-N/O distance causes M3 abstention rather than imputation.
8. `inspect_target_structure` verifies only explicitly declared crosswalk
   entries. `crosswalk_coverage` is the verified entry count divided by target
   sequence length. A partial crosswalk remains partial; the module does not
   infer missing coordinates.
9. These functions establish structural identity and descriptor provenance.
   They do not establish peptide binding, affinity, inhibition, or biological
   activity.

## Target examples

- 9SYA: the audited homodimer is a target reference. With both chains declared
  as target chains and no partner chain, it is not a peptide-bound complex and
  correctly abstains from peptide-interface M3 descriptor generation.
- 1BJ1: its TargetSpec fixture declares VEGF chains as target and antibody
  chains as partners. Its current fixture has an empty residue crosswalk, so
  chain inspection can pass but mutation-specific feature extraction remains
  blocked until a real coordinate crosswalk is supplied.
- Sequence-only TargetSpec: accepted as a sequence reference and reports
  structural abstention.

## Files in this patch

- `src/target_structural_ingestion.py` (new)
- `tests/test_target_structural_ingestion.py` (new)

Existing dependencies expected in the destination repository:

- `src/target_spec.py`
- `src/p4_integrated_gate.py`
- `prototype4/extract_p6_structural_features_v3.py`

The adapter imports the last two lazily, so importing the TargetSpec module
remains dependency-free.

## Test cases

The focused tests use a deterministic synthetic two-chain complex. They test
structure hash verification, chain existence, crosswalk/WT checks, Stage 1
receipt verification, invalid/missing receipt abstention, target-only
structure behavior, and actual P6 feature-extractor invocation. Synthetic
coordinates are software fixtures only and are not biological evidence.

## Sequence reconciliation

For mmCIF files, the adapter independently reads the polymer sequence scheme
and compares each declared target author chain's full polymer sequence with
`TargetSpec.target_sequence`. A mismatch causes `STRUCTURE_MAPPING_FAIL`.
If a full sequence cannot be read unambiguously, that chain is reported as
sequence-unresolved; explicit crosswalk entries are still checked individually.
For PDB files, complete polymer-sequence records are not assumed to be
available, so the adapter reports full sequence comparison as unresolved and
relies on the explicit residue crosswalk for position-level verification.

## Example in the user's repository

```python
from pathlib import Path
from tests.fixtures.target_spec_fixtures import make_9sya_fixture, make_1bj1_fixture
from src.target_structural_ingestion import inspect_target_structure

root = Path.cwd()

# The 9SYA audit script writes these files under results/phase6/...
spec_9sya = make_9sya_fixture(
    audit_json_path=root / "results/phase6/hervk_9sya_target_audit_v1/9sya_target_audit.json",
    crosswalk_csv_path=root / "results/phase6/hervk_9sya_target_audit_v1/9sya_residue_crosswalk.csv",
    structure_path=root / "prototype4/data/structures/hervk/9sya.cif",
)
print(inspect_target_structure(spec_9sya).to_dict())

# Supply the actual local 1BJ1 coordinate path. The fixture deliberately
# starts with an empty residue crosswalk; mutation-specific extraction stays
# pending until a real coordinate mapping has been audited.
spec_1bj1 = make_1bj1_fixture(
    structure_path=root / "prototype4/data/structures/1bj1.pdb"
)
print(inspect_target_structure(spec_1bj1).to_dict())
```

A successful `inspect_target_structure` result is not a Stage 1 receipt PASS.
For mutation-specific interface extraction, supply the already-created Stage 1
receipt and its exact candidate identity record to
`extract_target_mutation_features`.
