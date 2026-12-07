from pathlib import Path
from collections import Counter
import importlib.util

import pandas as pd

from Bio.PDB import MMCIFParser
from prototype4.phase5_predictive_extensions import (
    DEFAULT_DB,
    extract_single_mutation_effects,
)

ROOT = Path("prototype4")
STRUCT = ROOT / "data/structures/mmcif"
NM_MAP = (
    ROOT / "results/phase5/v5h_schema_audit/"
    "normalized_v2_rebuild/nm_structure_residue_validation.csv"
)

train = extract_single_mutation_effects(DEFAULT_DB).copy()

required = {
    "complex_id", "if30_group", "chain", "position",
    "wt_aa", "mut_aa", "ddG_mutation_kcal_mol"
}

missing = required - set(train.columns)
if missing:
    raise RuntimeError(f"Training columns missing: {missing}")

train["pdb_id"] = (
    train["complex_id"].astype(str).str[:4].str.upper()
)

parser = MMCIFParser(QUIET=True, auth_chains=True)

print("\n========== P6 STRUCTURAL FEASIBILITY ==========")
print("Training records:", len(train))
print("Training complexes:", train["complex_id"].nunique())
print("IF30 groups:", train["if30_group"].nunique())
print("Distinct PDB IDs:", train["pdb_id"].nunique())

print("\nSTRUCTURAL LIBRARIES:")
for module in ["Bio", "freesasa", "Bio.PDB"]:
    try:
        available = importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        available = False
    print(f"  {module}: {'AVAILABLE' if available else 'NOT FOUND'}")

try:
    from Bio.PDB.SASA import ShrakeRupley
    print("  Bio.PDB.SASA.ShrakeRupley: AVAILABLE")
except Exception as exc:
    print("  ShrakeRupley: UNAVAILABLE:", repr(exc))

records = []
parse_cache = {}

for complex_id, group in train.groupby("complex_id"):
    parts = str(complex_id).split("_")
    pdb_id = parts[0].upper()

    if len(parts) < 3:
        records.append({
            "complex_id": complex_id,
            "pdb_id": pdb_id,
            "status": "UNPARSEABLE_COMPLEX_ID",
        })
        continue

    partner_a = parts[1]
    partner_b = parts[2]

    path_candidates = [
        STRUCT / f"{pdb_id.lower()}.cif",
        STRUCT / f"{pdb_id.upper()}.cif",
        STRUCT / f"{pdb_id.lower()}.mmcif",
        STRUCT / f"{pdb_id.upper()}.mmcif",
    ]

    structure_path = next(
        (p for p in path_candidates if p.exists()), None
    )

    if structure_path is None:
        records.append({
            "complex_id": complex_id,
            "pdb_id": pdb_id,
            "partner_a": partner_a,
            "partner_b": partner_b,
            "mutated_chains": "|".join(
                sorted(group["chain"].astype(str).unique())
            ),
            "status": "STRUCTURE_FILE_MISSING",
        })
        continue

    try:
        if pdb_id not in parse_cache:
            structure = parser.get_structure(
                pdb_id, str(structure_path)
            )
            model = structure[0]
            parse_cache[pdb_id] = {
                "chain_ids": {chain.id for chain in model},
                "structure_path": str(structure_path),
            }

        chain_ids = parse_cache[pdb_id]["chain_ids"]

        # The suffix encodes partner-chain groups.
        expected_chains = set(partner_a + partner_b)
        mutated_chains = set(
            group["chain"].astype(str).str.strip()
        )

        missing_expected = expected_chains - chain_ids
        missing_mutated = mutated_chains - chain_ids
        mutation_chain_outside_groups = (
            mutated_chains - expected_chains
        )

        if missing_mutated:
            status = "MUTATION_CHAIN_MISSING"
        elif missing_expected:
            status = "PARTNER_CHAIN_MISSING"
        elif mutation_chain_outside_groups:
            status = "MUTATION_CHAIN_OUTSIDE_PARTNER_GROUPS"
        else:
            status = "STRUCTURE_AND_CHAIN_IDS_PRESENT"

        records.append({
            "complex_id": complex_id,
            "pdb_id": pdb_id,
            "partner_a": partner_a,
            "partner_b": partner_b,
            "mutated_chains": "|".join(sorted(mutated_chains)),
            "structure_file": str(structure_path),
            "actual_chain_ids": "|".join(sorted(chain_ids)),
            "missing_expected_chains": "|".join(sorted(missing_expected)),
            "missing_mutated_chains": "|".join(sorted(missing_mutated)),
            "mutation_chains_outside_groups": "|".join(
                sorted(mutation_chain_outside_groups)
            ),
            "status": status,
        })

    except Exception as exc:
        records.append({
            "complex_id": complex_id,
            "pdb_id": pdb_id,
            "structure_file": str(structure_path),
            "status": "STRUCTURE_PARSE_ERROR",
            "error": repr(exc),
        })

result = pd.DataFrame(records)

print("\nTRAINING STRUCTURE COVERAGE:")
for status, count in result["status"].value_counts().items():
    print(f"  {status}: {count}")

print("\nCOMPLEX-LEVEL AUDIT:")
print(result.to_string(index=False))

if NM_MAP.exists():
    nm = pd.read_csv(NM_MAP, dtype=str, keep_default_na=False)
    nm_pdbs = sorted(nm["Protein"].str[:4].str.upper().unique())

    print("\nNM STRUCTURE COVERAGE:")
    for pdb in nm_pdbs:
        candidates = [
            STRUCT / f"{pdb.lower()}.cif",
            STRUCT / f"{pdb.upper()}.cif",
        ]
        exists = any(p.exists() for p in candidates)
        print(f"  {pdb}: {'AVAILABLE' if exists else 'MISSING'}")

print("\nFEATURE-DESIGN NOTES:")
print("  SASA: Bio.PDB Shrake-Rupley")
print("  Interface burial: isolated-partner SASA minus complex SASA")
print("  Partner distance: minimum opposing-partner heavy-atom distance")
print("  Packing: heavy-atom contacts within a defined cutoff")
print("  Polar contacts: N/O proximity proxy, not confirmed H-bonds")

print("\nREAD-ONLY AUDIT COMPLETE")
