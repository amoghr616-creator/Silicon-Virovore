from pathlib import Path
from copy import deepcopy
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd
import Bio

from Bio.PDB import MMCIFParser
from Bio.PDB.SASA import ShrakeRupley
from scipy.spatial.distance import cdist

from prototype4.phase5_predictive_extensions import (
    DEFAULT_DB,
    extract_single_mutation_effects,
)

ROOT = Path("prototype4")
STRUCT = ROOT / "data/structures/mmcif"
OUT = ROOT / "results/phase6/structural_feature_v2"

if OUT.exists() and any(OUT.iterdir()):
    raise RuntimeError(
        f"Output already exists: {OUT}. "
        "Use a fresh versioned directory; do not overwrite."
    )
OUT.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT / "p6_training_structural_features.csv"
OUT_JSON = OUT / "p6_structural_feature_manifest.json"

SASA_PROBE = 1.4
SASA_POINTS = 200
CONTACT_CUTOFFS = (4.0, 5.0)
POLAR_CUTOFF = 3.5

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}

# Maximum solvent-accessible areas (A^2), Tien-style normalization.
MAX_ASA = {
    "A": 121, "R": 265, "N": 187, "D": 187, "C": 148,
    "Q": 214, "E": 214, "G": 97, "H": 216, "I": 195,
    "L": 191, "K": 230, "M": 203, "F": 228, "P": 154,
    "S": 143, "T": 163, "W": 264, "Y": 255, "V": 165,
}

parser = MMCIFParser(QUIET=True, auth_chains=True)
shrake_rupley = ShrakeRupley(
    probe_radius=SASA_PROBE,
    n_points=SASA_POINTS,
)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def parse_complex_id(complex_id):
    parts = str(complex_id).split("_")
    if len(parts) != 3:
        raise ValueError(
            f"Unexpected complex identifier: {complex_id}"
        )

    pdb_id, side_a, side_b = parts
    chains_a = set(side_a)
    chains_b = set(side_b)

    if not chains_a or not chains_b:
        raise ValueError(f"Empty partner chain group: {complex_id}")

    if chains_a & chains_b:
        raise ValueError(
            f"Partner chain groups overlap: {complex_id}"
        )

    return pdb_id.upper(), chains_a, chains_b

def atom_element(atom):
    return str(
        getattr(atom, "element", "") or atom.get_name()[0]
    ).strip().upper()

def is_heavy(atom):
    return atom_element(atom) not in {"H", "D"}

def filtered_model(model, keep_chains):
    """Copy a model, retaining protein residues and heavy atoms only."""
    result = deepcopy(model)

    for chain in list(result):
        if chain.id not in keep_chains:
            result.detach_child(chain.id)
            continue

        for residue in list(chain):
            if residue.resname.upper() not in AA3_TO_1:
                chain.detach_child(residue.id)
                continue

            for atom in list(residue):
                if not is_heavy(atom):
                    residue.detach_child(atom.id)

    return result

def sasa_map(model, keep_chains):
    copied = filtered_model(model, keep_chains)

    shrake_rupley.compute(copied, level="R")

    result = {}
    for chain in copied:
        for residue in chain:
            result[(chain.id, residue.id)] = float(residue.sasa)

    return result

def residue_atoms(model, chain_id, residue):
    if chain_id not in model:
        return []

    target = model[chain_id][residue.id]
    return [atom for atom in target if is_heavy(atom)]

def collect_group_atoms(model, chain_ids):
    coords = []
    elements = []
    residue_keys = []

    for chain_id in sorted(chain_ids):
        if chain_id not in model:
            continue

        for residue in model[chain_id]:
            if residue.resname.upper() not in AA3_TO_1:
                continue

            for atom in residue:
                if not is_heavy(atom):
                    continue

                coords.append(atom.coord)
                elements.append(atom_element(atom))
                residue_keys.append(
                    (chain_id, residue.id[1], residue.id[2])
                )

    if not coords:
        return (
            np.empty((0, 3)),
            np.array([], dtype=str),
            [],
        )

    return np.asarray(coords), np.asarray(elements), residue_keys

def prepare_complex(complex_id):
    pdb_id, side_a, side_b = parse_complex_id(complex_id)

    path = STRUCT / f"{pdb_id.lower()}.cif"
    if not path.exists():
        raise FileNotFoundError(path)

    structure = parser.get_structure(pdb_id, str(path))
    model = structure[0]

    actual_chains = {chain.id for chain in model}
    expected = side_a | side_b
    missing = expected - actual_chains

    if missing:
        raise ValueError(
            f"{complex_id}: missing partner chains {sorted(missing)}"
        )

    # Compute all SASA values on exactly the same protein heavy-atom set.
    complex_sasa = sasa_map(model, expected)
    side_a_sasa = sasa_map(model, side_a)
    side_b_sasa = sasa_map(model, side_b)

    atoms_a = collect_group_atoms(model, side_a)
    atoms_b = collect_group_atoms(model, side_b)

    return {
        "pdb_id": pdb_id,
        "path": path,
        "model": model,
        "side_a": side_a,
        "side_b": side_b,
        "complex_sasa": complex_sasa,
        "side_a_sasa": side_a_sasa,
        "side_b_sasa": side_b_sasa,
        "atoms_a": atoms_a,
        "atoms_b": atoms_b,
    }

def find_residue(model, chain_id, position):
    if chain_id not in model:
        return None, "MUTATION_CHAIN_MISSING"

    candidates = [
        residue
        for residue in model[chain_id]
        if residue.resname.upper() in AA3_TO_1
        and residue.id[1] == position
    ]

    if len(candidates) == 0:
        return None, "MUTATION_POSITION_MISSING"

    if len(candidates) > 1:
        return None, "INSERTION_CODE_AMBIGUOUS"

    residue = candidates[0]

    if residue.id[2] not in (" ", ""):
        return None, "INSERTION_CODE_REQUIRES_EXPLICIT_MAPPING"

    return residue, "OK"

def calculate_contacts(mut_atoms, partner_data):
    partner_coords, partner_elements, partner_keys = partner_data

    if not mut_atoms or len(partner_coords) == 0:
        raise ValueError("No heavy atoms available for contact analysis.")

    mut_coords = np.asarray([atom.coord for atom in mut_atoms])
    mut_elements = np.asarray([atom_element(atom) for atom in mut_atoms])

    distances = cdist(mut_coords, partner_coords)

    partner_min = distances.min(axis=0)
    contact_residues = {
        key
        for key, minimum in zip(partner_keys, partner_min)
        if minimum <= 5.0
    }

    mut_polar = np.isin(mut_elements, ["N", "O"])
    partner_polar = np.isin(partner_elements, ["N", "O"])

    if mut_polar.any() and partner_polar.any():
        polar_matrix = distances[np.ix_(mut_polar, partner_polar)]
        polar_contacts = int(np.count_nonzero(
            polar_matrix <= POLAR_CUTOFF
        ))
    else:
        polar_contacts = 0

    return {
        "min_partner_heavy_atom_distance_A": float(distances.min()),
        "heavy_atom_pair_contacts_4A": int(
            np.count_nonzero(distances <= 4.0)
        ),
        "heavy_atom_pair_contacts_5A": int(
            np.count_nonzero(distances <= 5.0)
        ),
        "partner_residues_contacted_5A": len(contact_residues),
        "polar_N_O_atom_pair_contacts_3p5A": polar_contacts,
    }

# ---------------------------------------------------------
# Load the exact P5-H training observations.
# ---------------------------------------------------------
train = extract_single_mutation_effects(DEFAULT_DB).copy()

required = {
    "complex_id", "if30_group", "mutation",
    "wt_aa", "mut_aa", "chain", "position",
    "ddG_mutation_kcal_mol",
}

missing_columns = required - set(train.columns)
if missing_columns:
    raise RuntimeError(
        f"Training fields missing: {sorted(missing_columns)}"
    )

if len(train) != 218:
    raise RuntimeError(
        f"Expected the frozen 218-record cohort; got {len(train)}"
    )

complex_cache = {}
rows = []

for index, row in train.iterrows():
    record = {
        "training_row_id": int(index),
        "complex_id": str(row["complex_id"]),
        "if30_group": str(row["if30_group"]),
        "mutation": str(row["mutation"]),
        "chain": str(row["chain"]).strip(),
        "position": str(row["position"]),
        "wt_aa": str(row["wt_aa"]).strip().upper(),
        "mut_aa": str(row["mut_aa"]).strip().upper(),
        "ddG_mutation_kcal_mol": float(
            row["ddG_mutation_kcal_mol"]
        ),
        "structure_status": "",
    }

    try:
        complex_id = record["complex_id"]

        if complex_id not in complex_cache:
            complex_cache[complex_id] = prepare_complex(complex_id)

        info = complex_cache[complex_id]

        try:
            position = int(float(row["position"]))
        except Exception:
            raise ValueError(
                f"Unparseable residue position: {row['position']}"
            )

        chain_id = record["chain"]

        if chain_id in info["side_a"]:
            own_sasa = info["side_a_sasa"]
            partner_atoms = info["atoms_b"]
        elif chain_id in info["side_b"]:
            own_sasa = info["side_b_sasa"]
            partner_atoms = info["atoms_a"]
        else:
            raise ValueError(
                f"Mutation chain {chain_id} is outside partner groups."
            )

        residue, residue_status = find_residue(
            info["model"], chain_id, position
        )

        if residue is None:
            record["structure_status"] = residue_status
            rows.append(record)
            continue

        observed_wt = AA3_TO_1[residue.resname.upper()]

        if observed_wt != record["wt_aa"]:
            record["structure_status"] = (
                f"WT_MISMATCH_EXPECTED_{record['wt_aa']}"
                f"_OBSERVED_{observed_wt}"
            )
            record["observed_wt_aa"] = observed_wt
            rows.append(record)
            continue

        residue_key = (chain_id, residue.id)

        if residue_key not in info["complex_sasa"]:
            raise ValueError("Complex SASA missing for mutation residue.")

        if residue_key not in own_sasa:
            raise ValueError("Isolated-partner SASA missing for residue.")

        sasa_complex = info["complex_sasa"][residue_key]
        sasa_isolated = own_sasa[residue_key]

        burial = sasa_isolated - sasa_complex
        max_asa = MAX_ASA[observed_wt]

        mut_atoms = residue_atoms(
            info["model"], chain_id, residue
        )

        contacts = calculate_contacts(
            mut_atoms, partner_atoms
        )

        record.update({
            "structure_status": "PASS",
            "observed_wt_aa": observed_wt,
            "coordinate_chain": chain_id,
            "coordinate_position": position,
            "relative_sasa_complex": sasa_complex / max_asa,
            "residue_sasa_complex_A2": sasa_complex,
            "residue_sasa_isolated_partner_A2": sasa_isolated,
            "interface_burial_A2": burial,
            "fraction_sasa_buried": (
                burial / sasa_isolated if sasa_isolated > 0 else np.nan
            ),
            **contacts,
        })

    except Exception as exc:
        record["structure_status"] = "FEATURE_EXTRACTION_ERROR"
        record["error"] = repr(exc)

    rows.append(record)

result = pd.DataFrame(rows)

if len(result) != 218:
    raise RuntimeError(
        f"Feature output record count changed: {len(result)}"
    )

result.to_csv(OUT_CSV, index=False)

status_counts = result["structure_status"].value_counts().to_dict()

feature_columns = [
    "relative_sasa_complex",
    "residue_sasa_complex_A2",
    "residue_sasa_isolated_partner_A2",
    "interface_burial_A2",
    "fraction_sasa_buried",
    "min_partner_heavy_atom_distance_A",
    "heavy_atom_pair_contacts_4A",
    "heavy_atom_pair_contacts_5A",
    "partner_residues_contacted_5A",
    "polar_N_O_atom_pair_contacts_3p5A",
]

feature_coverage = {
    col: int(result[col].notna().sum())
    for col in feature_columns
    if col in result.columns
}

structure_files = {
    str(info["path"]): sha256(info["path"])
    for info in complex_cache.values()
}

manifest = {
    "status": (
        "PASS" if status_counts.get("PASS", 0) == 218
        else "REVIEW_REQUIRED"
    ),
    "training_records": len(result),
    "complexes": int(result["complex_id"].nunique()),
    "if30_groups": int(result["if30_group"].nunique()),
    "structure_files_used": len(structure_files),
    "structure_file_sha256": structure_files,
    "training_database": str(DEFAULT_DB),
    "training_database_sha256": sha256(Path(DEFAULT_DB)),
    "biopython_version": Bio.__version__,
    "sasa_method": "Bio.PDB ShrakeRupley",
    "sasa_probe_radius_A": SASA_PROBE,
    "sasa_surface_points": SASA_POINTS,
    "sasa_atoms": "protein heavy atoms only",
    "contact_cutoffs_A": list(CONTACT_CUTOFFS),
    "polar_contact_definition": (
        "N/O heavy-atom pairs within 3.5 A; proximity proxy only, "
        "not experimentally established hydrogen bonds."
    ),
    "maximum_asa_scale": "Tien-style residue-specific maximum ASA",
    "status_counts": status_counts,
    "feature_nonmissing_counts": feature_coverage,
    "nm_data_used": False,
    "labels_used_to_calculate_structural_features": False,
    "model_fitted": False,
    "output_csv": str(OUT_CSV),
    "output_csv_sha256": sha256(OUT_CSV),
}

OUT_JSON.write_text(json.dumps(manifest, indent=2) + "\n")

print("\n========== P6 STRUCTURAL FEATURE EXTRACTION ==========")
print("Training rows:", len(result))
print("Complexes:", result["complex_id"].nunique())
print("IF30 groups:", result["if30_group"].nunique())

print("\nSTRUCTURAL STATUS COUNTS:")
for status, count in status_counts.items():
    print(f"  {status}: {count}")

print("\nFEATURE COVERAGE:")
for feature, count in feature_coverage.items():
    print(f"  {feature}: {count}/218")

print("\nFEATURE SUMMARY:")
available = [
    col for col in feature_columns
    if col in result.columns
]
print(result[available].describe().round(3).to_string())

print("\nOUTPUTS:")
print(OUT_CSV)
print(OUT_JSON)

print("\nNo model fitted. No NM outcomes used. Source database unchanged.")
