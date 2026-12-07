#!/usr/bin/env python3
"""
Silicon Virovore — P6 Structural Feature Extractor v3

Uses:
    cycle_nodes.raw_id
        -> skempi_raw.original_line
        -> Mutation(s)_PDB
        -> mmCIF/PDB author residue coordinates

Preserves:
    Mutation(s)_cleaned as training metadata.

Extracts:
    Relative SASA
    Interface burial
    Minimum partner heavy-atom distance
    Heavy-atom contact pairs
    Number of contacting partner residues
    Polar N/O atom proximity

Safety:
    - Exact raw_id provenance.
    - Exact PDB structure filename matching.
    - Author chain/residue identifiers.
    - Wild-type amino-acid verification.
    - No silent numbering fallback.
    - No model training.
    - Does not modify source databases or v2 results.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import re
import sqlite3
import sys

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from Bio.PDB import (
    MMCIFParser,
    PDBParser,
    ShrakeRupley,
)


# ================================================================
# CONFIGURATION
# ================================================================

EXPECTED_RECORDS = 218

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent
    / "results"
    / "phase6"
    / "structural_feature_v3"
)

SASA_PROBE_RADIUS = 1.4
SASA_N_POINTS = 200

HEAVY_CONTACT_CUTOFF = 4.5
POLAR_NO_CUTOFF = 3.5

# Maximum solvent-accessible surface areas, in square angstroms.
MAX_ASA = {
    "A": 129.0,
    "R": 274.0,
    "N": 195.0,
    "D": 193.0,
    "C": 167.0,
    "Q": 225.0,
    "E": 223.0,
    "G": 104.0,
    "H": 224.0,
    "I": 197.0,
    "L": 201.0,
    "K": 236.0,
    "M": 224.0,
    "F": 240.0,
    "P": 159.0,
    "S": 155.0,
    "T": 172.0,
    "W": 285.0,
    "Y": 263.0,
    "V": 174.0,
}

RES3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",

    # Common modified amino acids.
    "MSE": "M",
    "SEC": "U",
    "PYL": "O",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
    "HYP": "P",
    "CSO": "C",
}

# Examples:
# KA25A  = Lys, chain A, position 25, mutant Ala.
# KA25AA = Lys, chain A, position 25, insertion code A,
#          mutant Ala.
#
# Unsupported chain identifiers are rejected rather than guessed.

MUTATION_RE = re.compile(
    r"(?P<wt>[ACDEFGHIKLMNPQRSTVWY])"
    r"(?P<chain>[A-Z0-9])"
    r"(?P<position>-?\d+)"
    r"(?P<icode>[A-Z]?)"
    r"(?P<mut>[ACDEFGHIKLMNPQRSTVWY])"
)


# ================================================================
# FILE AND RECORD HELPERS
# ================================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_key(value: Any) -> str:
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower(),
    )


def get_record_field(record: dict, *names: str) -> Any:
    normalized = {
        normalize_key(key): value
        for key, value in record.items()
    }

    for name in names:
        key = normalize_key(name)

        if key in normalized:
            return normalized[key]

    return None


def parse_original_record(original_line: str) -> dict:
    """
    Parse the JSON serialized SKEMPI source record.

    Does not guess the structure of malformed source records.
    """

    if not original_line:
        raise ValueError("EMPTY_ORIGINAL_LINE")

    try:
        record = json.loads(original_line)

    except json.JSONDecodeError as exc:
        raise ValueError(
            "ORIGINAL_LINE_NOT_VALID_JSON"
        ) from exc

    if not isinstance(record, dict):
        raise ValueError(
            "ORIGINAL_LINE_JSON_NOT_OBJECT"
        )

    return record


def get_pdb_id(source_record: dict) -> str:
    """
    Extract the four-character PDB accession from the
    SKEMPI complex identifier.

    Examples:
        1A4Y_A_B   -> 1A4Y
        1AO7_ABC_DE -> 1AO7
        3QIB_ABP_CD -> 3QIB

    Partner chains are retrieved separately from the
    SKEMPI registry.
    """
    value = get_record_field(
        source_record,
        "#Pdb",
        "PDB",
        "Protein",
    )

    if value is None:
        raise ValueError("MISSING_PDB_IDENTIFIER")

    raw = str(value).strip().upper()

    match = re.fullmatch(
        r"([0-9][A-Z0-9]{3})(?:_[A-Z0-9]+)*",
        raw,
    )

    if not match:
        raise ValueError(
            f"INVALID_SKEMPI_PDB_IDENTIFIER:{raw}"
        )

    return match.group(1)


def parse_skempi_complex_identifier(
    source_record: dict,
) -> tuple[str, list[str], list[str]]:
    """
    Parse the original SKEMPI #Pdb identifier.

    Examples:
        1MAH_A_F    -> PDB 1MAH, chains A and F
        1AO7_ABC_DE -> PDB 1AO7, chains A/B/C and D/E
        3QIB_ABP_CD -> PDB 3QIB, chains A/B/P and C/D

    Chain groups come from the original complex identifier,
    not the protein-description metadata columns.
    """
    value = get_record_field(
        source_record,
        "#Pdb",
        "PDB",
    )

    if value is None:
        raise ValueError("MISSING_SKEMPI_COMPLEX_IDENTIFIER")

    raw = str(value).strip().upper()

    match = re.fullmatch(
        r"([0-9][A-Z0-9]{3})_([A-Z0-9]+)_([A-Z0-9]+)",
        raw,
    )

    if not match:
        raise ValueError(
            f"INVALID_SKEMPI_COMPLEX_IDENTIFIER:{raw}"
        )

    pdb_id = match.group(1)
    group_1 = list(match.group(2))
    group_2 = list(match.group(3))

    if len(set(group_1)) != len(group_1):
        raise ValueError(
            f"DUPLICATE_SKEMPI_CHAIN_ID_IN_GROUP:"
            f"{raw}:group_1"
        )

    if len(set(group_2)) != len(group_2):
        raise ValueError(
            f"DUPLICATE_SKEMPI_CHAIN_ID_IN_GROUP:"
            f"{raw}:group_2"
        )

    if set(group_1) & set(group_2):
        raise ValueError(
            f"OVERLAPPING_SKEMPI_CHAIN_GROUPS:{raw}"
        )

    return pdb_id, group_1, group_2


# ================================================================
# MUTATION NOTATION
# ================================================================

def parse_mutation_tokens(value: Any) -> list[dict]:

    if value is None:
        raise ValueError("MISSING_MUTATION_NOTATION")

    compact = re.sub(
        r"\s+",
        "",
        str(value).upper(),
    )

    if not compact:
        raise ValueError("EMPTY_MUTATION_NOTATION")

    matches = list(
        MUTATION_RE.finditer(compact)
    )

    if not matches:
        raise ValueError(
            f"UNPARSEABLE_MUTATION_NOTATION:{compact}"
        )

    # Only known delimiters are permitted between tokens.
    cursor = 0

    for match in matches:
        gap = compact[cursor:match.start()]

        if gap.strip(";,|/+[]()"):
            raise ValueError(
                f"UNPARSED_MUTATION_TEXT:{gap}"
            )

        cursor = match.end()

    tail = compact[cursor:]

    if tail.strip(";,|/+[]()"):
        raise ValueError(
            f"UNPARSED_MUTATION_TEXT:{tail}"
        )

    parsed = []

    for match in matches:
        parsed.append({
            "wt": match.group("wt"),
            "chain": match.group("chain"),
            "position": int(match.group("position")),
            "icode": match.group("icode") or " ",
            "mut": match.group("mut"),
            "notation": match.group(0),
        })

    return parsed


def parse_partner_chains(
    value: Any,
    field_name: str,
) -> list[str]:

    if value is None:
        raise ValueError(
            f"MISSING_{field_name}"
        )

    raw = str(value).strip().upper()

    if not raw:
        raise ValueError(
            f"EMPTY_{field_name}"
        )

    parts = [
        part.strip()
        for part in re.split(
            r"[,;|+/\s]+",
            raw,
        )
        if part.strip()
    ]

    if any(len(part) != 1 for part in parts):
        raise ValueError(
            f"UNSUPPORTED_CHAIN_ID:{field_name}:{raw}"
        )

    if len(set(parts)) != len(parts):
        raise ValueError(
            f"DUPLICATE_CHAIN_ID:{field_name}:{raw}"
        )

    return parts


# ================================================================
# DATABASE DISCOVERY
# ================================================================

def database_has_required_tables(path: Path) -> bool:

    try:
        conn = sqlite3.connect(str(path))

        tables = {
            row[0]
            for row in conn.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type='table'
                """
            )
        }

        conn.close()

        return {
            "cycle_nodes",
            "loco_predictions",
            "skempi_raw",
        }.issubset(tables)

    except sqlite3.Error:
        return False


def discover_database(
    prototype4_root: Path,
) -> Path:

    candidates = []

    for path in prototype4_root.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".db",
            ".sqlite",
            ".sqlite3",
        }:
            continue

        if database_has_required_tables(path):
            candidates.append(path)

    if len(candidates) != 1:
        raise RuntimeError(
            "DATABASE_DISCOVERY_NOT_UNIQUE:"
            f"{[str(p) for p in candidates]}. "
            "Supply --db explicitly."
        )

    return candidates[0]


def resolve_model_version(
    conn: sqlite3.Connection,
    requested: str | None,
):

    rows = conn.execute(
        """
        SELECT DISTINCT model_version
        FROM loco_predictions
        WHERE model_version IS NOT NULL
        ORDER BY model_version
        """
    ).fetchall()

    versions = [
        row[0]
        for row in rows
    ]

    if requested is not None:

        matches = [
            version
            for version in versions
            if str(version) == str(requested)
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"MODEL_VERSION_NOT_FOUND:{requested}; "
                f"available={versions}"
            )

        return matches[0]

    if len(versions) != 1:
        raise RuntimeError(
            "MODEL_VERSION_REQUIRED. "
            f"Available versions: {versions}"
        )

    return versions[0]


def load_training_records(
    db_path: Path,
    requested_model_version: str | None,
):

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    try:
        model_version = resolve_model_version(
            conn,
            requested_model_version,
        )

        query = """
            SELECT DISTINCT
                n.raw_id AS raw_id,
                p.heldout_group AS heldout_group,
                r.original_line AS original_line,
                r.chain_partner_1 AS chain_partner_1,
                r.chain_partner_2 AS chain_partner_2,
                r.source_version AS source_version,
                r.source_record_key AS source_record_key,
                r.raw_sha256 AS raw_sha256

            FROM cycle_nodes n

            JOIN loco_predictions p
              ON n.cycle_uid = p.cycle_uid
             AND p.model_version = ?

            JOIN skempi_raw r
              ON n.raw_id = r.raw_id

            WHERE n.state IN ('M1', 'M2')
              AND n.raw_id IS NOT NULL

            ORDER BY n.raw_id
        """

        rows = conn.execute(
            query,
            (model_version,),
        ).fetchall()

        by_raw_id = {}

        for row in rows:

            item = dict(row)
            raw_id = item["raw_id"]

            if raw_id in by_raw_id:

                previous = by_raw_id[raw_id]

                if (
                    previous["original_line"]
                    != item["original_line"]
                    or previous["heldout_group"]
                    != item["heldout_group"]
                ):
                    raise RuntimeError(
                        f"CONFLICTING_RAW_ID:{raw_id}"
                    )

            else:
                by_raw_id[raw_id] = item

        return (
            list(by_raw_id.values()),
            model_version,
        )

    finally:
        conn.close()


# ================================================================
# STRUCTURE FILE INDEXING
# ================================================================

def build_structure_index(
    structure_root: Path,
    required_pdb_ids: set[str],
) -> dict[str, Path]:
    """
    Index only exact structure filenames matching required PDB IDs.

    Examples:
        1BRS.pdb      -> eligible
        1BRS.cif      -> eligible
        9SYA_SOURCE_CHAIN_B.pdb -> ignored

    If multiple files with the preferred extension differ in
    content, stop instead of silently choosing one.
    """

    supported = {
        ".cif": 0,
        ".mmcif": 1,
        ".pdb": 2,
    }

    required = {
        str(pdb_id).strip().upper()
        for pdb_id in required_pdb_ids
    }

    candidates: dict[str, list[Path]] = defaultdict(list)

    for path in structure_root.rglob("*"):

        if not path.is_file():
            continue

        suffix = path.suffix.lower()

        if suffix not in supported:
            continue

        # Exact stem matching excludes derived files.
        pdb_id = path.stem.upper()

        if pdb_id in required:
            candidates[pdb_id].append(path)

    index = {}

    for pdb_id in sorted(required):

        paths = candidates.get(pdb_id, [])

        if not paths:
            continue

        paths.sort(
            key=lambda p: (
                supported[p.suffix.lower()],
                str(p),
            )
        )

        best_priority = supported[
            paths[0].suffix.lower()
        ]

        best = [
            path
            for path in paths
            if supported[path.suffix.lower()]
            == best_priority
        ]

        if len(best) > 1:

            hashes = {
                sha256_file(path)
                for path in best
            }

            if len(hashes) > 1:
                raise RuntimeError(
                    "AMBIGUOUS_REQUIRED_STRUCTURE:"
                    f"{pdb_id}:{[str(p) for p in best]}"
                )

        # Duplicate files with identical content are harmless.
        # Select deterministically.
        index[pdb_id] = sorted(
            best,
            key=lambda p: str(p),
        )[0]

    return index


# ================================================================
# STRUCTURE PARSING
# ================================================================

def load_structure(path: Path):

    if path.suffix.lower() in {
        ".cif",
        ".mmcif",
    }:

        parser = MMCIFParser(
            QUIET=True,
            auth_chains=True,
            auth_residues=True,
        )

    elif path.suffix.lower() == ".pdb":

        parser = PDBParser(
            QUIET=True
        )

    else:
        raise ValueError(
            f"UNSUPPORTED_STRUCTURE_FORMAT:{path}"
        )

    structure = parser.get_structure(
        path.stem,
        str(path),
    )

    models = list(
        structure.get_models()
    )

    if not models:
        raise ValueError(
            "STRUCTURE_HAS_NO_MODELS"
        )

    # Use the first model consistently.
    return structure, models[0]


def residue_one_letter(residue) -> str | None:

    return RES3_TO_1.get(
        residue.resname.upper()
    )


def get_residue_by_author_id(
    chain,
    mutation: dict,
):
    """
    Match exact author residue number and insertion code.
    Verify the wild-type amino acid.
    """

    candidates = []

    expected_icode = (
        mutation["icode"].strip().upper()
    )

    for residue in chain.get_residues():

        if residue.id[1] != mutation["position"]:
            continue

        observed_icode = (
            str(residue.id[2]).strip().upper()
        )

        if observed_icode != expected_icode:
            continue

        candidates.append(residue)

    if len(candidates) != 1:

        if not candidates:
            raise ValueError(
                "MUTATION_POSITION_MISSING:"
                f"{mutation['chain']}:"
                f"{mutation['position']}:"
                f"{expected_icode}"
            )

        raise ValueError(
            "AMBIGUOUS_AUTHOR_RESIDUE_ID:"
            f"{mutation['chain']}:"
            f"{mutation['position']}:"
            f"{expected_icode}"
        )

    residue = candidates[0]

    observed_wt = residue_one_letter(
        residue
    )

    if observed_wt != mutation["wt"]:

        raise ValueError(
            "WT_RESIDUE_MISMATCH:"
            f"expected={mutation['wt']},"
            f"observed={observed_wt},"
            f"resname={residue.resname},"
            f"chain={mutation['chain']},"
            f"position={mutation['position']},"
            f"icode={expected_icode}"
        )

    return residue


# ================================================================
# PROTEIN-ONLY SASA ENTITIES
# ================================================================

def remove_nonprotein_residues(chain):

    for residue in list(
        chain.get_residues()
    ):

        if residue_one_letter(residue) is None:
            chain.detach_child(residue.id)


def build_protein_chain_copy(chain):

    copied = copy.deepcopy(chain)

    remove_nonprotein_residues(copied)

    if not list(copied.get_residues()):
        raise ValueError(
            f"NO_PROTEIN_RESIDUES_IN_CHAIN:{chain.id}"
        )

    return copied


def build_partner_complex_model(
    model,
    selected_chains: set[str],
):

    copied_model = copy.deepcopy(model)

    for chain in list(
        copied_model.get_chains()
    ):

        if chain.id not in selected_chains:
            copied_model.detach_child(chain.id)

        else:
            remove_nonprotein_residues(chain)

    remaining = {
        chain.id
        for chain in copied_model.get_chains()
    }

    if remaining != selected_chains:
        raise ValueError(
            "PARTNER_CHAIN_COPY_MISMATCH:"
            f"expected={selected_chains},"
            f"observed={remaining}"
        )

    return copied_model


# ================================================================
# ATOM AND DISTANCE HELPERS
# ================================================================

def atom_element(atom) -> str:

    element = (
        atom.element or ""
    ).strip().upper()

    if not element:

        element = re.sub(
            r"[^A-Z]",
            "",
            atom.get_name().upper(),
        )[:1]

    return element


def is_heavy_atom(atom) -> bool:

    return atom_element(atom) not in {
        "H",
        "D",
    }


def is_polar_no_atom(atom) -> bool:

    return atom_element(atom) in {
        "N",
        "O",
    }


def atom_coordinates(atoms: list) -> np.ndarray:

    if not atoms:
        return np.empty(
            (0, 3),
            dtype=float,
        )

    return np.asarray(
        [
            atom.coord
            for atom in atoms
        ],
        dtype=float,
    )


def distance_squared_matrix(
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:

    if len(a) == 0 or len(b) == 0:

        return np.empty(
            (len(a), len(b)),
            dtype=float,
        )

    delta = (
        a[:, None, :]
        - b[None, :, :]
    )

    return np.einsum(
        "ijk,ijk->ij",
        delta,
        delta,
    )


def collect_partner_atoms(
    model,
    partner_chain_ids: list[str],
):

    atoms = []
    atom_to_residue = []

    for chain_id in partner_chain_ids:

        chain = model[chain_id]

        for residue in chain.get_residues():

            if residue_one_letter(residue) is None:
                continue

            for atom in residue.get_atoms():

                if not is_heavy_atom(atom):
                    continue

                atoms.append(atom)

                atom_to_residue.append(
                    (
                        chain_id,
                        residue.id,
                    )
                )

    return atoms, atom_to_residue


# ================================================================
# STRUCTURAL FEATURE EXTRACTION
# ================================================================

def calculate_structural_features(
    model,
    mutation: dict,
    partner_group_1: list[str],
    partner_group_2: list[str],
) -> dict:

    chain_id = mutation["chain"]

    if not partner_group_1:
        raise ValueError(
            "PARTNER_GROUP_1_EMPTY"
        )

    if not partner_group_2:
        raise ValueError(
            "PARTNER_GROUP_2_EMPTY"
        )

    if len(set(partner_group_1)) != len(partner_group_1):
        raise ValueError(
            "DUPLICATE_CHAIN_ID_IN_PARTNER_GROUP_1:"
            f"{partner_group_1}"
        )

    if len(set(partner_group_2)) != len(partner_group_2):
        raise ValueError(
            "DUPLICATE_CHAIN_ID_IN_PARTNER_GROUP_2:"
            f"{partner_group_2}"
        )

    in_group_1 = (
        chain_id in partner_group_1
    )

    in_group_2 = (
        chain_id in partner_group_2
    )

    if in_group_1 == in_group_2:
        raise ValueError(
            "MUTATION_CHAIN_NOT_IN_EXACTLY_ONE_PARTNER_GROUP:"
            f"{chain_id}"
        )

    overlapping_chain_ids = (
        set(partner_group_1)
        & set(partner_group_2)
    )

    if overlapping_chain_ids:
        raise ValueError(
            "PARTNER_GROUPS_OVERLAP:"
            f"{sorted(overlapping_chain_ids)}"
        )

    declared_chain_ids = set(
        partner_group_1 + partner_group_2
    )

    missing = (
        declared_chain_ids
        - set(model.child_dict.keys())
    )

    if missing:
        raise ValueError(
            "PARTNER_CHAINS_MISSING_FROM_STRUCTURE:"
            f"{sorted(missing)}"
        )

    if in_group_1:
        partner_chain_ids = partner_group_2

    else:
        partner_chain_ids = partner_group_1

    selected_chain_ids = declared_chain_ids

    target_chain = model[chain_id]

    target_residue = get_residue_by_author_id(
        target_chain,
        mutation,
    )

    # ------------------------------------------------------------
    # SASA
    # ------------------------------------------------------------

    isolated_chain = build_protein_chain_copy(
        target_chain
    )

    complex_model = build_partner_complex_model(
        model,
        selected_chain_ids,
    )

    sasa = ShrakeRupley(
        probe_radius=SASA_PROBE_RADIUS,
        n_points=SASA_N_POINTS,
    )

    sasa.compute(
        isolated_chain,
        level="R",
    )

    sasa.compute(
        complex_model,
        level="R",
    )

    isolated_residue = isolated_chain[
        target_residue.id
    ]

    complex_residue = complex_model[
        chain_id
    ][
        target_residue.id
    ]

    sasa_isolated = float(
        isolated_residue.sasa
    )

    sasa_complex = float(
        complex_residue.sasa
    )

    wt = mutation["wt"]

    max_asa = MAX_ASA[wt]

    relative_sasa_isolated = (
        sasa_isolated / max_asa
    )

    relative_sasa_complex = (
        sasa_complex / max_asa
    )

    interface_burial = (
        sasa_isolated - sasa_complex
    )

    # ------------------------------------------------------------
    # HEAVY-ATOM CONTACTS
    # ------------------------------------------------------------

    target_atoms = [
        atom
        for atom in target_residue.get_atoms()
        if is_heavy_atom(atom)
    ]

    partner_atoms, partner_atom_to_residue = (
        collect_partner_atoms(
            model,
            partner_chain_ids,
        )
    )

    if not target_atoms:
        raise ValueError(
            "TARGET_RESIDUE_HAS_NO_HEAVY_ATOMS"
        )

    if not partner_atoms:
        raise ValueError(
            "PARTNER_CHAINS_HAVE_NO_HEAVY_ATOMS"
        )

    target_coords = atom_coordinates(
        target_atoms
    )

    partner_coords = atom_coordinates(
        partner_atoms
    )

    d2 = distance_squared_matrix(
        target_coords,
        partner_coords,
    )

    if d2.size == 0:
        raise ValueError(
            "EMPTY_DISTANCE_MATRIX"
        )

    min_distance = float(
        np.sqrt(np.min(d2))
    )

    heavy_contact_mask = (
        d2 <= HEAVY_CONTACT_CUTOFF ** 2
    )

    heavy_atom_contact_pairs = int(
        np.count_nonzero(
            heavy_contact_mask
        )
    )

    contacted_partner_residues = {
        partner_atom_to_residue[j]
        for j in range(len(partner_atoms))
        if bool(
            np.any(
                heavy_contact_mask[:, j]
            )
        )
    }

    # ------------------------------------------------------------
    # POLAR N/O PROXIMITY
    # ------------------------------------------------------------

    target_polar_atoms = [
        atom
        for atom in target_atoms
        if is_polar_no_atom(atom)
    ]

    partner_polar_atoms = [
        atom
        for atom in partner_atoms
        if is_polar_no_atom(atom)
    ]

    if (
        target_polar_atoms
        and partner_polar_atoms
    ):

        polar_d2 = distance_squared_matrix(
            atom_coordinates(
                target_polar_atoms
            ),
            atom_coordinates(
                partner_polar_atoms
            ),
        )

        polar_no_pairs = int(
            np.count_nonzero(
                polar_d2 <= POLAR_NO_CUTOFF ** 2
            )
        )

        min_polar_no_distance = float(
            np.sqrt(np.min(polar_d2))
        )

    else:

        polar_no_pairs = 0
        min_polar_no_distance = None

    # N/O proximity is a geometric feature,
    # not a hydrogen-bond assignment.

    return {
        "sasa_isolated_A2": sasa_isolated,
        "sasa_complex_A2": sasa_complex,

        "relative_sasa_isolated": (
            relative_sasa_isolated
        ),

        "relative_sasa_complex": (
            relative_sasa_complex
        ),

        "interface_burial_A2": (
            interface_burial
        ),

        "interface_burial_fraction_of_max_asa": (
            interface_burial / max_asa
        ),

        "min_partner_heavy_atom_distance_A": (
            min_distance
        ),

        "heavy_atom_contact_pairs_4_5A": (
            heavy_atom_contact_pairs
        ),

        "partner_residue_contacts_4_5A": (
            len(contacted_partner_residues)
        ),

        "polar_NO_atom_pairs_3_5A": (
            polar_no_pairs
        ),

        "min_polar_NO_distance_A": (
            min_polar_no_distance
        ),

        "partner_chain_ids": ",".join(
            partner_chain_ids
        ),

        "sasa_method": (
            "Bio.PDB ShrakeRupley protein-only pair"
        ),

        "sasa_probe_radius_A": (
            SASA_PROBE_RADIUS
        ),

        "sasa_n_points": (
            SASA_N_POINTS
        ),
    }


# ================================================================
# RECORD PROCESSING
# ================================================================

def failure_row(
    record: dict,
    pdb_id: str | None,
    error: str,
) -> dict:

    return {
        "raw_id": record.get("raw_id"),
        "heldout_group": record.get("heldout_group"),
        "pdb_id": pdb_id,

        "source_version": record.get("source_version"),
        "source_record_key": record.get("source_record_key"),
        "raw_sha256": record.get("raw_sha256"),

        "feature_status": "FAIL",
        "error": error,
    }


def process_record(
    record: dict,
    structure_index: dict[str, Path],
    structure_cache: dict,
    structure_hash_cache: dict,
) -> list[dict]:

    raw_id = record["raw_id"]

    source_record = parse_original_record(
        record["original_line"]
    )

    pdb_id = get_pdb_id(
        source_record
    )

    if pdb_id not in structure_index:
        raise ValueError(
            f"STRUCTURE_FILE_NOT_FOUND:{pdb_id}"
        )

    pdb_mutation_text = get_record_field(
        source_record,
        "Mutation(s)_PDB",
    )

    cleaned_mutation_text = get_record_field(
        source_record,
        "Mutation(s)_cleaned",
    )

    # Match the training-data extraction rule:
    # use cleaned notation first, PDB notation as fallback.
    if (
        cleaned_mutation_text is None
        or not str(cleaned_mutation_text).strip()
    ):
        training_mutation_text = (
            pdb_mutation_text
        )

    else:
        training_mutation_text = (
            cleaned_mutation_text
        )

    original_mutations = parse_mutation_tokens(
        pdb_mutation_text
    )

    cleaned_mutations = parse_mutation_tokens(
        training_mutation_text
    )

    if len(original_mutations) != len(cleaned_mutations):
        raise ValueError(
            "CLEANED_ORIGINAL_MUTATION_COUNT_MISMATCH:"
            f"{len(cleaned_mutations)} vs "
            f"{len(original_mutations)}"
        )

    # Confirm mutation identities while permitting
    # cleaned and original residue numbers to differ.
    for original, cleaned in zip(
        original_mutations,
        cleaned_mutations,
    ):

        for field in (
            "wt",
            "chain",
            "mut",
        ):

            if original[field] != cleaned[field]:
                raise ValueError(
                    "CLEANED_ORIGINAL_MUTATION_IDENTITY_MISMATCH:"
                    f"field={field};"
                    f"original={original};"
                    f"cleaned={cleaned}"
                )

    complex_pdb_id, partner_group_1, partner_group_2 = (
        parse_skempi_complex_identifier(source_record)
    )

    if complex_pdb_id != pdb_id:
        raise ValueError(
            f"PDB_IDENTIFIER_INCONSISTENCY:"
            f"{complex_pdb_id} vs {pdb_id}"
        )

    if set(partner_group_1) & set(partner_group_2):
        raise ValueError(
            "PARTNER_GROUPS_OVERLAP"
        )

    structure_path = structure_index[pdb_id]

    if pdb_id not in structure_cache:

        structure_cache[pdb_id] = load_structure(
            structure_path
        )

        structure_hash_cache[pdb_id] = (
            sha256_file(structure_path)
        )

    structure, model = structure_cache[pdb_id]

    output_rows = []

    for index, (original, cleaned) in enumerate(
        zip(
            original_mutations,
            cleaned_mutations,
        ),
        start=1,
    ):

        base = {
            "raw_id": raw_id,
            "mutation_index": index,
            "pdb_id": pdb_id,
            "heldout_group": record["heldout_group"],

            "source_version": record["source_version"],
            "source_record_key": record["source_record_key"],
            "raw_sha256": record["raw_sha256"],

            "mutation_cleaned": cleaned["notation"],
            "mutation_original_pdb": original["notation"],

            "wt": original["wt"],
            "mut": original["mut"],

            "author_chain": original["chain"],
            "author_residue_number": original["position"],
            "author_insertion_code": (
                original["icode"].strip()
            ),

            "cleaned_residue_number": (
                cleaned["position"]
            ),

            "structure_file": str(
                structure_path
            ),

            "structure_sha256": (
                structure_hash_cache[pdb_id]
            ),
        }

        try:

            features = calculate_structural_features(
                model=model,
                mutation=original,
                partner_group_1=partner_group_1,
                partner_group_2=partner_group_2,
            )

            output_rows.append({
                **base,
                **features,
                "feature_status": "PASS",
                "error": "",
            })

        except Exception as exc:

            output_rows.append({
                **base,
                "feature_status": "FAIL",
                "error": (
                    f"{type(exc).__name__}:{exc}"
                ),
            })

    return output_rows


# ================================================================
# MAIN
# ================================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "P6 structural feature extraction v3"
        )
    )

    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help=(
            "SQLite training registry. "
            "Auto-discovered only if unique."
        ),
    )

    parser.add_argument(
        "--structure-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Root containing PDB/mmCIF structure files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--model-version",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--expected-records",
        type=int,
        default=EXPECTED_RECORDS,
    )

    args = parser.parse_args()

    prototype4_root = (
        Path(__file__).resolve().parent
    )

    # ------------------------------------------------------------
    # DATABASE
    # ------------------------------------------------------------

    if args.db is None:

        db_path = discover_database(
            prototype4_root
        )

    else:

        db_path = args.db.resolve()

    if not db_path.is_file():
        raise FileNotFoundError(
            f"DATABASE_NOT_FOUND:{db_path}"
        )

    structure_root = (
        args.structure_root.resolve()
    )

    if not structure_root.is_dir():
        raise NotADirectoryError(
            f"STRUCTURE_ROOT_NOT_FOUND:{structure_root}"
        )

    output_dir = args.output_dir.resolve()

    # Never overwrite an existing output directory.
    # It is not created until preflight checks finish.

    if output_dir.exists():
        raise FileExistsError(
            "OUTPUT_DIRECTORY_ALREADY_EXISTS:"
            f"{output_dir}. "
            "Inspect it before choosing a new output path."
        )

    print(
        f"[INFO] Database: {db_path}"
    )

    print(
        f"[INFO] Structure root: {structure_root}"
    )

    # ------------------------------------------------------------
    # TRAINING RECORDS
    # ------------------------------------------------------------

    records, model_version = load_training_records(
        db_path,
        args.model_version,
    )

    print(
        f"[INFO] Model version: {model_version}"
    )

    print(
        f"[INFO] Unique training records: {len(records)}"
    )

    if not records:
        raise RuntimeError(
            "NO_TRAINING_RECORDS_FOUND"
        )

    # ------------------------------------------------------------
    # DETERMINE REQUIRED STRUCTURES
    # ------------------------------------------------------------

    required_pdb_ids = set()

    for record in records:

        source_record = parse_original_record(
            record["original_line"]
        )

        pdb_id = get_pdb_id(
            source_record
        )

        required_pdb_ids.add(pdb_id)

    print(
        f"[INFO] Required PDB complexes: "
        f"{len(required_pdb_ids)}"
    )

    # Only exact PDB filenames corresponding to
    # the training cohort are indexed.

    structure_index = build_structure_index(
        structure_root,
        required_pdb_ids,
    )

    missing_structures = (
        required_pdb_ids
        - set(structure_index)
    )

    if missing_structures:
        raise RuntimeError(
            "REQUIRED_STRUCTURE_FILES_MISSING:"
            f"{sorted(missing_structures)}"
        )

    print(
        f"[INFO] Indexed required structures: "
        f"{len(structure_index)}"
    )

    # ------------------------------------------------------------
    # PREFLIGHT COMPLETE — CREATE OUTPUT
    # ------------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # Caches avoid repeatedly loading the same complex.
    structure_cache = {}
    structure_hash_cache = {}

    all_rows = []

    # ------------------------------------------------------------
    # EXTRACT FEATURES
    # ------------------------------------------------------------

    for i, record in enumerate(
        records,
        start=1,
    ):

        raw_id = record.get("raw_id")

        try:

            rows = process_record(
                record,
                structure_index,
                structure_cache,
                structure_hash_cache,
            )

            all_rows.extend(rows)

        except Exception as exc:

            error = (
                f"{type(exc).__name__}:{exc}"
            )

            try:

                source = parse_original_record(
                    record["original_line"]
                )

                pdb_id = get_pdb_id(source)

            except Exception:

                pdb_id = None

            all_rows.append(
                failure_row(
                    record,
                    pdb_id,
                    error,
                )
            )

        if i % 10 == 0 or i == len(records):

            print(
                f"[PROGRESS] "
                f"{i}/{len(records)} records processed"
            )

    if not all_rows:
        raise RuntimeError(
            "NO_OUTPUT_ROWS_GENERATED"
        )

    # ------------------------------------------------------------
    # WRITE CSV
    # ------------------------------------------------------------

    csv_path = (
        output_dir
        / "p6_training_structural_features_v3.csv"
    )

    manifest_path = (
        output_dir
        / "manifest.json"
    )

    fieldnames = sorted({
        key
        for row in all_rows
        for key in row.keys()
    })

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(all_rows)

    # ------------------------------------------------------------
    # VALIDATION SUMMARY
    # ------------------------------------------------------------

    pass_rows = [
        row
        for row in all_rows
        if row.get("feature_status") == "PASS"
    ]

    failed_rows = [
        row
        for row in all_rows
        if row.get("feature_status") != "PASS"
    ]

    all_raw_ids = {
        record.get("raw_id")
        for record in records
    }

    failed_raw_ids = {
        row.get("raw_id")
        for row in failed_rows
    }

    fully_passing_records = (
        all_raw_ids - failed_raw_ids
    )

    passing_record_count = len(
        fully_passing_records
    )

    manifest_status = (
        "PASS"
        if (
            len(records) == args.expected_records
            and passing_record_count == args.expected_records
            and not failed_rows
        )
        else "FAIL"
    )

    # ------------------------------------------------------------
    # MANIFEST
    # ------------------------------------------------------------

    manifest = {

        "project": "Silicon Virovore",
        "phase": "P6",

        "extractor": (
            "extract_p6_structural_features_v3.py"
        ),

        "status": manifest_status,

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "database_path": str(db_path),
        "database_sha256": sha256_file(db_path),

        "model_version": model_version,

        "structure_root": str(structure_root),

        "expected_records": args.expected_records,

        "records_loaded": len(records),

        "unique_raw_ids": len(all_raw_ids),

        "required_pdb_complexes": len(
            required_pdb_ids
        ),

        "indexed_pdb_complexes": len(
            structure_index
        ),

        "feature_rows": len(all_rows),

        "passing_feature_rows": len(
            pass_rows
        ),

        "failed_feature_rows": len(
            failed_rows
        ),

        "fully_passing_records": (
            passing_record_count
        ),

        "records_with_any_failure": sorted(
            str(x)
            for x in failed_raw_ids
        ),

        "features": [
            "sasa_isolated_A2",
            "sasa_complex_A2",
            "relative_sasa_isolated",
            "relative_sasa_complex",
            "interface_burial_A2",
            "interface_burial_fraction_of_max_asa",
            "min_partner_heavy_atom_distance_A",
            "heavy_atom_contact_pairs_4_5A",
            "partner_residue_contacts_4_5A",
            "polar_NO_atom_pairs_3_5A",
            "min_polar_NO_distance_A",
        ],

        "sasa_protocol": {

            "method": "Bio.PDB ShrakeRupley",

            "probe_radius_A": SASA_PROBE_RADIUS,

            "n_points": SASA_N_POINTS,

            "complex_definition": (
                "Protein-only complex containing the two "
                "SKEMPI partner groups. Non-protein residues, "
                "waters, glycans, and unrelated chains are "
                "excluded from this SASA calculation."
            ),

            "relative_sasa_reference": (
                "MAX_ASA dictionary in extractor"
            ),
        },

        "contact_protocol": {

            "heavy_atom_cutoff_A": (
                HEAVY_CONTACT_CUTOFF
            ),

            "polar_NO_cutoff_A": (
                POLAR_NO_CUTOFF
            ),

            "polar_NO_interpretation": (
                "Geometric N/O proximity only; "
                "not a hydrogen-bond assignment."
            ),
        },

        "mapping_protocol": {

            "source_lookup": (
                "skempi_raw.raw_id"
            ),

            "original_source": (
                "skempi_raw.original_line"
            ),

            "coordinate_notation": (
                "Mutation(s)_PDB"
            ),

            "training_metadata_notation": (
                "Mutation(s)_cleaned"
            ),

            "coordinate_chain_ids": (
                "mmCIF author chain IDs"
            ),

            "coordinate_residue_ids": (
                "Author residue numbers and insertion codes"
            ),

            "wild_type_identity_required": True,

            "silent_numbering_fallback": False,
        },

        "selected_structures": {
            pdb_id: {
                "path": str(path),
                "sha256": sha256_file(path),
            }
            for pdb_id, path in sorted(
                structure_index.items()
            )
        },

        "output_csv": str(csv_path),

        "output_csv_sha256": sha256_file(
            csv_path
        ),
    }

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            manifest,
            handle,
            indent=2,
        )

    # ------------------------------------------------------------
    # TERMINAL SUMMARY
    # ------------------------------------------------------------

    print("\n========== P6 V3 SUMMARY ==========")

    print(
        f"Records loaded:            {len(records)}"
    )

    print(
        f"Required PDB complexes:    {len(required_pdb_ids)}"
    )

    print(
        f"Indexed structures:        {len(structure_index)}"
    )

    print(
        f"Feature rows:              {len(all_rows)}"
    )

    print(
        f"Passing feature rows:      {len(pass_rows)}"
    )

    print(
        f"Failed feature rows:       {len(failed_rows)}"
    )

    print(
        f"Fully passing records:     {passing_record_count}"
    )

    print(
        f"Expected records:          {args.expected_records}"
    )

    print(
        f"Manifest status:           {manifest_status}"
    )

    print(
        f"CSV:                       {csv_path}"
    )

    print(
        f"Manifest:                  {manifest_path}"
    )

    print("===================================\n")

    # Non-zero exit status prevents downstream scripts
    # from treating incomplete features as validated.

    return (
        0
        if manifest_status == "PASS"
        else 2
    )


if __name__ == "__main__":

    try:
        sys.exit(main())

    except Exception as exc:

        print(
            f"[FATAL] {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)
