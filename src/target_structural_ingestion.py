"""Target-agnostic structural ingestion and Stage 1 receipt bridge.

This module connects a validated TargetSpec to the existing P6 structural
parser/feature extractor and the Stage 1 receipt verifier. It does not create
receipts from TargetSpec metadata: callers must supply an independently
created receipt and its matching candidate identity record.

A target-only structure can pass structural identity inspection while still
being ineligible for interface/M3 descriptors when no partner chains exist.
"""

from __future__ import annotations

import hashlib
import importlib
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from src.target_spec import (
    ChainResidueCrosswalkEntry, TargetSpec, TargetSpecError, sha256_file,
)


@dataclass(frozen=True, slots=True)
class ChainResidueCoordinateAudit:
    """Sequence-to-coordinate status for one residue in one target-chain copy."""

    target_id: str
    chain_id: str
    sequence_position_1based: int
    expected_wt_aa: str
    polymer_seq_id: int | None
    label_chain_id: str | None
    author_residue_number: int | None
    insertion_code: str
    observed_component: str | None
    observed_atom_names: tuple[str, ...]
    expected_heavy_atom_names: tuple[str, ...]
    missing_heavy_atom_names: tuple[str, ...]
    coordinate_status: str
    mapping_status: str
    mapping_source: str
    reason: str | None = None
    subunit_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TargetStructureInspection:
    target_id: str
    status: str
    structure_path: str | None
    expected_sha256: str | None
    observed_sha256: str | None
    structure_source_method: str | None
    model_id: int | str | None
    available_chains: tuple[str, ...]
    missing_target_chains: tuple[str, ...]
    missing_partner_chains: tuple[str, ...]
    target_sequence_match_chains: tuple[str, ...]
    target_sequence_mismatch_chains: tuple[str, ...]
    target_sequence_unresolved_chains: tuple[str, ...]
    crosswalk_entries: int
    verified_crosswalk_entries: int
    crosswalk_coverage: float
    partner_context_available: bool
    reason: str | None = None
    chain_residue_audits: tuple[ChainResidueCoordinateAudit, ...] = ()
    chain_crosswalk_entries: int = 0
    verified_chain_crosswalk_entries: int = 0
    expected_chain_crosswalk_entries: int = 0
    chain_crosswalk_coverage: float = 0.0
    target_subunit_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TargetResidueResolution:
    target_id: str
    status: str
    sequence_position_1based: int
    expected_wt_aa: str | None
    author_chain: str | None
    author_residue_number: int | None
    insertion_code: str | None
    observed_wt_aa: str | None
    reason: str | None = None
    subunit_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TargetMutationStructureResult:
    target_id: str
    status: str
    sequence_position_1based: int
    mutation_id: str | None
    structure_sha256: str | None
    structure_source_method: str | None
    target_chains: tuple[str, ...]
    partner_chains: tuple[str, ...]
    receipt_status: str
    receipt_error_code: str | None
    descriptor_sha256: str | None
    descriptors: dict[str, Any] | None
    residue_resolution: TargetResidueResolution | None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        return result


def _load_p6_helpers():
    """Load the established parser/extractor lazily to avoid core import cost."""
    return importlib.import_module("prototype4.extract_p6_structural_features_v3")


def _load_stage1_gate():
    return importlib.import_module("src.p4_integrated_gate")


M3_REQUIRED_STRUCTURAL_DESCRIPTORS = (
    "relative_sasa_isolated",
    "relative_sasa_complex",
    "min_partner_heavy_atom_distance_A",
    "heavy_atom_contact_pairs_4_5A",
    "partner_residue_contacts_4_5A",
    "polar_NO_atom_pairs_3_5A",
    "min_polar_NO_distance_A",
)

# Standard heavy-atom inventories for canonical amino acids. OXT is deliberately
# excluded: it is terminal chemistry and is not required for residue completeness.
_EXPECTED_HEAVY_ATOMS = {
    "A": ("N", "CA", "C", "O", "CB"),
    "R": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
    "N": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"),
    "D": ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"),
    "C": ("N", "CA", "C", "O", "CB", "SG"),
    "Q": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"),
    "E": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"),
    "G": ("N", "CA", "C", "O"),
    "H": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    "I": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"),
    "L": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"),
    "K": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"),
    "M": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE"),
    "F": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "P": ("N", "CA", "C", "O", "CB", "CG", "CD"),
    "S": ("N", "CA", "C", "O", "CB", "OG"),
    "T": ("N", "CA", "C", "O", "CB", "OG1", "CG2"),
    "W": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "Y": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
    "V": ("N", "CA", "C", "O", "CB", "CG1", "CG2"),
}

_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}

def _cif_column(data: Mapping[str, Any], key: str) -> list[str]:
    value = data.get(key, [])
    return [value] if isinstance(value, str) else list(value)

def _optional_cif_int(value: Any) -> int | None:
    text = str(value).strip() if value is not None else ""
    if text in {"", ".", "?", "None", "nan", "NaN"}:
        return None
    try:
        return int(text)
    except (TypeError, ValueError):
        return None

def _normalise_insertion_code(value: Any) -> str:
    text = str(value).strip() if value is not None else ""
    return "" if text in {"", ".", "?", "None", "nan", "NaN"} else text

def _mmcif_scheme_records(path: Path) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, str]]:
    """Parse polymer-scheme rows keyed by author chain and polymer sequence ID."""
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    data = MMCIF2Dict(str(path))
    keys = {
        "auth_chain": "_pdbx_poly_seq_scheme.pdb_strand_id",
        "label_chain": "_pdbx_poly_seq_scheme.asym_id",
        "seq_id": "_pdbx_poly_seq_scheme.seq_id",
        "component": "_pdbx_poly_seq_scheme.mon_id",
        "author_number": "_pdbx_poly_seq_scheme.auth_seq_num",
        "insertion": "_pdbx_poly_seq_scheme.pdb_ins_code",
    }
    cols = {name: _cif_column(data, key) for name, key in keys.items()}
    n = max((len(v) for v in cols.values()), default=0)
    if not n or any(len(v) != n for v in cols.values()):
        return {}, {}
    by_chain_label: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for row in range(n):
        chain = str(cols["auth_chain"][row]).strip()
        label = str(cols["label_chain"][row]).strip()
        seq_id = _optional_cif_int(cols["seq_id"][row])
        if not chain or chain in {".", "?"} or not label or label in {".", "?"} or seq_id is None:
            continue
        record = {
            "author_chain": chain, "label_chain_id": label, "polymer_seq_id": seq_id,
            "component": str(cols["component"][row]).upper(),
            "author_residue_number": _optional_cif_int(cols["author_number"][row]),
            "insertion_code": _normalise_insertion_code(cols["insertion"][row]),
        }
        by_chain_label.setdefault((chain, label), {})[seq_id] = record
    result: dict[str, dict[int, dict[str, Any]]] = {}
    label_for_chain: dict[str, str] = {}
    for (chain, label), rows in by_chain_label.items():
        # Keep ambiguity visible. Multiple label-asym polymers for one author
        # chain are not silently merged.
        if chain in result:
            result.pop(chain, None)
            label_for_chain.pop(chain, None)
            result[chain] = {}
            label_for_chain[chain] = "__AMBIGUOUS__"
            continue
        result[chain] = rows
        label_for_chain[chain] = label
    return result, label_for_chain

def _mmcif_atom_inventory(path: Path) -> dict[tuple[str, int], tuple[tuple[str, ...], tuple[str, ...]]]:
    """Return (heavy atom names, observed components) per label-chain/seq ID."""
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    data = MMCIF2Dict(str(path))
    keys = {
        "label_chain": "_atom_site.label_asym_id",
        "label_seq": "_atom_site.label_seq_id",
        "atom": "_atom_site.label_atom_id",
        "element": "_atom_site.type_symbol",
        "component": "_atom_site.label_comp_id",
        "occupancy": "_atom_site.occupancy",
        "model": "_atom_site.pdbx_PDB_model_num",
    }
    cols = {name: _cif_column(data, key) for name, key in keys.items()}
    n = max((len(v) for v in cols.values()), default=0)
    if not n or any(len(v) != n for v in cols.values()):
        return {}
    model_ids = [_optional_cif_int(v) for v in cols["model"]]
    available_models = [v for v in model_ids if v is not None]
    first_model = min(available_models) if available_models else None
    atoms: dict[tuple[str, int], set[str]] = {}
    components: dict[tuple[str, int], set[str]] = {}
    for i in range(n):
        seq_id = _optional_cif_int(cols["label_seq"][i])
        if seq_id is None:
            continue
        if first_model is not None and model_ids[i] != first_model:
            continue
        element = str(cols["element"][i]).strip().upper()
        if element in {"H", "D"}:
            continue
        try:
            occupancy = float(cols["occupancy"][i])
        except (TypeError, ValueError):
            occupancy = 1.0
        if not math.isfinite(occupancy) or occupancy <= 0:
            continue
        key = (str(cols["label_chain"][i]).strip(), seq_id)
        atoms.setdefault(key, set()).add(str(cols["atom"][i]).strip())
        components.setdefault(key, set()).add(str(cols["component"][i]).strip().upper())
    return {
        key: (tuple(sorted(atom_names)), tuple(sorted(component_names)))
        for key, atom_names in atoms.items()
        for component_names in [components.get(key, set())]
    }

def _expected_atoms(aa: str, component: str | None = None) -> tuple[str, ...]:
    atoms = _EXPECTED_HEAVY_ATOMS[aa]
    # Selenomethionine is a common crystallographic methionine replacement.
    if component == "MSE" and aa == "M":
        return tuple("SE" if atom == "SD" else atom for atom in atoms)
    return atoms

def _mmcif_chain_residue_audits(
    spec: TargetSpec, path: Path
) -> tuple[ChainResidueCoordinateAudit, ...]:
    """Audit every sequence position in every target chain against its subunit sequence."""
    scheme_by_chain, labels = _mmcif_scheme_records(path)
    atom_inventory = _mmcif_atom_inventory(path)
    audits: list[ChainResidueCoordinateAudit] = []
    for chain in spec.target_chains:
        sequence = spec.sequence_for_chain(chain)
        subunit_id = spec.subunit_id_for_chain(chain)
        rows = scheme_by_chain.get(chain)
        label_chain = labels.get(chain)
        if rows is None or label_chain == "__AMBIGUOUS__":
            for index, aa in enumerate(sequence, 1):
                audits.append(ChainResidueCoordinateAudit(
                    spec.target_id, chain, index, aa, None, None, None, "", None,
                    (), _EXPECTED_HEAVY_ATOMS[aa], _EXPECTED_HEAVY_ATOMS[aa],
                    "AMBIGUOUS", "UNRESOLVED", "mmcif_poly_seq_scheme",
                    "No unique author-chain to label-chain polymer mapping was available.",
                    subunit_id,
                ))
            continue
        seq_ids = sorted(rows)
        observed_sequence = "".join(_THREE_TO_ONE.get(rows[i]["component"], "X") for i in seq_ids)
        expected_ids = list(range(1, len(sequence) + 1))
        exact_chain_match = seq_ids == expected_ids and observed_sequence == sequence
        for index, aa in enumerate(sequence, 1):
            row = rows.get(index) if exact_chain_match else None
            if row is None:
                audits.append(ChainResidueCoordinateAudit(
                    spec.target_id, chain, index, aa, None, label_chain, None, "", None,
                    (), _EXPECTED_HEAVY_ATOMS[aa], _EXPECTED_HEAVY_ATOMS[aa],
                    "AMBIGUOUS", "UNRESOLVED", "mmcif_poly_seq_scheme",
                    "Target subunit sequence does not map one-to-one to this polymer chain.",
                    subunit_id,
                ))
                continue
            component = row["component"]
            component_aa = _THREE_TO_ONE.get(component)
            atom_names, components = atom_inventory.get((label_chain, index), ((), ()))
            expected_atoms = _expected_atoms(aa, component)
            missing_atoms = tuple(sorted(set(expected_atoms) - set(atom_names)))
            if component_aa != aa or (components and any(_THREE_TO_ONE.get(c) != aa for c in components)):
                coordinate_status = "AMBIGUOUS"
                reason = f"Polymer or coordinate component does not match expected WT {aa}."
                mapping_status = "COMPONENT_MISMATCH"
            elif not atom_names:
                coordinate_status = "UNOBSERVED"
                reason = "Polymer residue is present in the sequence scheme but has no observed heavy-atom coordinates."
                mapping_status = "PASS"
            elif missing_atoms:
                coordinate_status = "PARTIAL"
                reason = "One or more expected standard heavy atoms are absent."
                mapping_status = "PASS"
            else:
                coordinate_status = "COMPLETE"
                reason = None
                mapping_status = "PASS"
            audits.append(ChainResidueCoordinateAudit(
                spec.target_id, chain, index, aa, index, label_chain,
                row["author_residue_number"], row["insertion_code"], component,
                atom_names, expected_atoms, missing_atoms, coordinate_status,
                mapping_status, "mmcif_poly_seq_scheme+atom_site", reason,
                subunit_id,
            ))
    return tuple(audits)

def derive_chain_residue_crosswalk(spec: TargetSpec) -> dict[str, dict[int, dict[str, Any]]]:
    """Derive exact mmCIF crosswalks independently for every target subunit chain."""
    if spec.structure_path is None:
        raise TargetSpecError("cannot derive a crosswalk without a structure file")
    path = Path(spec.structure_path)
    if path.suffix.lower() not in {".cif", ".mmcif"}:
        raise TargetSpecError("automatic chain crosswalk derivation currently requires mmCIF")
    scheme_by_chain, labels = _mmcif_scheme_records(path)
    result: dict[str, dict[int, dict[str, Any]]] = {}
    for chain in spec.target_chains:
        sequence = spec.sequence_for_chain(chain)
        rows = scheme_by_chain.get(chain)
        label_chain = labels.get(chain)
        if not rows or label_chain in (None, "__AMBIGUOUS__"):
            continue
        seq_ids = sorted(rows)
        observed = "".join(_THREE_TO_ONE.get(rows[i]["component"], "X") for i in seq_ids)
        if seq_ids != list(range(1, len(sequence) + 1)) or observed != sequence:
            continue
        result[chain] = {
            index: {
                "polymer_seq_id": row["polymer_seq_id"],
                "author_residue_number": row["author_residue_number"],
                "insertion_code": row["insertion_code"],
                "expected_wt_aa": sequence[index - 1],
                "label_chain_id": label_chain,
            }
            for index, row in sorted(rows.items())
        }
    return result

def with_derived_chain_residue_crosswalk(spec: TargetSpec) -> TargetSpec:
    """Return a copy of TargetSpec with exact mmCIF-derived per-chain mappings."""
    derived = derive_chain_residue_crosswalk(spec)
    if not derived:
        raise TargetSpecError("no target chain had a unique exact polymer-sequence match")
    merged = {chain: dict(entries) for chain, entries in spec.chain_residue_crosswalk.items()}
    for chain, entries in derived.items():
        merged[chain] = entries
    return replace(spec, chain_residue_crosswalk=merged)


def _pdb_chain_residue_audits(spec: TargetSpec, model: Any) -> tuple[ChainResidueCoordinateAudit, ...]:
    """Best-effort PDB audit limited to explicitly crosswalked positions."""
    audits: list[ChainResidueCoordinateAudit] = []
    per_chain = {chain: dict(entries) for chain, entries in spec.chain_residue_crosswalk.items()}
    for index, (chain, resnum, icode, wt) in spec.residue_crosswalk.items():
        if index not in per_chain.setdefault(chain, {}):
            per_chain[chain][index] = ChainResidueCrosswalkEntry(None, resnum, icode, wt, None)
    for chain, entries in per_chain.items():
        if chain not in model:
            continue
        for index, entry in entries.items():
            aa = entry.expected_wt_aa
            if entry.author_residue_number is None:
                atoms, component, status, reason = (), None, "UNOBSERVED", "No author residue number is available."
            else:
                residue_id = (" ", entry.author_residue_number, entry.insertion_code or " ")
                residue = model[chain].child_dict.get(residue_id)
                if residue is None:
                    atoms, component, status, reason = (), None, "UNOBSERVED", "Mapped residue has no coordinate record."
                else:
                    component = str(residue.resname).upper()
                    atoms = tuple(sorted(
                        atom.get_name().strip() for atom in residue.get_atoms()
                        if str(getattr(atom, "element", "")).upper() not in {"H", "D"}
                    ))
                    expected = _expected_atoms(aa, component)
                    missing = tuple(sorted(set(expected) - set(atoms)))
                    if _THREE_TO_ONE.get(component) != aa:
                        status, reason = "AMBIGUOUS", "Coordinate component does not match expected WT."
                    elif not atoms:
                        status, reason = "UNOBSERVED", "No observed heavy atoms."
                    elif missing:
                        status, reason = "PARTIAL", "One or more expected standard heavy atoms are absent."
                    else:
                        status, reason = "COMPLETE", None
            expected = _expected_atoms(aa, component) if component else _EXPECTED_HEAVY_ATOMS[aa]
            missing = tuple(sorted(set(expected) - set(atoms)))
            audits.append(ChainResidueCoordinateAudit(
                spec.target_id, chain, index, aa, entry.polymer_seq_id,
                entry.label_chain_id, entry.author_residue_number, entry.insertion_code,
                component, atoms, expected, missing, status,
                "PASS" if status != "AMBIGUOUS" else "COMPONENT_MISMATCH",
                "explicit_chain_crosswalk_or_legacy_crosswalk", reason,
                spec.subunit_id_for_chain(chain),
            ))
    return tuple(audits)


def _descriptor_validation_error(descriptors: Mapping[str, Any]) -> str | None:
    missing = [
        key for key in M3_REQUIRED_STRUCTURAL_DESCRIPTORS
        if key not in descriptors or descriptors[key] in (None, "")
    ]
    if missing:
        return "MISSING_OR_NULL_M3_DESCRIPTORS:" + ",".join(missing)
    for key in M3_REQUIRED_STRUCTURAL_DESCRIPTORS:
        value = descriptors[key]
        if isinstance(value, bool):
            return f"INVALID_BOOLEAN_M3_DESCRIPTOR:{key}"
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return f"NONNUMERIC_M3_DESCRIPTOR:{key}"
        if not math.isfinite(numeric):
            return f"NONFINITE_M3_DESCRIPTOR:{key}"
    return None



def _mmcif_author_chain_sequences(path: Path) -> dict[str, tuple[str, ...]]:
    """Return full polymer-scheme sequences grouped by author chain.

    Values may contain multiple sequences if one author chain identifier maps
    ambiguously to distinct label-asym polymers; callers must treat that as
    unresolved instead of choosing one.
    """
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from Bio.SeqUtils import seq1

    data = MMCIF2Dict(str(path))
    columns = (
        "_pdbx_poly_seq_scheme.pdb_strand_id",
        "_pdbx_poly_seq_scheme.seq_id",
        "_pdbx_poly_seq_scheme.mon_id",
        "_pdbx_poly_seq_scheme.asym_id",
    )
    values = []
    for key in columns:
        value = data.get(key, [])
        values.append([value] if isinstance(value, str) else list(value))
    n = max((len(col) for col in values), default=0)
    if not n or any(len(col) != n for col in values):
        return {}

    rows: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for auth_chain, raw_seq_id, mon_id, label_chain in zip(*values):
        try:
            seq_id = int(raw_seq_id)
        except (TypeError, ValueError):
            continue
        rows.setdefault((str(auth_chain), str(label_chain)), []).append((seq_id, str(mon_id)))

    by_auth: dict[str, list[str]] = {}
    for (auth_chain, _label_chain), residues in rows.items():
        sequence = "".join(
            seq1(mon.upper(), custom_map={"MSE": "M", "SEC": "U", "PYL": "O"})
            for _seq_id, mon in sorted(residues)
        )
        by_auth.setdefault(auth_chain, []).append(sequence)
    return {chain: tuple(sorted(set(sequences))) for chain, sequences in by_auth.items()}


def _validate_target_chain_sequences(spec: TargetSpec) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Compare every target chain to the sequence of its assigned subunit."""
    path = Path(spec.structure_path)
    if path.suffix.lower() not in {".cif", ".mmcif"}:
        return (), (), tuple(spec.target_chains)
    try:
        by_auth = _mmcif_author_chain_sequences(path)
    except Exception:
        return (), (), tuple(spec.target_chains)
    matched, mismatched, unresolved = [], [], []
    for chain in spec.target_chains:
        candidates = by_auth.get(chain, ())
        expected_sequence = spec.sequence_for_chain(chain)
        if len(candidates) != 1:
            unresolved.append(chain)
        elif candidates[0] == expected_sequence:
            matched.append(chain)
        else:
            mismatched.append(chain)
    return tuple(matched), tuple(mismatched), tuple(unresolved)

def inspect_target_structure(spec: TargetSpec) -> TargetStructureInspection:
    """Verify the TargetSpec structure bytes, declared chains, and all mappings.

    This is target-structure validation, not evidence of peptide binding.
    Mapped residues are checked by exact author chain/number/insertion code
    and expected WT identity. An incomplete crosswalk is reported as PARTIAL,
    not silently completed by sequence alignment.
    """
    if not isinstance(spec, TargetSpec):
        raise TypeError("spec must be a TargetSpec")

    if spec.structure_path is None:
        return TargetStructureInspection(
            target_id=spec.target_id,
            status="SEQUENCE_ONLY",
            structure_path=None,
            expected_sha256=None,
            observed_sha256=None,
            structure_source_method=None,
            model_id=None,
            available_chains=(),
            missing_target_chains=(),
            missing_partner_chains=(),
            target_sequence_match_chains=(),
            target_sequence_mismatch_chains=(),
            target_sequence_unresolved_chains=(),
            crosswalk_entries=0,
            verified_crosswalk_entries=0,
            crosswalk_coverage=0.0,
            partner_context_available=False,
            reason="No structure supplied; structural validation and M3 descriptors are unavailable.",
            target_subunit_ids=tuple(subunit.subunit_id for subunit in spec.target_subunits),
        )

    try:
        observed_hash = spec.verify_structure_file()
    except (OSError, TargetSpecError) as exc:
        return TargetStructureInspection(
            target_id=spec.target_id,
            status="STRUCTURE_HASH_OR_FILE_FAIL",
            structure_path=str(spec.structure_path),
            expected_sha256=spec.structure_sha256,
            observed_sha256=None,
            structure_source_method=spec.structure_source_method,
            model_id=None,
            available_chains=(),
            missing_target_chains=tuple(spec.target_chains),
            missing_partner_chains=tuple(spec.partner_chains),
            target_sequence_match_chains=(),
            target_sequence_mismatch_chains=(),
            target_sequence_unresolved_chains=tuple(spec.target_chains),
            crosswalk_entries=len(spec.residue_crosswalk),
            verified_crosswalk_entries=0,
            crosswalk_coverage=0.0,
            partner_context_available=bool(spec.partner_chains),
            reason=f"{type(exc).__name__}:{exc}",
            target_subunit_ids=tuple(subunit.subunit_id for subunit in spec.target_subunits),
        )

    try:
        p6 = _load_p6_helpers()
        _structure, model = p6.load_structure(Path(spec.structure_path))
    except Exception as exc:
        return TargetStructureInspection(
            target_id=spec.target_id,
            status="STRUCTURE_PARSE_FAIL",
            structure_path=str(spec.structure_path),
            expected_sha256=spec.structure_sha256,
            observed_sha256=observed_hash,
            structure_source_method=spec.structure_source_method,
            model_id=None,
            available_chains=(),
            missing_target_chains=tuple(spec.target_chains),
            missing_partner_chains=tuple(spec.partner_chains),
            target_sequence_match_chains=(),
            target_sequence_mismatch_chains=(),
            target_sequence_unresolved_chains=tuple(spec.target_chains),
            crosswalk_entries=len(spec.residue_crosswalk),
            verified_crosswalk_entries=0,
            crosswalk_coverage=0.0,
            partner_context_available=bool(spec.partner_chains),
            reason=f"{type(exc).__name__}:{exc}",
            target_subunit_ids=tuple(subunit.subunit_id for subunit in spec.target_subunits),
        )

    available = tuple(sorted(str(chain_id) for chain_id in model.child_dict))
    available_set = set(available)
    missing_target = tuple(sorted(set(spec.target_chains) - available_set))
    missing_partner = tuple(sorted(set(spec.partner_chains) - available_set))
    sequence_matches, sequence_mismatches, sequence_unresolved = (
        _validate_target_chain_sequences(spec)
    )
    try:
        if Path(spec.structure_path).suffix.lower() in {".cif", ".mmcif"}:
            chain_audits = _mmcif_chain_residue_audits(spec, Path(spec.structure_path))
        else:
            chain_audits = _pdb_chain_residue_audits(spec, model)
    except Exception as exc:
        chain_audits = ()
        audit_error = f"CHAIN_RESIDUE_AUDIT_ERROR:{type(exc).__name__}:{exc}"
    else:
        audit_error = None

    verified = 0
    mapping_errors: list[str] = []
    for sequence_index, (author_chain, author_resnum, insertion_code, expected_wt) in spec.residue_crosswalk.items():
        if author_chain not in available_set:
            mapping_errors.append(f"CROSSWALK_CHAIN_MISSING:{sequence_index}:{author_chain}")
            continue
        try:
            residue = p6.get_residue_by_author_id(
                model[author_chain],
                {
                    "wt": expected_wt,
                    "chain": author_chain,
                    "position": author_resnum,
                    "icode": insertion_code or " ",
                    "mut": "A",
                },
            )
            observed_wt = p6.residue_one_letter(residue)
            expected_sequence = spec.sequence_for_chain(author_chain)
            if observed_wt != expected_sequence[sequence_index - 1]:
                mapping_errors.append(
                    f"CROSSWALK_SEQUENCE_MISMATCH:{author_chain}:{sequence_index}:"
                    f"{expected_sequence[sequence_index - 1]}:{observed_wt}"
                )
                continue
            verified += 1
        except Exception as exc:
            mapping_errors.append(
                f"CROSSWALK_RESIDUE_FAIL:{sequence_index}:{type(exc).__name__}:{exc}"
            )

    audit_by_key = {(a.chain_id, a.sequence_position_1based): a for a in chain_audits}
    for chain, entries in spec.chain_residue_crosswalk.items():
        for index, entry in entries.items():
            audit = audit_by_key.get((chain, index))
            if audit is None:
                mapping_errors.append(f"CHAIN_CROSSWALK_UNVERIFIABLE:{chain}:{index}")
                continue
            if audit.mapping_status != "PASS":
                mapping_errors.append(f"CHAIN_CROSSWALK_COMPONENT_MISMATCH:{chain}:{index}")
            if entry.polymer_seq_id is not None and audit.polymer_seq_id != entry.polymer_seq_id:
                mapping_errors.append(f"CHAIN_CROSSWALK_POLYMER_INDEX_MISMATCH:{chain}:{index}")
            if entry.label_chain_id is not None and audit.label_chain_id != entry.label_chain_id:
                mapping_errors.append(f"CHAIN_CROSSWALK_LABEL_CHAIN_MISMATCH:{chain}:{index}")
            if entry.author_residue_number is not None and audit.author_residue_number != entry.author_residue_number:
                mapping_errors.append(f"CHAIN_CROSSWALK_AUTHOR_NUMBER_MISMATCH:{chain}:{index}")

    if audit_error:
        mapping_errors.append(audit_error)

    chain_crosswalk_entries = sum(len(entries) for entries in spec.chain_residue_crosswalk.values())
    verified_chain_crosswalk_entries = 0
    for chain, entries in spec.chain_residue_crosswalk.items():
        for index, entry in entries.items():
            audit = audit_by_key.get((chain, index))
            if audit is not None and audit.mapping_status == "PASS":
                if (
                    (entry.polymer_seq_id is None or entry.polymer_seq_id == audit.polymer_seq_id)
                    and (entry.label_chain_id is None or entry.label_chain_id == audit.label_chain_id)
                    and (entry.author_residue_number is None or entry.author_residue_number == audit.author_residue_number)
                    and entry.expected_wt_aa == audit.expected_wt_aa
                ):
                    verified_chain_crosswalk_entries += 1

    if missing_target or missing_partner or mapping_errors or sequence_mismatches:
        status = "STRUCTURE_MAPPING_FAIL"
        reason_parts = []
        if missing_target:
            reason_parts.append(f"missing target chains: {missing_target}")
        if missing_partner:
            reason_parts.append(f"missing partner chains: {missing_partner}")
        if sequence_mismatches:
            reason_parts.append(
                f"target polymer sequence differs from its assigned subunit sequence for chains: {sequence_mismatches}"
            )
        if sequence_unresolved:
            reason_parts.append(
                f"target polymer sequence could not be fully reconciled for chains: {sequence_unresolved}"
            )
        reason_parts.extend(mapping_errors)
        reason = "; ".join(reason_parts)
    elif (
        spec.residue_crosswalk
        and verified == len(spec.residue_crosswalk)
        and len(spec.residue_crosswalk) == len(spec.target_sequence)
    ):
        status = "STRUCTURE_VALIDATION_PASS"
        reason = None
    elif spec.chain_residue_crosswalk:
        expected_chain_entries = sum(
            len(spec.sequence_for_chain(chain)) for chain in spec.target_chains
        )
        if (
            chain_crosswalk_entries == expected_chain_entries
            and verified_chain_crosswalk_entries == chain_crosswalk_entries
        ):
            status = "STRUCTURE_VALIDATION_CHAIN_CROSSWALK_PASS"
            reason = (
                "Every target sequence position has a verified mapping in each declared target-chain copy; "
                "coordinate completeness is reported separately per residue."
            )
        else:
            status = "STRUCTURE_VALIDATION_PARTIAL_CHAIN_CROSSWALK"
            reason = "Chain-specific sequence-to-structure mappings are valid but incomplete."
    elif spec.residue_crosswalk:
        status = "STRUCTURE_VALIDATION_PARTIAL_CROSSWALK"
        reason = (
            "All declared legacy crosswalk entries were verified, but the crosswalk "
            "does not cover the full target sequence."
            if verified == len(spec.residue_crosswalk)
            else "Some declared sequence positions failed structure mapping."
        )
    else:
        status = "STRUCTURE_CHAINS_PASS_MAPPING_PENDING"
        reason = "Declared chains exist, but no sequence-to-author-residue crosswalk was supplied."

    legacy_denominator = len(spec.target_sequence) if spec.target_sequence is not None else 0
    coverage = verified / legacy_denominator if legacy_denominator else 0.0
    expected_chain_entries = sum(len(spec.sequence_for_chain(chain)) for chain in spec.target_chains)
    chain_coverage = (
        verified_chain_crosswalk_entries / expected_chain_entries
        if expected_chain_entries else 0.0
    )
    return TargetStructureInspection(
        target_id=spec.target_id,
        status=status,
        structure_path=str(spec.structure_path),
        expected_sha256=spec.structure_sha256,
        observed_sha256=observed_hash,
        structure_source_method=spec.structure_source_method,
        model_id=str(model.id),
        available_chains=available,
        missing_target_chains=missing_target,
        missing_partner_chains=missing_partner,
        target_sequence_match_chains=sequence_matches,
        target_sequence_mismatch_chains=sequence_mismatches,
        target_sequence_unresolved_chains=sequence_unresolved,
        crosswalk_entries=len(spec.residue_crosswalk),
        verified_crosswalk_entries=verified,
        crosswalk_coverage=coverage,
        partner_context_available=bool(spec.partner_chains),
        reason=reason,
        chain_residue_audits=chain_audits,
        chain_crosswalk_entries=chain_crosswalk_entries,
        verified_chain_crosswalk_entries=verified_chain_crosswalk_entries,
        expected_chain_crosswalk_entries=expected_chain_entries,
        chain_crosswalk_coverage=chain_coverage,
        target_subunit_ids=tuple(subunit.subunit_id for subunit in spec.target_subunits),
    )


def resolve_target_residue(
    spec: TargetSpec,
    sequence_position_1based: int,
    *,
    expected_wt_aa: str | None = None,
    chain_id: str | None = None,
) -> TargetResidueResolution:
    """Resolve one target sequence position through the explicit crosswalk."""
    if isinstance(sequence_position_1based, bool) or not isinstance(sequence_position_1based, int):
        raise ValueError("sequence_position_1based must be an integer")
    if chain_id is None and spec.is_heteromeric:
        return TargetResidueResolution(
            spec.target_id, "CHAIN_REQUIRED_FOR_HETEROMER", sequence_position_1based,
            None, None, None, None, None,
            "Heteromeric targets have subunit-local sequence positions; specify chain_id.",
        )
    if chain_id is not None:
        chain_id = str(chain_id).strip()
        if chain_id not in spec.target_chains:
            return TargetResidueResolution(
                spec.target_id, "NON_TARGET_CHAIN", sequence_position_1based,
                None, chain_id, None, None, None,
                "Requested chain is not a declared target chain.",
            )
        sequence = spec.sequence_for_chain(chain_id)
    elif spec.target_sequence is not None:
        sequence = spec.target_sequence
    elif spec.target_subunits and len({s.sequence for s in spec.target_subunits}) == 1:
        sequence = spec.target_subunits[0].sequence
    else:
        return TargetResidueResolution(
            spec.target_id, "CHAIN_REQUIRED_FOR_HETEROMER", sequence_position_1based,
            None, None, None, None, None,
            "A chain_id is required to choose the correct subunit sequence.",
        )
    if sequence_position_1based < 1 or sequence_position_1based > len(sequence):
        raise ValueError("sequence position is outside the selected subunit sequence")
    observed_expected = sequence[sequence_position_1based - 1]
    if expected_wt_aa is not None and expected_wt_aa.strip().upper() != observed_expected:
        return TargetResidueResolution(
            spec.target_id, "WT_SEQUENCE_MISMATCH", sequence_position_1based,
            observed_expected, None, None, None, None,
            f"Requested WT {expected_wt_aa!r} does not match TargetSpec residue {observed_expected!r}.",
        )
    chain = None
    author_resnum = None
    icode = ""
    mapped_wt = observed_expected
    if chain_id is not None:
        chain_id = str(chain_id).strip()
        entry = spec.chain_residue_crosswalk.get(chain_id, {}).get(sequence_position_1based)
        if entry is not None:
            chain, author_resnum, icode, mapped_wt = (
                chain_id, entry.author_residue_number, entry.insertion_code, entry.expected_wt_aa
            )
            if author_resnum is None:
                return TargetResidueResolution(
                    spec.target_id, "AUTHOR_RESIDUE_UNAVAILABLE", sequence_position_1based,
                    observed_expected, chain, None, icode, None,
                    "This chain has polymer-sequence correspondence but no author residue number; coordinate lookup is unavailable.",
                )
        else:
            legacy = spec.residue_crosswalk.get(sequence_position_1based)
            if legacy is not None and legacy[0] == chain_id:
                chain, author_resnum, icode, mapped_wt = legacy
    else:
        candidates = [
            (candidate_chain, entry)
            for candidate_chain, entries in spec.chain_residue_crosswalk.items()
            if (entry := entries.get(sequence_position_1based)) is not None
            and entry.author_residue_number is not None
        ]
        if len(candidates) == 1:
            chain, entry = candidates[0]
            author_resnum, icode, mapped_wt = (
                entry.author_residue_number, entry.insertion_code, entry.expected_wt_aa
            )
        elif len(candidates) > 1:
            return TargetResidueResolution(
                spec.target_id, "AMBIGUOUS_CHAIN_MAPPING", sequence_position_1based,
                observed_expected, None, None, None, None,
                "Multiple target-chain copies have author mappings; specify chain_id explicitly.",
            )
        else:
            legacy = spec.residue_crosswalk.get(sequence_position_1based)
            if legacy is not None:
                chain, author_resnum, icode, mapped_wt = legacy
    if chain is None or author_resnum is None:
        return TargetResidueResolution(
            spec.target_id, "MAPPING_NOT_PROVIDED", sequence_position_1based,
            observed_expected, chain, author_resnum, icode, mapped_wt,
            "No usable author-residue crosswalk exists for this sequence position and chain.",
        )
    if mapped_wt != observed_expected:
        return TargetResidueResolution(
            spec.target_id, "CROSSWALK_WT_MISMATCH", sequence_position_1based,
            observed_expected, chain, author_resnum, icode, mapped_wt,
            "TargetSpec crosswalk WT does not match the selected subunit sequence.",
        )
    if spec.structure_path is None:
        return TargetResidueResolution(
            spec.target_id, "NO_STRUCTURE", sequence_position_1based,
            observed_expected, chain, author_resnum, icode, None,
            "A crosswalk cannot be resolved without a structure file.",
        )
    try:
        spec.verify_structure_file()
        p6 = _load_p6_helpers()
        _structure, model = p6.load_structure(Path(spec.structure_path))
        residue = p6.get_residue_by_author_id(
            model[chain],
            {"wt": mapped_wt, "chain": chain, "position": author_resnum,
             "icode": icode or " ", "mut": "A"},
        )
        observed_wt = p6.residue_one_letter(residue)
    except Exception as exc:
        return TargetResidueResolution(
            spec.target_id, "MAPPING_VALIDATION_FAIL", sequence_position_1based,
            observed_expected, chain, author_resnum, icode, None,
            f"{type(exc).__name__}:{exc}",
        )
    return TargetResidueResolution(
        spec.target_id, "MAPPING_PASS", sequence_position_1based,
        observed_expected, chain, author_resnum, icode, observed_wt, None,
        spec.subunit_id_for_chain(chain),
    )


def verify_target_mutation_receipt(
    spec: TargetSpec,
    *,
    receipt: Mapping[str, Any] | None,
    candidate_record: Mapping[str, Any] | None,
    sequence_position_1based: int,
) -> dict[str, Any]:
    """Bridge TargetSpec identity to the existing Stage 1 receipt verifier.

    The caller must provide the existing Stage 1 candidate identity record and
    receipt. This function does not synthesize a receipt or invent ``raw_id``.
    """
    if not spec.partner_chains:
        return {
            "valid": False, "status": "ABSTAIN",
            "error_code": "TARGET_HAS_NO_PARTNER_CHAINS",
            "reason": "TargetSpec has no partner chains; interface receipt verification is not applicable.",
        }
    if not isinstance(candidate_record, Mapping):
        return {
            "valid": False, "status": "ABSTAIN",
            "error_code": "STAGE1_CANDIDATE_IDENTITY_MISSING",
            "reason": "An explicit Stage 1 candidate identity record is required.",
        }
    requested_chain = candidate_record.get("author_chain")
    resolved = resolve_target_residue(
        spec, sequence_position_1based,
        chain_id=str(requested_chain) if requested_chain not in (None, "") else None,
    )
    if resolved.status != "MAPPING_PASS":
        return {
            "valid": False, "status": "ABSTAIN",
            "error_code": resolved.status,
            "reason": resolved.reason,
        }

    required_candidate = {
        "source_structure_path": str(spec.structure_path),
        "structure_sha256": spec.structure_sha256,
        "target_chains": list(spec.target_chains),
        "partner_chains": list(spec.partner_chains),
        "author_chain": resolved.author_chain,
        "author_residue_number": resolved.author_residue_number,
        "author_insertion_code": resolved.insertion_code or "",
        "wt_aa": resolved.observed_wt_aa,
    }
    for key, expected in required_candidate.items():
        observed = candidate_record.get(key)
        if key == "source_structure_path" and observed is not None:
            observed = str(Path(str(observed)).expanduser().resolve())
            expected = str(Path(str(expected)).expanduser().resolve())
        if key in {"target_chains", "partner_chains"} and observed is not None:
            observed = list(observed)
        if key == "structure_sha256" and isinstance(observed, str):
            observed = observed.lower()
        if key == "author_insertion_code" and observed is None:
            observed = ""
        if observed != expected:
            return {
                "valid": False, "status": "ABSTAIN",
                "error_code": f"TARGETSPEC_CANDIDATE_MISMATCH:{key}",
                "reason": f"Candidate identity field {key!r} does not match TargetSpec.",
            }

    try:
        gate = _load_stage1_gate()
        verified = gate.verify_structural_validation_receipt(
            dict(receipt) if isinstance(receipt, Mapping) else None,
            dict(candidate_record),
        )
    except Exception as exc:
        return {
            "valid": False, "status": "ABSTAIN",
            "error_code": "STAGE1_VERIFIER_ERROR",
            "reason": f"{type(exc).__name__}:{exc}",
        }
    return verified


def extract_target_mutation_features(
    spec: TargetSpec,
    *,
    sequence_position_1based: int,
    receipt: Mapping[str, Any] | None,
    candidate_record: Mapping[str, Any] | None,
) -> TargetMutationStructureResult:
    """Extract established P6 interface descriptors after Stage 1 PASS.

    This is applicable only to a structure with both target and partner chains
    and a crosswalked target residue. Target-only structures (for example a
    homomeric target reference without a peptide/partner chain) are valid
    structure references but cannot produce peptide-interface descriptors.
    """
    common = {
        "target_id": spec.target_id,
        "sequence_position_1based": sequence_position_1based,
        "structure_sha256": spec.structure_sha256,
        "structure_source_method": spec.structure_source_method,
        "target_chains": spec.target_chains,
        "partner_chains": spec.partner_chains,
    }
    if spec.structure_path is None:
        return TargetMutationStructureResult(
            **common, status="M3_ABSTAIN_NO_STRUCTURE", mutation_id=None,
            receipt_status="NOT_CHECKED", receipt_error_code=None,
            descriptor_sha256=None, descriptors=None, residue_resolution=None,
            reason="No structure supplied.",
        )
    if not spec.partner_chains:
        return TargetMutationStructureResult(
            **common, status="M3_ABSTAIN_NO_PARTNER_CHAINS", mutation_id=None,
            receipt_status="NOT_APPLICABLE",
            receipt_error_code="TARGET_HAS_NO_PARTNER_CHAINS",
            descriptor_sha256=None, descriptors=None, residue_resolution=None,
            reason="Target structure has no declared partner chains; interface descriptors cannot be computed.",
        )

    requested_chain = candidate_record.get("author_chain") if isinstance(candidate_record, Mapping) else None
    resolution = resolve_target_residue(
        spec, sequence_position_1based,
        chain_id=str(requested_chain) if requested_chain not in (None, "") else None,
    )
    mutation_id = str(candidate_record.get("raw_id")) if candidate_record else None
    if resolution.status != "MAPPING_PASS":
        return TargetMutationStructureResult(
            **common, status="M3_ABSTAIN_RESIDUE_MAPPING", mutation_id=mutation_id,
            receipt_status="NOT_CHECKED", receipt_error_code=resolution.status,
            descriptor_sha256=None, descriptors=None, residue_resolution=resolution,
            reason=resolution.reason,
        )

    gate_result = verify_target_mutation_receipt(
        spec,
        receipt=receipt,
        candidate_record=candidate_record,
        sequence_position_1based=sequence_position_1based,
    )
    if not gate_result.get("valid") or gate_result.get("status") != "PASS":
        return TargetMutationStructureResult(
            **common, status="M3_ABSTAIN_INVALID_RECEIPT", mutation_id=mutation_id,
            receipt_status=str(gate_result.get("status", "ABSTAIN")),
            receipt_error_code=gate_result.get("error_code"),
            descriptor_sha256=None, descriptors=None, residue_resolution=resolution,
            reason=str(gate_result.get("reason", "Stage 1 receipt did not PASS.")),
        )

    try:
        p6 = _load_p6_helpers()
        _structure, model = p6.load_structure(Path(spec.structure_path))
        mutation = {
            "wt": resolution.observed_wt_aa,
            "mut": str(candidate_record.get("mut_aa", candidate_record.get("mut", ""))).upper(),
            "chain": resolution.author_chain,
            "position": resolution.author_residue_number,
            "icode": resolution.insertion_code or " ",
        }
        if len(mutation["mut"]) != 1 or mutation["mut"] not in set("ACDEFGHIKLMNPQRSTVWY"):
            raise ValueError("MUTANT_AA_INVALID")
        if mutation["mut"] == mutation["wt"]:
            raise ValueError("MUTATION_IS_IDENTITY")
        structure_inspection = inspect_target_structure(spec)
        site_audit = next((
            audit for audit in structure_inspection.chain_residue_audits
            if audit.chain_id == resolution.author_chain
            and audit.sequence_position_1based == sequence_position_1based
        ), None)
        if site_audit is not None and site_audit.coordinate_status != "COMPLETE":
            return TargetMutationStructureResult(
                **common, status="M3_ABSTAIN_INCOMPLETE_TARGET_RESIDUE", mutation_id=mutation_id,
                receipt_status="PASS",
                receipt_error_code=f"TARGET_RESIDUE_COORDINATES_{site_audit.coordinate_status}",
                descriptor_sha256=None, descriptors=None, residue_resolution=resolution,
                reason=(site_audit.reason or "Mutation-site residue does not have a complete heavy-atom inventory."),
            )
        descriptors = p6.calculate_structural_features(
            model,
            mutation,
            list(spec.target_chains),
            list(spec.partner_chains),
        )
        descriptor_error = _descriptor_validation_error(descriptors)
        if descriptor_error is not None:
            return TargetMutationStructureResult(
                **common, status="M3_ABSTAIN_INCOMPLETE_FEATURES", mutation_id=mutation_id,
                receipt_status="PASS", receipt_error_code=descriptor_error,
                descriptor_sha256=None, descriptors=descriptors,
                residue_resolution=resolution, reason=descriptor_error,
            )
        descriptor_digest = hashlib.sha256(
            __import__("json").dumps(
                descriptors, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        ).hexdigest()
    except Exception as exc:
        return TargetMutationStructureResult(
            **common, status="M3_ABSTAIN_FEATURE_EXTRACTION", mutation_id=mutation_id,
            receipt_status="PASS", receipt_error_code=None,
            descriptor_sha256=None, descriptors=None, residue_resolution=resolution,
            reason=f"{type(exc).__name__}:{exc}",
        )

    return TargetMutationStructureResult(
        **common, status="STRUCTURAL_FEATURES_PASS", mutation_id=mutation_id,
        receipt_status="PASS", receipt_error_code=None,
        descriptor_sha256=descriptor_digest, descriptors=descriptors,
        residue_resolution=resolution, reason=None,
    )

