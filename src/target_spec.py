"""Target-agnostic, dependency-free target and structure metadata contract.

This module deliberately contains no target-specific identifiers, sequences,
chain IDs, residue numbers, or biological assumptions.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


CANONICAL_AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
STRUCTURE_SOURCE_METHODS = frozenset({"experimental", "predicted", "docked", "refined"})
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class TargetSpecError(ValueError):
    """Raised when a TargetSpec violates its schema or invariants."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file, streaming it to avoid large reads."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_chain_tuple(value: Any, field_name: str, *, required: bool) -> tuple[str, ...]:
    if isinstance(value, str) or value is None:
        raise TargetSpecError(f"{field_name} must be a tuple/list of chain identifiers")
    try:
        items = tuple(value)
    except TypeError as exc:
        raise TargetSpecError(f"{field_name} must be iterable") from exc

    normalized: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise TargetSpecError(f"{field_name} entries must be strings")
        chain_id = item.strip()
        if not chain_id:
            raise TargetSpecError(f"{field_name} cannot contain blank chain identifiers")
        if chain_id in normalized:
            raise TargetSpecError(f"{field_name} contains duplicate chain {chain_id!r}")
        normalized.append(chain_id)

    if required and not normalized:
        raise TargetSpecError(f"{field_name} must contain at least one chain")
    return tuple(normalized)


def _normalize_sequence(value: Any) -> str:
    if not isinstance(value, str):
        raise TargetSpecError("target_sequence must be a string")
    sequence = "".join(value.split()).upper()
    if not sequence:
        raise TargetSpecError("target_sequence cannot be empty")
    invalid = sorted(set(sequence) - CANONICAL_AA20)
    if invalid:
        raise TargetSpecError(
            "target_sequence contains noncanonical or invalid amino-acid symbols: "
            + ", ".join(invalid)
        )
    return sequence


def _normalize_crosswalk(
    value: Any,
    sequence: str,
    target_chains: tuple[str, ...],
) -> dict[int, tuple[str, int, str, str]]:
    if not isinstance(value, Mapping):
        raise TargetSpecError("residue_crosswalk must be a mapping")

    result: dict[int, tuple[str, int, str, str]] = {}
    seen_coordinates: set[tuple[str, int, str]] = set()

    for raw_index, raw_entry in value.items():
        if isinstance(raw_index, bool) or not isinstance(raw_index, int):
            raise TargetSpecError("residue_crosswalk keys must be integer 1-based sequence indices")
        index = raw_index
        if index < 1 or index > len(sequence):
            raise TargetSpecError(
                f"residue_crosswalk index {index} is outside 1..{len(sequence)}"
            )
        if isinstance(raw_entry, (str, bytes)):
            raise TargetSpecError(f"crosswalk entry at {index} must contain four fields")
        try:
            entry = tuple(raw_entry)
        except TypeError as exc:
            raise TargetSpecError(f"crosswalk entry at {index} must be iterable") from exc
        if len(entry) != 4:
            raise TargetSpecError(f"crosswalk entry at {index} must contain four fields")

        author_chain, author_resnum, insertion_code, expected_wt = entry
        if not isinstance(author_chain, str) or not author_chain.strip():
            raise TargetSpecError(f"crosswalk author chain at {index} must be nonblank")
        author_chain = author_chain.strip()
        if author_chain not in target_chains:
            raise TargetSpecError(
                f"crosswalk author chain {author_chain!r} at {index} is not a target chain"
            )
        if isinstance(author_resnum, bool) or not isinstance(author_resnum, int):
            raise TargetSpecError(f"crosswalk author residue number at {index} must be an integer")
        if not isinstance(insertion_code, str):
            raise TargetSpecError(f"crosswalk insertion code at {index} must be a string")
        insertion_code = insertion_code.strip()
        if insertion_code in {".", "?", "None", "nan", "NaN"}:
            insertion_code = ""
        if not isinstance(expected_wt, str) or len(expected_wt.strip()) != 1:
            raise TargetSpecError(f"crosswalk expected WT at {index} must be one amino-acid letter")
        expected_wt = expected_wt.strip().upper()
        if expected_wt not in CANONICAL_AA20:
            raise TargetSpecError(f"crosswalk expected WT at {index} is noncanonical")
        actual_wt = sequence[index - 1]
        if expected_wt != actual_wt:
            raise TargetSpecError(
                f"crosswalk WT mismatch at sequence index {index}: "
                f"target has {actual_wt}, structure mapping claims {expected_wt}"
            )

        coordinate_key = (author_chain, author_resnum, insertion_code)
        if coordinate_key in seen_coordinates:
            raise TargetSpecError(
                "multiple sequence indices map to the same author coordinate "
                f"{coordinate_key!r}"
            )
        seen_coordinates.add(coordinate_key)
        result[index] = (author_chain, author_resnum, insertion_code, expected_wt)

    return dict(sorted(result.items()))


def _validate_json_object(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TargetSpecError("structural_constraints must be a dict-like mapping")
    copied = copy.deepcopy(dict(value))
    for key in copied:
        if not isinstance(key, str) or not key.strip():
            raise TargetSpecError("structural_constraints keys must be nonblank strings")
    try:
        json.dumps(copied, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TargetSpecError("structural_constraints must contain JSON-serializable values") from exc
    return copied


@dataclass(frozen=True, slots=True)
class ChainResidueCrosswalkEntry:
    """One sequence-position mapping for one author-chain copy.

    ``polymer_seq_id`` is the mmCIF label/polymer sequence index.
    ``author_residue_number`` is nullable because some mmCIF polymer-scheme
    rows have no author numbering (``?``), and because a polymer residue may
    be present in the sequence but absent from the coordinate model.
    """

    polymer_seq_id: int | None
    author_residue_number: int | None
    insertion_code: str
    expected_wt_aa: str
    label_chain_id: str | None = None


def _optional_int(
    value: Any, field_name: str, sequence_index: int, *, positive: bool = False
) -> int | None:
    if value is None or (isinstance(value, str) and value.strip() in {"", ".", "?", "None", "nan", "NaN"}):
        return None
    if isinstance(value, bool):
        raise TargetSpecError(f"{field_name} at {sequence_index} must be an integer or None")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise TargetSpecError(f"{field_name} at {sequence_index} must be an integer or None") from exc
    if positive and parsed < 1:
        raise TargetSpecError(f"{field_name} at {sequence_index} must be positive")
    return parsed

def _normalize_chain_residue_crosswalk(
    value: Any, sequence_by_chain: Mapping[str, str]
) -> dict[str, dict[int, ChainResidueCrosswalkEntry]]:
    """Validate a chain -> 1-based subunit-sequence position -> mapping contract."""
    if not isinstance(value, Mapping):
        raise TargetSpecError("chain_residue_crosswalk must be a mapping by target chain")
    result: dict[str, dict[int, ChainResidueCrosswalkEntry]] = {}
    for raw_chain, raw_entries in value.items():
        if not isinstance(raw_chain, str) or not raw_chain.strip():
            raise TargetSpecError("chain_residue_crosswalk chain keys must be nonblank strings")
        chain = raw_chain.strip()
        if chain not in sequence_by_chain:
            raise TargetSpecError(f"chain_residue_crosswalk contains non-target chain {chain!r}")
        sequence = sequence_by_chain[chain]
        if not isinstance(raw_entries, Mapping):
            raise TargetSpecError(f"chain_residue_crosswalk[{chain!r}] must be a position mapping")
        by_position: dict[int, ChainResidueCrosswalkEntry] = {}
        seen_polymer: set[tuple[str | None, int]] = set()
        seen_author: set[tuple[int, str]] = set()
        for raw_index, raw_entry in raw_entries.items():
            if isinstance(raw_index, bool) or not isinstance(raw_index, int):
                raise TargetSpecError("chain_residue_crosswalk position keys must be integer 1-based indices")
            index = raw_index
            if index < 1 or index > len(sequence):
                raise TargetSpecError(f"chain_residue_crosswalk index {index} is outside 1..{len(sequence)}")
            if isinstance(raw_entry, ChainResidueCrosswalkEntry):
                raw_entry = {
                    "polymer_seq_id": raw_entry.polymer_seq_id,
                    "author_residue_number": raw_entry.author_residue_number,
                    "insertion_code": raw_entry.insertion_code,
                    "expected_wt_aa": raw_entry.expected_wt_aa,
                    "label_chain_id": raw_entry.label_chain_id,
                }
            if not isinstance(raw_entry, Mapping):
                raise TargetSpecError(f"chain mapping at {chain}:{index} must be a mapping")
            polymer_seq_id = _optional_int(
                raw_entry.get("polymer_seq_id"), "polymer_seq_id", index, positive=True
            )
            author_residue_number = _optional_int(
                raw_entry.get("author_residue_number"), "author_residue_number", index
            )
            if polymer_seq_id is None and author_residue_number is None:
                raise TargetSpecError(
                    f"chain mapping at {chain}:{index} needs polymer_seq_id or author_residue_number"
                )
            insertion_code = raw_entry.get("insertion_code", "")
            if insertion_code is None:
                insertion_code = ""
            if not isinstance(insertion_code, str):
                raise TargetSpecError(f"insertion_code at {chain}:{index} must be a string")
            insertion_code = insertion_code.strip()
            if insertion_code in {".", "?", "None", "nan", "NaN"}:
                insertion_code = ""
            expected_wt = raw_entry.get("expected_wt_aa")
            if not isinstance(expected_wt, str) or len(expected_wt.strip()) != 1:
                raise TargetSpecError(f"expected_wt_aa at {chain}:{index} must be one amino-acid letter")
            expected_wt = expected_wt.strip().upper()
            if expected_wt not in CANONICAL_AA20 or expected_wt != sequence[index - 1]:
                raise TargetSpecError(
                    f"expected_wt_aa at {chain}:{index} must match the target sequence ({sequence[index - 1]})"
                )
            label_chain_id = raw_entry.get("label_chain_id")
            if label_chain_id is not None:
                if not isinstance(label_chain_id, str):
                    raise TargetSpecError(f"label_chain_id at {chain}:{index} must be a string or None")
                label_chain_id = label_chain_id.strip()
                if label_chain_id in {"", ".", "?", "None", "nan", "NaN"}:
                    label_chain_id = None
            if polymer_seq_id is not None:
                key = (label_chain_id, polymer_seq_id)
                if key in seen_polymer:
                    raise TargetSpecError(f"duplicate polymer coordinate in chain {chain}: {key!r}")
                seen_polymer.add(key)
            if author_residue_number is not None:
                key = (author_residue_number, insertion_code)
                if key in seen_author:
                    raise TargetSpecError(f"duplicate author coordinate in chain {chain}: {key!r}")
                seen_author.add(key)
            by_position[index] = ChainResidueCrosswalkEntry(
                polymer_seq_id=polymer_seq_id,
                author_residue_number=author_residue_number,
                insertion_code=insertion_code,
                expected_wt_aa=expected_wt,
                label_chain_id=label_chain_id,
            )
        result[chain] = dict(sorted(by_position.items()))
    return {chain: result[chain] for chain in sorted(result)}


@dataclass(frozen=True, slots=True)
class TargetSubunitSpec:
    """One distinct target subunit sequence and its author-chain copies.

    A subunit may occur in multiple identical chain copies (for example a
    homodimer). Different subunits may have different sequences (heteromer).
    Sequence positions are 1-based independently within each subunit.
    """

    subunit_id: str
    sequence: str
    chain_ids: tuple[str, ...]
    sequence_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.subunit_id, str) or not self.subunit_id.strip():
            raise TargetSpecError("subunit_id must be a nonblank string")
        object.__setattr__(self, "subunit_id", self.subunit_id.strip())
        sequence = _normalize_sequence(self.sequence)
        object.__setattr__(self, "sequence", sequence)
        expected_hash = hashlib.sha256(sequence.encode("ascii")).hexdigest()
        if self.sequence_sha256 is not None:
            if not isinstance(self.sequence_sha256, str) or not _SHA256_RE.fullmatch(self.sequence_sha256.strip()):
                raise TargetSpecError("subunit sequence_sha256 must be a 64-character hexadecimal SHA-256")
            if self.sequence_sha256.strip().lower() != expected_hash:
                raise TargetSpecError("subunit sequence_sha256 does not match its sequence")
        object.__setattr__(self, "sequence_sha256", expected_hash)
        chains = _normalize_chain_tuple(self.chain_ids, "subunit chain_ids", required=True)
        object.__setattr__(self, "chain_ids", chains)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subunit_id": self.subunit_id,
            "sequence": self.sequence,
            "sequence_sha256": self.sequence_sha256,
            "chain_ids": list(self.chain_ids),
        }


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """Validated target protein assembly and optional structural context.

    Legacy/v1/v2 specs use one ``target_sequence`` for all target chains.
    V3 specs may instead set ``target_sequence=None`` and provide
    ``target_subunits``. Each subunit owns a sequence and one or more identical
    author-chain copies. ``target_chains`` must be exactly the disjoint union
    of the subunit chain IDs.

    ``chain_residue_crosswalk`` positions are 1-based within the corresponding
    subunit sequence. For heteromers, callers must identify the author chain
    when resolving a sequence position because positions are subunit-local.
    """

    target_id: str
    target_sequence: str | None = None
    structure_path: Path | None = None
    structure_sha256: str | None = None
    structure_source_method: str | None = None
    target_chains: tuple[str, ...] = field(default_factory=tuple)
    partner_chains: tuple[str, ...] = field(default_factory=tuple)
    residue_crosswalk: dict[int, tuple[str, int, str, str]] = field(default_factory=dict)
    chain_residue_crosswalk: dict[str, dict[int, ChainResidueCrosswalkEntry]] = field(default_factory=dict)
    binding_region: tuple[int, int] | None = None
    structural_constraints: dict[str, Any] = field(default_factory=dict)
    target_subunits: tuple[TargetSubunitSpec, ...] = field(default_factory=tuple)
    binding_regions: dict[str, tuple[int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.target_id, str) or not self.target_id.strip():
            raise TargetSpecError("target_id must be a nonblank string")
        object.__setattr__(self, "target_id", self.target_id.strip())

        # Parse v3 subunit definitions first so target_chains may be inferred.
        subunits_raw = self.target_subunits
        if isinstance(subunits_raw, (str, bytes)) or subunits_raw is None:
            raise TargetSpecError("target_subunits must be a sequence of TargetSubunitSpec records")
        try:
            subunit_items = tuple(subunits_raw)
        except TypeError as exc:
            raise TargetSpecError("target_subunits must be iterable") from exc
        subunits: list[TargetSubunitSpec] = []
        for item in subunit_items:
            if isinstance(item, TargetSubunitSpec):
                subunit = item
            elif isinstance(item, Mapping):
                subunit = TargetSubunitSpec(
                    subunit_id=item.get("subunit_id"),
                    sequence=item.get("sequence"),
                    chain_ids=item.get("chain_ids", ()),
                    sequence_sha256=item.get("sequence_sha256"),
                )
            else:
                raise TargetSpecError("target_subunits entries must be TargetSubunitSpec or mappings")
            if any(existing.subunit_id == subunit.subunit_id for existing in subunits):
                raise TargetSpecError(f"duplicate target subunit ID {subunit.subunit_id!r}")
            subunits.append(subunit)

        subunit_chain_owner: dict[str, str] = {}
        for subunit in subunits:
            for chain in subunit.chain_ids:
                if chain in subunit_chain_owner:
                    raise TargetSpecError(
                        f"target chain {chain!r} assigned to multiple subunits: "
                        f"{subunit_chain_owner[chain]!r} and {subunit.subunit_id!r}"
                    )
                subunit_chain_owner[chain] = subunit.subunit_id

        raw_target_chains = self.target_chains
        if subunits and (raw_target_chains == () or raw_target_chains == []):
            target_chains = tuple(chain for subunit in subunits for chain in subunit.chain_ids)
        else:
            target_chains = _normalize_chain_tuple(raw_target_chains, "target_chains", required=True)
        if subunits:
            if set(target_chains) != set(subunit_chain_owner):
                raise TargetSpecError(
                    "target_chains must exactly match the disjoint union of target_subunits chain_ids"
                )
            if len(target_chains) != len(subunit_chain_owner):
                raise TargetSpecError("target_subunits do not provide a one-to-one target-chain partition")
            ordered_subunits = tuple(subunits)
            sequence_values = {subunit.sequence for subunit in ordered_subunits}
            if self.target_sequence is None:
                # Keep the v2 convenience accessor for homomers; genuinely
                # heteromeric specs deliberately have no single target sequence.
                sequence = next(iter(sequence_values)) if len(sequence_values) == 1 else None
            else:
                sequence = _normalize_sequence(self.target_sequence)
                if len(sequence_values) != 1 or sequence not in sequence_values:
                    raise TargetSpecError(
                        "target_sequence must be None for heteromeric assemblies; use target_subunits"
                    )
            object.__setattr__(self, "target_subunits", ordered_subunits)
            object.__setattr__(self, "target_sequence", sequence)
        else:
            sequence = _normalize_sequence(self.target_sequence)
            object.__setattr__(self, "target_sequence", sequence)
            object.__setattr__(self, "target_subunits", ())
        object.__setattr__(self, "target_chains", target_chains)

        sequence_by_chain = self.sequence_by_chain
        partner_chains = _normalize_chain_tuple(self.partner_chains, "partner_chains", required=False)
        overlap = set(target_chains).intersection(partner_chains)
        if overlap:
            raise TargetSpecError(
                "target_chains and partner_chains must be disjoint; overlap: "
                + ", ".join(sorted(overlap))
            )
        object.__setattr__(self, "partner_chains", partner_chains)

        path = self.structure_path
        file_hash = self.structure_sha256
        source_method = self.structure_source_method
        provenance_presence = (path is not None, file_hash is not None, source_method is not None)
        if any(provenance_presence) and not all(provenance_presence):
            raise TargetSpecError(
                "structure_path, structure_sha256, and structure_source_method must be supplied together"
            )
        if all(provenance_presence):
            if not isinstance(path, Path):
                raise TargetSpecError("structure_path must be pathlib.Path or None")
            if not isinstance(file_hash, str) or not _SHA256_RE.fullmatch(file_hash.strip()):
                raise TargetSpecError("structure_sha256 must be a 64-character hexadecimal SHA-256")
            if not isinstance(source_method, str) or source_method not in STRUCTURE_SOURCE_METHODS:
                raise TargetSpecError(
                    "structure_source_method must be one of: "
                    + ", ".join(sorted(STRUCTURE_SOURCE_METHODS))
                )
            object.__setattr__(self, "structure_sha256", file_hash.strip().lower())
        object.__setattr__(self, "structure_path", path)

        if self.residue_crosswalk and sequence is None:
            raise TargetSpecError(
                "legacy residue_crosswalk is only valid for single-sequence targets; "
                "use chain_residue_crosswalk for heteromeric subunits"
            )
        crosswalk = _normalize_crosswalk(self.residue_crosswalk, sequence, target_chains) if sequence else {}
        if crosswalk and path is None:
            raise TargetSpecError("residue_crosswalk cannot be supplied without a structure file")
        object.__setattr__(self, "residue_crosswalk", crosswalk)

        chain_crosswalk = _normalize_chain_residue_crosswalk(
            self.chain_residue_crosswalk, sequence_by_chain
        )
        if chain_crosswalk and path is None:
            raise TargetSpecError("chain_residue_crosswalk cannot be supplied without a structure file")
        for index, (legacy_chain, legacy_resnum, legacy_icode, legacy_wt) in crosswalk.items():
            explicit = chain_crosswalk.get(legacy_chain, {}).get(index)
            if explicit is not None:
                if (
                    explicit.expected_wt_aa != legacy_wt
                    or explicit.author_residue_number != legacy_resnum
                    or explicit.insertion_code != legacy_icode
                ):
                    raise TargetSpecError(
                        f"legacy and chain-specific crosswalks conflict at {legacy_chain}:{index}"
                    )
        object.__setattr__(self, "chain_residue_crosswalk", chain_crosswalk)

        if self.binding_region is not None and sequence is None:
            raise TargetSpecError(
                "binding_region is ambiguous for a heteromer; use binding_regions keyed by subunit_id"
            )
        region = self.binding_region
        if region is not None:
            if isinstance(region, (str, bytes)):
                raise TargetSpecError("binding_region must be a two-integer tuple")
            try:
                region_tuple = tuple(region)
            except TypeError as exc:
                raise TargetSpecError("binding_region must be a two-integer tuple") from exc
            if len(region_tuple) != 2:
                raise TargetSpecError("binding_region must contain exactly start and end")
            start, end = region_tuple
            if any(isinstance(x, bool) or not isinstance(x, int) for x in (start, end)):
                raise TargetSpecError("binding_region coordinates must be integers")
            if start < 1 or end < start or end > len(sequence):
                raise TargetSpecError(
                    f"binding_region must be an inclusive 1-based interval within 1..{len(sequence)}"
                )
            object.__setattr__(self, "binding_region", (start, end))

        raw_regions = self.binding_regions
        if not isinstance(raw_regions, Mapping):
            raise TargetSpecError("binding_regions must be a mapping keyed by subunit_id")
        subunit_lengths = {subunit.subunit_id: len(subunit.sequence) for subunit in subunits}
        normalized_regions: dict[str, tuple[int, int]] = {}
        for raw_subunit_id, raw_region in raw_regions.items():
            if raw_subunit_id not in subunit_lengths:
                raise TargetSpecError(f"binding_regions contains unknown subunit {raw_subunit_id!r}")
            try:
                region_tuple = tuple(raw_region)
            except TypeError as exc:
                raise TargetSpecError(f"binding region for {raw_subunit_id!r} must be a pair") from exc
            if len(region_tuple) != 2:
                raise TargetSpecError(f"binding region for {raw_subunit_id!r} must be a pair")
            start, end = region_tuple
            if any(isinstance(x, bool) or not isinstance(x, int) for x in (start, end)):
                raise TargetSpecError(f"binding region for {raw_subunit_id!r} must contain integers")
            if start < 1 or end < start or end > subunit_lengths[raw_subunit_id]:
                raise TargetSpecError(
                    f"binding region for {raw_subunit_id!r} must fit 1..{subunit_lengths[raw_subunit_id]}"
                )
            normalized_regions[str(raw_subunit_id)] = (start, end)
        object.__setattr__(self, "binding_regions", normalized_regions)

        constraints = _validate_json_object(self.structural_constraints)
        object.__setattr__(self, "structural_constraints", constraints)

    @property
    def is_heteromeric(self) -> bool:
        """Whether distinct target subunits have different amino-acid sequences."""
        if not self.target_subunits:
            return False
        return len({subunit.sequence for subunit in self.target_subunits}) > 1

    @property
    def sequence_by_chain(self) -> dict[str, str]:
        """Return the authoritative sequence for each target author chain."""
        if not self.target_subunits:
            if self.target_sequence is None:
                return {}
            return {chain: self.target_sequence for chain in self.target_chains}
        result: dict[str, str] = {}
        for subunit in self.target_subunits:
            for chain in subunit.chain_ids:
                result[chain] = subunit.sequence
        return result

    def sequence_for_chain(self, chain_id: str) -> str:
        try:
            return self.sequence_by_chain[chain_id]
        except KeyError as exc:
            raise TargetSpecError(f"chain {chain_id!r} is not a declared target chain") from exc

    def subunit_id_for_chain(self, chain_id: str) -> str | None:
        for subunit in self.target_subunits:
            if chain_id in subunit.chain_ids:
                return subunit.subunit_id
        return None

    def subunit_for_chain(self, chain_id: str) -> TargetSubunitSpec | None:
        """Return the declared subunit record for an author chain, if v3 is used."""
        for subunit in self.target_subunits:
            if chain_id in subunit.chain_ids:
                return subunit
        return None

    def sequence_for_subunit(self, subunit_id: str) -> str:
        for subunit in self.target_subunits:
            if subunit.subunit_id == subunit_id:
                return subunit.sequence
        raise TargetSpecError(f"unknown target subunit {subunit_id!r}")

    def verify_structure_file(self) -> str:
        """Verify the local structure bytes against the declared SHA-256."""
        if self.structure_path is None or self.structure_sha256 is None:
            raise TargetSpecError("TargetSpec has no structure file to verify")
        if not self.structure_path.is_file():
            raise FileNotFoundError(self.structure_path)
        actual = sha256_file(self.structure_path)
        if actual != self.structure_sha256:
            raise TargetSpecError(
                f"structure SHA-256 mismatch for {self.structure_path}: "
                f"expected {self.structure_sha256}, observed {actual}"
            )
        return actual

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible, versioned representation."""
        return {
            "schema_version": 3,
            "target_id": self.target_id,
            "target_sequence": self.target_sequence,
            "target_subunits": [subunit.to_dict() for subunit in self.target_subunits],
            "structure_path": str(self.structure_path) if self.structure_path is not None else None,
            "structure_sha256": self.structure_sha256,
            "structure_source_method": self.structure_source_method,
            "target_chains": list(self.target_chains),
            "partner_chains": list(self.partner_chains),
            "residue_crosswalk": {
                str(index): [chain, resnum, icode, wt]
                for index, (chain, resnum, icode, wt) in self.residue_crosswalk.items()
            },
            "chain_residue_crosswalk": {
                chain: {
                    str(index): {
                        "polymer_seq_id": entry.polymer_seq_id,
                        "author_residue_number": entry.author_residue_number,
                        "insertion_code": entry.insertion_code,
                        "expected_wt_aa": entry.expected_wt_aa,
                        "label_chain_id": entry.label_chain_id,
                    }
                    for index, entry in entries.items()
                }
                for chain, entries in self.chain_residue_crosswalk.items()
            },
            "binding_region": list(self.binding_region) if self.binding_region is not None else None,
            "binding_regions": {key: list(value) for key, value in self.binding_regions.items()},
            "structural_constraints": copy.deepcopy(self.structural_constraints),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TargetSpec":
        """Reconstruct and revalidate v1/v2/v3 TargetSpec mappings."""
        if not isinstance(data, Mapping):
            raise TargetSpecError("TargetSpec input must be a mapping")
        if "target_id" not in data:
            raise TargetSpecError("missing required TargetSpec field: target_id")
        if "target_sequence" not in data and "target_subunits" not in data:
            raise TargetSpecError("provide target_sequence or target_subunits")

        raw_crosswalk = data.get("residue_crosswalk", {})
        if not isinstance(raw_crosswalk, Mapping):
            raise TargetSpecError("residue_crosswalk must be a mapping")
        crosswalk: dict[int, Any] = {}
        for key, value in raw_crosswalk.items():
            try:
                index = int(key)
            except (TypeError, ValueError) as exc:
                raise TargetSpecError(f"invalid residue_crosswalk key: {key!r}") from exc
            if str(index) != str(key):
                raise TargetSpecError(f"residue_crosswalk key must be a canonical integer: {key!r}")
            crosswalk[index] = value

        raw_chain_crosswalk = data.get("chain_residue_crosswalk", {})
        if not isinstance(raw_chain_crosswalk, Mapping):
            raise TargetSpecError("chain_residue_crosswalk must be a mapping")
        chain_crosswalk: dict[str, dict[int, Any]] = {}
        for chain, raw_entries in raw_chain_crosswalk.items():
            if not isinstance(raw_entries, Mapping):
                raise TargetSpecError(f"chain_residue_crosswalk[{chain!r}] must be a mapping")
            entries: dict[int, Any] = {}
            for key, value in raw_entries.items():
                try:
                    index = int(key)
                except (TypeError, ValueError) as exc:
                    raise TargetSpecError(f"invalid chain crosswalk key for {chain!r}: {key!r}") from exc
                if str(index) != str(key):
                    raise TargetSpecError(f"chain crosswalk key must be canonical integer: {key!r}")
                entries[index] = value
            chain_crosswalk[str(chain)] = entries

        raw_path = data.get("structure_path")
        path = Path(raw_path) if raw_path is not None else None
        raw_region = data.get("binding_region")
        region = tuple(raw_region) if raw_region is not None else None
        raw_regions = data.get("binding_regions", {})
        if not isinstance(raw_regions, Mapping):
            raise TargetSpecError("binding_regions must be a mapping")
        parsed_regions = {str(key): tuple(value) for key, value in raw_regions.items()}

        return cls(
            target_id=data["target_id"],
            target_sequence=data.get("target_sequence"),
            structure_path=path,
            structure_sha256=data.get("structure_sha256"),
            structure_source_method=data.get("structure_source_method"),
            target_chains=tuple(data.get("target_chains", ())),
            partner_chains=tuple(data.get("partner_chains", ())),
            residue_crosswalk=crosswalk,
            chain_residue_crosswalk=chain_crosswalk,
            binding_region=region,
            structural_constraints=data.get("structural_constraints", {}),
            target_subunits=tuple(data.get("target_subunits", ())),
            binding_regions=parsed_regions,
        )

