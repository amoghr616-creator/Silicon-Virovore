"""TargetSpec fixtures kept outside the target-agnostic core module.

The sequence for the 9SYA fixture is loaded from the user's audited mmCIF
report rather than duplicated or manually transcribed here. The 1BJ1 fixture
uses the deposited 102-aa VEGF-A entity-3 sequence and author-chain inventory.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.target_spec import TargetSpec, sha256_file


# Deposited 1BJ1 polymer entity 3 (VEGF-A), 102 residues.
VEGFA_1BJ1_ENTITY3_SEQUENCE = (
    "GQNHHEVVKFMDVYQRSYCHPIETLVDIFQEYPDEIEYIFKPSCVPLMRCGGCCNDEGLE"
    "CVPTEESNITMQIMRIKPHQGQHIGEMSFLQHNKCECRPKKD"
)


def make_1bj1_fixture(
    *,
    structure_path: Path | None = None,
    structure_sha256: str | None = None,
    residue_crosswalk: dict[int, tuple[str, int, str, str]] | None = None,
) -> TargetSpec:
    """Build the VEGF-A target context for the 1BJ1 antigen–antibody fixture.

    The chain identifiers are author chain IDs: VEGF-A V/W; Fab chains H/L/J/K.
    An empty crosswalk is intentional unless a residue mapping was separately
    audited from the local coordinate file.
    """
    path = Path(structure_path) if structure_path is not None else None
    digest = structure_sha256
    if path is not None and digest is None:
        digest = sha256_file(path)
    return TargetSpec(
        target_id="1BJ1:VEGFA-entity-3",
        target_sequence=VEGFA_1BJ1_ENTITY3_SEQUENCE,
        structure_path=path,
        structure_sha256=digest,
        structure_source_method="experimental" if path is not None else None,
        target_chains=("V", "W"),
        partner_chains=("H", "L", "J", "K"),
        residue_crosswalk=residue_crosswalk or {},
        structural_constraints={
            "fixture_entry": "1BJ1",
            "target_entity_id": "3",
            "target_label_to_author_chains": {"C": "V", "D": "W"},
            "partner_label_to_author_chains": {"B": "H", "A": "L", "F": "K", "E": "J"},
            "fixture_role": "antigen-antibody complex",
            "sequence_source": "deposited PDB polymer entity sequence",
        },
    )


def make_9sya_fixture(
    *,
    audit_json_path: Path,
    crosswalk_csv_path: Path,
    structure_path: Path,
) -> TargetSpec:
    """Build a target context from the actual local 9SYA target-audit outputs.

    This factory refuses missing/mismatched audit inputs. It does not embed
    target-specific sequence or residue assumptions into ``src.target_spec``.
    The audited homodimer chains are both listed as target chains; no peptide
    partner chain is implied by this target-only structure.
    """
    audit_json_path = Path(audit_json_path)
    crosswalk_csv_path = Path(crosswalk_csv_path)
    structure_path = Path(structure_path)
    if not audit_json_path.is_file():
        raise FileNotFoundError(audit_json_path)
    if not crosswalk_csv_path.is_file():
        raise FileNotFoundError(crosswalk_csv_path)
    if not structure_path.is_file():
        raise FileNotFoundError(structure_path)

    audit: dict[str, Any] = json.loads(audit_json_path.read_text())
    if str(audit.get("entry_id", "")).upper() != "9SYA":
        raise ValueError("the supplied audit JSON is not for the expected fixture entry")

    sequence_map = audit.get("protein_sequences_by_auth_and_label_chain", {})
    sequence_a = sequence_map.get("A:A")
    sequence_b = sequence_map.get("B:B")
    if not isinstance(sequence_a, str) or not sequence_a:
        raise ValueError("audit JSON is missing the audited A:A polymer sequence")
    if sequence_b != sequence_a:
        raise ValueError("the two audited target chains do not have identical sequences")

    crosswalk: dict[int, tuple[str, int, str, str]] = {}
    with crosswalk_csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("auth_chain") != "A":
                continue  # One representative target-chain mapping per sequence index.
            if str(row.get("coordinate_residue_present", "")).strip().lower() != "true":
                continue
            try:
                index = int(row["label_seq_id"])
                author_resnum = int(row["auth_seq_id"])
            except (KeyError, TypeError, ValueError):
                continue
            aa = str(row.get("aa", "")).strip().upper()
            insertion_code = str(row.get("insertion_code", "")).strip()
            crosswalk[index] = ("A", author_resnum, insertion_code, aa)

    site_indices = sorted(
        int(row["label_seq_id"])
        for row in audit.get("paper_reported_site_audit", [])
        if row.get("auth_chain") == "A" and row.get("coordinate_residue_present")
    )
    binding_region = (site_indices[0], site_indices[-1]) if site_indices else None

    spec = TargetSpec(
        target_id="9SYA",
        target_sequence=sequence_a,
        structure_path=structure_path,
        structure_sha256=str(audit.get("input_sha256", "")),
        structure_source_method="experimental",
        target_chains=("A", "B"),
        partner_chains=(),
        residue_crosswalk=crosswalk,
        binding_region=binding_region,
        structural_constraints={
            "fixture_entry": "9SYA",
            "assembly_context": "homodimer",
            "sequence_source": "audited mmCIF polymer scheme",
            "representative_crosswalk_chain": "A",
            "audit_version": audit.get("audit_version"),
        },
    )
    spec.verify_structure_file()
    return spec
