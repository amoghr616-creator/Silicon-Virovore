#!/usr/bin/env python3
"""Audit the deposited 9SYA mmCIF for HERV-K Env SU chain/residue provenance.

This script is descriptive only. It does not dock peptides, modify structures,
score binding, or infer target activity. It records deposited numbering and
checks the article-reported Arg203/Arg205 site against the actual mmCIF.

Usage:
  .venv/bin/python prototype4/audit_hervk_9sya_target.py path/to/9sya.cif

Outputs are written to:
  prototype4/results/phase6/hervk_9sya_target_audit_v1/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase6" / "hervk_9sya_target_audit_v1"
EXPECTED_PDB = "9SYA"
TARGET_AUTH_CHAINS = {"A", "B"}
TARGET_AUTH_RESIDUES = (203, 205)
AA3 = {
    "ALA":"A", "ARG":"R", "ASN":"N", "ASP":"D", "CYS":"C",
    "GLN":"Q", "GLU":"E", "GLY":"G", "HIS":"H", "ILE":"I",
    "LEU":"L", "LYS":"K", "MET":"M", "PHE":"F", "PRO":"P",
    "SER":"S", "THR":"T", "TRP":"W", "TYR":"Y", "VAL":"V",
}


def vals(d: dict[str, Any], key: str) -> list[str]:
    x = d.get(key, [])
    if isinstance(x, str):
        return [x]
    return [str(v) for v in x]


def first(d: dict[str, Any], key: str, default: str = "") -> str:
    x = vals(d, key)
    return x[0] if x else default


def as_int(value: str) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def norm_ins(value: str) -> str:
    return "" if value in {".", "?", "", "None", "nan", "NaN"} else value.strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def aligned_columns(d: dict[str, Any], names: list[str]) -> list[list[str]]:
    cols = [vals(d, name) for name in names]
    n = max((len(c) for c in cols), default=0)
    for c in cols:
        if len(c) not in (0, n):
            raise ValueError(f"mmCIF column length mismatch: expected {n}, saw {len(c)}")
    return [c if c else [""] * n for c in cols]


def atom_records(d: dict[str, Any]) -> list[dict[str, str]]:
    fields = [
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol",
        "_atom_site.label_atom_id", "_atom_site.label_alt_id",
        "_atom_site.label_comp_id", "_atom_site.label_asym_id",
        "_atom_site.label_entity_id", "_atom_site.label_seq_id",
        "_atom_site.auth_atom_id", "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code", "_atom_site.Cartn_x",
        "_atom_site.Cartn_y", "_atom_site.Cartn_z",
        "_atom_site.occupancy", "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_PDB_model_num",
    ]
    cols = aligned_columns(d, fields)
    return [dict(zip(fields, row)) for row in zip(*cols)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mmcif", type=Path, help="RCSB 9SYA mmCIF file")
    ap.add_argument("--output", type=Path, default=OUT)
    args = ap.parse_args()
    cif = args.mmcif.expanduser().resolve()
    out = args.output.expanduser().resolve()
    if not cif.is_file():
        raise SystemExit(f"Input mmCIF not found: {cif}")
    out.mkdir(parents=True, exist_ok=True)

    d = MMCIF2Dict(str(cif))
    entry_id = first(d, "_entry.id").upper()
    if entry_id and entry_id != EXPECTED_PDB:
        raise SystemExit(f"Expected {EXPECTED_PDB}, got mmCIF entry {entry_id}")

    # Entity and chain inventory.
    eids, etypes, eseqs = aligned_columns(d, [
        "_entity_poly.entity_id", "_entity_poly.type",
        "_entity_poly.pdbx_seq_one_letter_code_can",
    ])
    entity_info = {}
    for eid, etype, seq in zip(eids, etypes, eseqs):
        seq_clean = re.sub(r"\s+", "", seq).replace(".", "")
        entity_info[eid] = {"polymer_type": etype, "canonical_sequence": seq_clean,
                            "canonical_sequence_length": len(seq_clean)}

    asym_ids, asym_eids = aligned_columns(d, ["_struct_asym.id", "_struct_asym.entity_id"])
    asym_to_entity = dict(zip(asym_ids, asym_eids))

    scheme_fields = [
        "_pdbx_poly_seq_scheme.asym_id", "_pdbx_poly_seq_scheme.entity_id",
        "_pdbx_poly_seq_scheme.seq_id", "_pdbx_poly_seq_scheme.mon_id",
        "_pdbx_poly_seq_scheme.pdb_strand_id", "_pdbx_poly_seq_scheme.auth_seq_num",
        "_pdbx_poly_seq_scheme.pdb_ins_code", "_pdbx_poly_seq_scheme.auth_mon_id",
    ]
    scheme_cols = aligned_columns(d, scheme_fields)
    scheme_rows = [dict(zip(scheme_fields, row)) for row in zip(*scheme_cols)]

    auth_by_label: dict[str, set[str]] = defaultdict(set)
    scheme_by_auth: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in scheme_rows:
        label = row["_pdbx_poly_seq_scheme.asym_id"]
        auth_chain = row["_pdbx_poly_seq_scheme.pdb_strand_id"]
        auth_by_label[label].add(auth_chain)
        scheme_by_auth[auth_chain].append(row)

    atoms = atom_records(d)
    observed_residues: dict[tuple[str, int], dict[str, Any]] = {}
    residue_atoms: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    atom_model_ids = sorted({a["_atom_site.pdbx_PDB_model_num"] for a in atoms})
    # Audit only the first deposited model to avoid double-counting NMR/multimodel files.
    first_model = atom_model_ids[0] if atom_model_ids else "1"
    for a in atoms:
        if a["_atom_site.pdbx_PDB_model_num"] != first_model:
            continue
        if a["_atom_site.group_PDB"] != "ATOM":
            continue
        label = a["_atom_site.label_asym_id"]
        seq_id = as_int(a["_atom_site.label_seq_id"])
        if seq_id is None:
            continue
        key = (label, seq_id)
        residue_atoms[key].append(a)
        observed_residues[key] = {
            "label_chain": label,
            "auth_chain": a["_atom_site.auth_asym_id"],
            "label_seq_id": seq_id,
            "auth_seq_id": a["_atom_site.auth_seq_id"],
            "insertion_code": norm_ins(a["_atom_site.pdbx_PDB_ins_code"]),
            "comp_id": a["_atom_site.auth_comp_id"] or a["_atom_site.label_comp_id"],
        }

    chain_rows = []
    sequences = {}
    for label, entity in sorted(asym_to_entity.items()):
        auth_chains = sorted(auth_by_label.get(label, set()))
        if not auth_chains:
            continue
        for auth_chain in auth_chains:
            rows = sorted(scheme_by_auth.get(auth_chain, []),
                          key=lambda r: as_int(r["_pdbx_poly_seq_scheme.seq_id"]) or 10**9)
            # Scheme may include more than one label chain with the same author chain;
            # retain rows for this label asym only.
            rows = [r for r in rows if r["_pdbx_poly_seq_scheme.asym_id"] == label]
            seq_parts = []
            mapped = []
            for r in rows:
                seq_id = as_int(r["_pdbx_poly_seq_scheme.seq_id"])
                mon = r["_pdbx_poly_seq_scheme.mon_id"].upper()
                aa = AA3.get(mon, "X")
                seq_parts.append(aa)
                mapped.append({
                    "label_chain": label,
                    "auth_chain": auth_chain,
                    "entity_id": entity,
                    "label_seq_id": seq_id,
                    "mon_id": mon,
                    "aa": aa,
                    "auth_seq_id": r["_pdbx_poly_seq_scheme.auth_seq_num"],
                    "insertion_code": norm_ins(r["_pdbx_poly_seq_scheme.pdb_ins_code"]),
                    "auth_mon_id": r["_pdbx_poly_seq_scheme.auth_mon_id"],
                    "coordinate_residue_present": (label, seq_id) in observed_residues,
                    "coordinate_atom_count": len(residue_atoms.get((label, seq_id), [])),
                })
            chain_seq = "".join(seq_parts)
            sequences[f"{auth_chain}:{label}"] = chain_seq
            chain_rows.append({
                "label_chain": label,
                "auth_chain": auth_chain,
                "entity_id": entity,
                "polymer_type": entity_info.get(entity, {}).get("polymer_type"),
                "scheme_sequence_length": len(chain_seq),
                "entity_canonical_sequence_length": entity_info.get(entity, {}).get("canonical_sequence_length"),
                "coordinate_residue_count": sum(1 for r in mapped if r["coordinate_residue_present"]),
                "scheme_sequence": chain_seq,
                "sequence_matches_entity_canonical": chain_seq == entity_info.get(entity, {}).get("canonical_sequence", ""),
            })
            for m in mapped:
                chain_rows[-1].setdefault("_mapped", []).append(m)

    # Extract HETATM ligand inventory and sulfate oxygen coordinates.
    het_inventory: dict[tuple[str, str, str], int] = defaultdict(int)
    sulfates: list[dict[str, Any]] = []
    for a in atoms:
        if a["_atom_site.pdbx_PDB_model_num"] != first_model:
            continue
        if a["_atom_site.group_PDB"] != "HETATM":
            continue
        comp = a["_atom_site.auth_comp_id"] or a["_atom_site.label_comp_id"]
        lchain = a["_atom_site.label_asym_id"]
        achain = a["_atom_site.auth_asym_id"]
        het_inventory[(comp, lchain, achain)] += 1
        if comp == "SO4" and a["_atom_site.type_symbol"].upper() == "O":
            try:
                sulfates.append({
                    "comp_id": comp, "label_chain": lchain, "auth_chain": achain,
                    "atom": a["_atom_site.label_atom_id"],
                    "xyz": (float(a["_atom_site.Cartn_x"]), float(a["_atom_site.Cartn_y"]), float(a["_atom_site.Cartn_z"])),
                    "occupancy": float(a["_atom_site.occupancy"]),
                    "b_factor": float(a["_atom_site.B_iso_or_equiv"]),
                    "altloc": a["_atom_site.label_alt_id"],
                })
            except (TypeError, ValueError):
                pass

    site_rows = []
    arginine_neighborhood_rows = []
    for chain in chain_rows:
        auth_chain = chain["auth_chain"]
        label_chain = chain["label_chain"]
        if auth_chain not in TARGET_AUTH_CHAINS:
            continue
        mapped = chain["_mapped"]
        by_auth = defaultdict(list)
        for r in mapped:
            k = (as_int(r["auth_seq_id"]), r["insertion_code"])
            by_auth[k].append(r)
        for r in mapped:
            auth_num = as_int(r["auth_seq_id"])
            label_num = as_int(r["label_seq_id"])
            if r["aa"] == "R" and ((auth_num is not None and 185 <= auth_num <= 225) or (label_num is not None and 185 <= label_num <= 225)):
                arginine_neighborhood_rows.append({
                    "auth_chain": auth_chain,
                    "label_chain": label_chain,
                    "entity_id": chain["entity_id"],
                    "auth_seq_id": r["auth_seq_id"],
                    "insertion_code": r["insertion_code"],
                    "label_seq_id": r["label_seq_id"],
                    "residue_name": r["mon_id"],
                    "one_letter": r["aa"],
                    "coordinate_residue_present": r["coordinate_residue_present"],
                    "coordinate_atom_count": r["coordinate_atom_count"],
                })
        for target_num in TARGET_AUTH_RESIDUES:
            matches = [r for r in mapped if as_int(r["auth_seq_id"]) == target_num]
            for r in matches:
                coords = residue_atoms.get((label_chain, r["label_seq_id"]), [])
                sidechain_ns = []
                for a in coords:
                    atom_name = a["_atom_site.label_atom_id"].strip()
                    if atom_name in {"NE", "NH1", "NH2"} and a["_atom_site.type_symbol"].upper() == "N":
                        try:
                            sidechain_ns.append((atom_name, (float(a["_atom_site.Cartn_x"]), float(a["_atom_site.Cartn_y"]), float(a["_atom_site.Cartn_z"]))))
                        except ValueError:
                            pass
                nearest = None
                for name, xyz in sidechain_ns:
                    for so in sulfates:
                        # Keep each sulfate comparison within the same author
                        # protein subunit (A or B), not across the homodimer.
                        if so["auth_chain"] not in {"", ".", "?", auth_chain}:
                            continue
                        dist = math.dist(xyz, so["xyz"])
                        cand = {"distance_A": round(dist, 3), "arginine_atom": name,
                                "sulfate_chain": so["auth_chain"], "sulfate_atom": so["atom"],
                                "sulfate_occupancy": so["occupancy"], "sulfate_altloc": so["altloc"]}
                        if nearest is None or dist < nearest["distance_A"]:
                            nearest = cand
                atom_occ = []
                bvals = []
                for a in coords:
                    try:
                        atom_occ.append(float(a["_atom_site.occupancy"]))
                        bvals.append(float(a["_atom_site.B_iso_or_equiv"]))
                    except ValueError:
                        pass
                site_rows.append({
                    "auth_chain": auth_chain,
                    "label_chain": label_chain,
                    "entity_id": chain["entity_id"],
                    "paper_reported_auth_residue": target_num,
                    "observed_auth_seq_id": r["auth_seq_id"],
                    "insertion_code": r["insertion_code"],
                    "label_seq_id": r["label_seq_id"],
                    "residue_name": r["mon_id"],
                    "one_letter": r["aa"],
                    "coordinate_residue_present": r["coordinate_residue_present"],
                    "atom_count": len(coords),
                    "mean_occupancy": round(sum(atom_occ)/len(atom_occ), 3) if atom_occ else None,
                    "mean_b_factor_A2": round(sum(bvals)/len(bvals), 2) if bvals else None,
                    "nearest_sulfate_to_arg_N_A": nearest,
                })

    # Add reference alignment records, when deposited.
    ref_fields = [
        "_struct_ref.id", "_struct_ref.db_name", "_struct_ref.db_code",
        "_struct_ref.pdbx_db_accession", "_struct_ref.entity_id",
    ]
    ref_cols = aligned_columns(d, ref_fields) if vals(d, ref_fields[0]) else [[] for _ in ref_fields]
    ref_records = []
    if ref_cols and ref_cols[0]:
        for row in zip(*ref_cols):
            ref_records.append(dict(zip(ref_fields, row)))

    # Atom-level audit of author 141 for the documented C141A construct change.
    c141_rows = []
    for chain in chain_rows:
        if chain["auth_chain"] not in TARGET_AUTH_CHAINS:
            continue
        label = chain["label_chain"]
        for (lch, seq_id), info in observed_residues.items():
            if lch == label and as_int(info["auth_seq_id"]) == 141:
                c141_rows.append({**info, "coordinate_atom_count": len(residue_atoms[(lch, seq_id)])})

    title = first(d, "_struct.title")
    method = vals(d, "_exptl.method")
    resolution = vals(d, "_refine.ls_d_res_high")
    entity_inventory = []
    for eid, info in entity_info.items():
        entity_inventory.append({"entity_id": eid, **info})
    het_rows = [
        {"comp_id": k[0], "label_chain": k[1], "auth_chain": k[2], "atom_count": v}
        for k, v in sorted(het_inventory.items())
    ]

    report = {
        "audit_name": "HERV-K 9SYA target structure provenance audit",
        "audit_version": "1.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(cif),
        "input_sha256": sha256(cif),
        "entry_id": entry_id,
        "title": title,
        "experimental_methods": method,
        "reported_resolution_A": resolution,
        "first_model_audited": first_model,
        "entities": entity_inventory,
        "protein_chain_inventory": [{k:v for k,v in c.items() if k != "scheme_sequence"} for c in chain_rows],
        "protein_sequences_by_auth_and_label_chain": sequences,
        "paper_reported_site_audit": site_rows,
        "nearby_arginine_residue_audit_auth_or_label_185_225": arginine_neighborhood_rows,
        "documented_C141A_mapping_audit": c141_rows,
        "heterogen_inventory": het_rows,
        "sulfate_oxygen_atom_count": len(sulfates),
        "struct_ref_records": ref_records,
        "interpretation": {
            "site_numbering_check": "PASS" if len(site_rows) == len(TARGET_AUTH_CHAINS) * len(TARGET_AUTH_RESIDUES) and all(r["residue_name"] == "ARG" for r in site_rows) else "REVIEW_REQUIRED",
            "site_has_coordinates": all(r["coordinate_residue_present"] for r in site_rows) if site_rows else False,
            "chain_A_B_sequence_identity": ({k.split(":", 1)[0]: v for k, v in sequences.items()}.get("A") == {k.split(":", 1)[0]: v for k, v in sequences.items()}.get("B")) if any(k.startswith("A:") for k in sequences) and any(k.startswith("B:") for k in sequences) else None,
            "important_boundary": "9SYA is an Env surface-subunit structure, not a peptide-bound Env complex. A structural target audit does not establish peptide binding or neutralization.",
        },
    }

    # Write residue crosswalk for every protein chain.
    crosswalk_path = out / "9sya_residue_crosswalk.csv"
    with crosswalk_path.open("w", newline="") as f:
        fieldnames = ["label_chain", "auth_chain", "entity_id", "label_seq_id", "mon_id", "aa",
                      "auth_seq_id", "insertion_code", "auth_mon_id", "coordinate_residue_present", "coordinate_atom_count"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for c in chain_rows:
            for r in c.get("_mapped", []):
                w.writerow({k: r.get(k) for k in fieldnames})
    (out / "9sya_target_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if arginine_neighborhood_rows:
        with (out / "9sya_arginine_neighborhood.csv").open("w", newline="") as f:
            fields = list(arginine_neighborhood_rows[0].keys())
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(arginine_neighborhood_rows)

    summary = {
        "entry_id": entry_id,
        "input_sha256": report["input_sha256"],
        "protein_chain_count": len(chain_rows),
        "chain_ids": [{"label_chain": c["label_chain"], "auth_chain": c["auth_chain"], "entity_id": c["entity_id"]} for c in chain_rows],
        "site_rows": site_rows,
        "arginine_neighborhood_rows": arginine_neighborhood_rows,
        "site_numbering_check": report["interpretation"]["site_numbering_check"],
        "warning": "No peptide-bound complex is deposited in 9SYA. Do not treat this audit as a peptide-binding result.",
    }
    (out / "9sya_target_audit_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    hashes = []
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name != "9sya_audit_hashes.txt":
            hashes.append(f"{sha256(p)}  {p.name}")
    (out / "9sya_audit_hashes.txt").write_text("\n".join(hashes) + "\n")

    print(json.dumps(summary, indent=2))
    print(f"\nWrote audit outputs to: {out}")
    print("IMPORTANT: inspect paper-vs-author numbering before using Arg203/Arg205 as coordinates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
