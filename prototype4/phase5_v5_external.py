#!/usr/bin/env python3
"""Phase 5 V5: frozen external verification for the V4 peptide model.

Tracks:
  preflight: schema, source-overlap, canonical-sequence, and target-family audit.
  run: one-shot ProPepBA external evaluation of the frozen V4 P5-A architecture,
       plus group-bootstrap uncertainty and a ProPepBA mutation-endpoint inventory.
  mutation-audit: inventory ProPepBA mutation semantics; never treats peptide-side
       DeltaDeltaG as validation of the SKEMPI protein-interface mutation model.
  registry: append prediction-only candidate records to a SHA-256 hash-chained log.
  registry-audit: verify that log and confirm it contains no assay result fields.

The module does not modify P1-P4 or the candidate-generation objective.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr

from prototype4 import phase5_v4 as v4
from prototype4 import phase5_predictive_extensions as base
from prototype4 import target_context_external_validation as p3

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROPEPBA = ROOT / "prototype4/data/external/propepba_canonical.csv"
DEFAULT_PEPBI_REFERENCE = ROOT / "prototype4/data/external/PEPBI.xlsx"
DEFAULT_PEPBI_TRAIN = base.DEFAULT_PEPBI
DEFAULT_OUT = ROOT / "prototype4/results/phase5/v5_external"
PROPEPBA_DOI = "10.1093/nar/gkag1046"
PROPEPBA_DOWNLOAD_URL = "https://web.iitm.ac.in/bioinfo3/ProPepBA/download.php"
PEPBI_DOI = "10.5061/dryad.wstqjq2wk"
AA = set("ACDEFGHIKLMNPQRSTVWY")
PROTEIN_AA_WITH_AMBIGUOUS = AA | {"X"}

# This is a locked, V4-defined model: native sequence score plus four frozen
# peptide descriptors. No target-derived ProPepBA features are admitted.
CHEM_COLS = [
    "p5_mean_eisenberg_hydrophobicity",
    "p5_mean_grantham_polarity",
    "p5_net_charge_pH7_4",
    "p5_isoelectric_point",
]
MODEL_P5 = "P5_native_plus_physchem_binding_balanced_V4_protocol"
MODEL_P3 = "P3_native_sequence_only_retrained_V4_wrapper"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def claim_external_dataset_once(propepba_hash: str, pepbi_reference_hash: str,
                                pepbi_training_hash: str, out_dir: Path,
                                claims_dir: Path | None = None) -> Path:
    """Atomically claim one exact external CSV hash for one single-pass run.

    A failed run remains claimed intentionally: inspect and preserve its outputs
    rather than silently re-opening the same external labels after code changes.
    """
    root = Path(claims_dir) if claims_dir is not None else ROOT / "prototype4/results/phase5/v5_dataset_claims"
    root.mkdir(parents=True, exist_ok=True)
    claim_path = root / f"{propepba_hash}.json"
    payload = {
        "claimed_utc": utc_now(),
        "propepba_sha256": propepba_hash,
        "pepbi_reference_sha256": pepbi_reference_hash,
        "pepbi_training_sha256": pepbi_training_hash,
        "output_directory": str(Path(out_dir).resolve()),
        "policy": "One external dataset file hash may be opened for one single-pass V5 run. Failed runs remain claimed; do not tune and rerun against the same source file.",
    }
    try:
        fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    except FileExistsError as exc:
        raise RuntimeError(
            f"This exact ProPepBA source file has already been claimed for V5 evaluation: {claim_path}. "
            "Do not rerun or tune against the same external labels."
        ) from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        try:
            claim_path.unlink(missing_ok=True)
        finally:
            raise
    return claim_path


def norm_header(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("δ", "d").replace("Δ", "d").replace("∆", "d")
    text = text.replace("μ", "u").replace("–", "-").replace("—", "-")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def resolve_column(df: pd.DataFrame, aliases: list[str], *, required: bool = False,
                   label: str = "column") -> str | None:
    normalized = {norm_header(c): c for c in df.columns}
    for alias in aliases:
        key = norm_header(alias)
        if key in normalized:
            return normalized[key]
    if required:
        raise ValueError(f"Required {label} not found. Tried {aliases}; available columns={list(df.columns)}")
    return None


def clean_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null", "na", "n/a", "-"}:
        return ""
    return text


def clean_sequence(value: Any) -> str:
    return re.sub(r"\s+", "", clean_text(value)).upper()


def clean_protein_sequence(value: Any) -> str:
    """Normalize protein targets for homology clustering without rejecting X.

    Gaps and terminal stop markers are removed; ambiguous/non-standard residue
    letters are represented as X. Peptide eligibility remains strict 20-AA.
    """
    seq = clean_sequence(value).replace("-", "").strip("*")
    seq = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "X", seq)
    return seq


def canonical_sequence(seq: str) -> bool:
    """Strict canonical peptide sequence check (20 standard amino acids)."""
    return bool(seq) and set(seq).issubset(AA)


def valid_target_sequence(seq: str) -> bool:
    """Protein sequence suitable for MMseqs2, allowing ambiguous X residues."""
    return len(seq) >= 30 and bool(set(seq).issubset(PROTEIN_AA_WITH_AMBIGUOUS))


def finite_float(value: Any) -> float | None:
    try:
        x = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def pdb_tokens(value: Any) -> set[str]:
    text = clean_text(value).upper()
    return set(re.findall(r"(?<![A-Z0-9])[0-9][A-Z0-9]{3}(?![A-Z0-9])", text))


def doi_tokens(value: Any) -> set[str]:
    text = clean_text(value).lower()
    if not text:
        return set()
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text)
    text = text.replace("doi:", "").strip()
    return {x.strip(" .;,()[]{}") for x in re.split(r"[\s;,]+", text) if x.strip(" .;,()[]{}") and "/" in x}


def pmid_tokens(value: Any) -> set[str]:
    text = clean_text(value).lower()
    if not text:
        return set()
    hits = re.findall(r"(?:pmid\s*[:#]?\s*)?(\d{6,9})", text)
    return set(hits)


def _read_csv(path: Path) -> pd.DataFrame:
    # UTF-8-SIG handles downloaded CSVs with a BOM. dtype=str preserves identifiers.
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", low_memory=False)


def _read_pepbi_reference(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Full PEPBI reference workbook not found: {path}\n"
            "Download the original PEPBI.xlsx from Dryad; the 46-row V4 training CSV is not a substitute for the full 329-record source."
        )
    if path.suffix.lower() in {".xlsx", ".xls"}:
        try:
            # Dryad documents that row 1 contains merged group labels and row 2 is the header.
            return pd.read_excel(path, header=1, dtype=str, engine="openpyxl").fillna("")
        except ImportError as exc:
            raise RuntimeError("Reading PEPBI.xlsx requires openpyxl in the active venv: python -m pip install openpyxl") from exc
    return _read_csv(path)


def _canonical_ref_records(df: pd.DataFrame, source_name: str, *, source_row_offset: int = 2) -> list[dict[str, Any]]:
    pep_col = resolve_column(df, ["Peptide Sequence", "Peptide sequence"], required=True, label="PEPBI peptide sequence")
    prot_col = resolve_column(df, ["Protein Sequence", "Protein sequence"], required=False)
    pdb_col = resolve_column(df, ["PDB ID", "PDB", "PDB Code", "Template PDB ID"], required=False)
    doi_col = resolve_column(df, ["DOI", "Digital Object Identifier"], required=False)
    pmid_col = resolve_column(df, ["PMID", "PubMed ID", "PMID/Patent ID", "Pubmed"], required=False)
    name_col = resolve_column(df, ["PEPBI Complex Name", "Complex Name", "Entry ID"], required=False)
    rows = []
    for i, raw in df.iterrows():
        pep = clean_sequence(raw.get(pep_col, ""))
        prot = clean_protein_sequence(raw.get(prot_col, "")) if prot_col else ""
        pdb = pdb_tokens(raw.get(pdb_col, "")) if pdb_col else set()
        dois = doi_tokens(raw.get(doi_col, "")) if doi_col else set()
        pmids = pmid_tokens(raw.get(pmid_col, "")) if pmid_col else set()
        if not (pep or pdb or dois or pmids):
            continue
        rows.append({
            "source": source_name,
            "source_row": int(i) + source_row_offset,
            "complex_name": clean_text(raw.get(name_col, "")) if name_col else "",
            "peptide_sequence": pep,
            "protein_sequence": prot,
            "pdb_ids": sorted(pdb),
            "dois": sorted(dois),
            "pmids": sorted(pmids),
        })
    return rows


def _match_propepba_columns(df: pd.DataFrame) -> dict[str, str | None]:
    return {
        "entry_id": resolve_column(df, ["Entry ID", "EntryID", "ProPepBA ID"]),
        "peptide": resolve_column(df, ["Peptide Sequence", "Peptide sequence"], required=True, label="ProPepBA peptide sequence"),
        "protein": resolve_column(df, ["Protein Sequence", "Protein sequence", "Full Protein Sequence", "Target Protein Sequence", "UniProt_Sequence"], required=True, label="ProPepBA full target protein sequence (needed for homology holdout)"),
        "dg": resolve_column(df, ["ΔG (kcal/mol)", "Calculated ΔG (kcal/mol)", "DG (kcal/mol)", "dG kcal mol", "peptide_delta_g"], required=True, label="ProPepBA peptide binding free-energy endpoint"),
        "kd": resolve_column(df, ["Dissociation Constant (nM)", "Kd (nM)", "Kd", "Dissociation Constant", "Kd (M)" ]),
        "pdb": resolve_column(df, ["PDB Complex", "PDB ID", "PDB", "PDB Complex ID"]),
        "doi": resolve_column(df, ["DOI", "Digital Object Identifier"]),
        "pmid": resolve_column(df, ["PMID/Patent ID", "PMID", "PubMed ID", "Patent ID"]),
        "uniprot": resolve_column(df, ["UniProt ID", "UniProt", "Uniprot ID"]),
        "protein_name": resolve_column(df, ["Protein Name", "Protein name", "Target protein"]),
        "assay": resolve_column(df, ["Experiment", "Assay", "Experimental Method"]),
        "ph": resolve_column(df, ["pH"]),
        "temperature": resolve_column(df, ["Temperature (°C)", "Temperature", "T (°C)", "T (K)"]),
        "protein_mutation": resolve_column(df, ["Protein WT/Mut", "Protein WT Mut", "Protein Mutation", "Protein Mutations"]),
        "peptide_mutation": resolve_column(df, ["Peptide WT/Mut", "Peptide WT Mut", "Peptide Mutation", "peptide-mutations", "Peptide Mutations"]),
        "ddg": resolve_column(df, ["ΔΔG", "ΔΔG (kcal/mol)", "DDG", "DDG (kcal/mol)", "Delta_delta_g"]),
    }


def _make_overlap_ledger(propep: pd.DataFrame, pro_cols: dict[str, str | None],
                         pepbi_refs: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref_pdb: set[str] = set()
    ref_doi: set[str] = set()
    ref_pmid: set[str] = set()
    ref_peptide: set[str] = set()
    for r in pepbi_refs:
        ref_pdb.update(r["pdb_ids"])
        ref_doi.update(r["dois"])
        ref_pmid.update(r["pmids"])
        if r["peptide_sequence"]:
            ref_peptide.add(r["peptide_sequence"])

    ledger_rows = []
    normalized_rows = []
    for idx, raw in propep.iterrows():
        seq = clean_sequence(raw.get(pro_cols["peptide"], ""))
        protein_raw = clean_text(raw.get(pro_cols["protein"], ""))
        protein = clean_protein_sequence(protein_raw)
        pdb = pdb_tokens(raw.get(pro_cols["pdb"], "")) if pro_cols["pdb"] else set()
        doi = doi_tokens(raw.get(pro_cols["doi"], "")) if pro_cols["doi"] else set()
        pmid = pmid_tokens(raw.get(pro_cols["pmid"], "")) if pro_cols["pmid"] else set()
        reasons = []
        if pdb & ref_pdb:
            reasons.append("shared_pdb_id_conservative_complex_overlap")
        if doi & ref_doi:
            reasons.append("shared_doi_source_overlap")
        if pmid & ref_pmid:
            reasons.append("shared_pmid_source_overlap")
        if seq and seq in ref_peptide:
            reasons.append("shared_exact_peptide_sequence")
        entry = clean_text(raw.get(pro_cols["entry_id"], "")) if pro_cols["entry_id"] else ""
        if not entry:
            entry = f"row_{idx + 2}_{sha256_text('|'.join([seq, protein, str(raw.get(pro_cols['dg'], ''))]))[:12]}"
        y = finite_float(raw.get(pro_cols["dg"], ""))
        normalized_rows.append({
            "source_row_index": int(idx), "entry_id": entry,
            "peptide_sequence": seq, "protein_sequence": protein,
            "protein_sequence_raw": protein_raw,
            "pdb_ids": ";".join(sorted(pdb)), "dois": ";".join(sorted(doi)),
            "pmids": ";".join(sorted(pmid)), "delta_g_kcal_mol": y,
            "uniprot_id": clean_text(raw.get(pro_cols["uniprot"], "")) if pro_cols["uniprot"] else "",
            "protein_name": clean_text(raw.get(pro_cols["protein_name"], "")) if pro_cols["protein_name"] else "",
            "assay": clean_text(raw.get(pro_cols["assay"], "")) if pro_cols["assay"] else "",
            "pH": clean_text(raw.get(pro_cols["ph"], "")) if pro_cols["ph"] else "",
            "temperature": clean_text(raw.get(pro_cols["temperature"], "")) if pro_cols["temperature"] else "",
            "temperature_column": str(pro_cols["temperature"] or ""),
            "kd_reported": clean_text(raw.get(pro_cols["kd"], "")) if pro_cols["kd"] else "",
            "kd_column": str(pro_cols["kd"] or ""),
            "is_canonical": canonical_sequence(seq),
            "overlap_reasons": ";".join(reasons),
            "is_source_overlap": bool(reasons),
        })
        ledger_rows.append({
            "entry_id": entry,
            "source_row_index": int(idx),
            "overlap_reasons": ";".join(reasons),
            "exclude_from_strict_test": bool(reasons),
            "matched_pdb_ids": ";".join(sorted(pdb & ref_pdb)),
            "matched_dois": ";".join(sorted(doi & ref_doi)),
            "matched_pmids": ";".join(sorted(pmid & ref_pmid)),
            "exact_peptide_match": bool(seq and seq in ref_peptide),
        })
    return pd.DataFrame(normalized_rows), pd.DataFrame(ledger_rows)


def _mmseqs_cluster(train_sequences: list[str], test_sequences: list[str], out_dir: Path,
                    identity: float = 0.40, coverage: float = 0.50) -> tuple[dict[str, str], dict[str, Any]]:
    exe = shutil.which("mmseqs")
    if not exe:
        raise RuntimeError("MMseqs2 executable 'mmseqs' is required for target-family holdout; no accession-only fallback is allowed.")
    seq_to_id: dict[str, str] = {}
    records: list[tuple[str, str, str]] = []
    for prefix, seqs in [("P", train_sequences), ("T", test_sequences)]:
        for seq in sorted(set(s for s in seqs if valid_target_sequence(s))):
            if seq not in seq_to_id:
                sid = f"{prefix}{len(records):07d}"
                seq_to_id[seq] = sid
                records.append((sid, seq, prefix))
    if not records:
        raise RuntimeError("No target protein sequences available for family clustering.")
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta = out_dir / "combined_target_sequences.fasta"
    with fasta.open("w", encoding="ascii") as f:
        for sid, seq, _ in records:
            f.write(f">{sid}\n{seq}\n")
    prefix = out_dir / "target_family_clusters"
    tmp = out_dir / "mmseqs_tmp"
    cmd = [exe, "easy-cluster", str(fasta), str(prefix), str(tmp),
           "--min-seq-id", str(identity), "-c", str(coverage), "--cov-mode", "0", "--threads", "2"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("MMseqs2 clustering failed:\n" + proc.stdout[-4000:] + "\n" + proc.stderr[-4000:])
    cluster_path = Path(str(prefix) + "_cluster.tsv")
    if not cluster_path.is_file():
        raise RuntimeError(f"MMseqs2 did not create expected cluster file: {cluster_path}")
    cl = pd.read_csv(cluster_path, sep="\t", header=None, names=["representative", "member"], dtype=str)
    sid_to_cluster: dict[str, str] = {}
    for _, row in cl.iterrows():
        sid_to_cluster[str(row.member)] = str(row.representative)
        sid_to_cluster[str(row.representative)] = str(row.representative)
    missing = [sid for sid, _, _ in records if sid not in sid_to_cluster]
    if missing:
        raise RuntimeError(f"MMseqs2 cluster map omitted {len(missing)} protein sequences; examples={missing[:5]}")
    seq_to_cluster = {seq: sid_to_cluster[sid] for sid, seq, _ in records}
    train_cluster_ids = {seq_to_cluster[s] for s in train_sequences if s in seq_to_cluster}
    manifest = {
        "algorithm": "MMseqs2 easy-cluster",
        "cluster_interpretation": "Operational target-sequence clusters, not asserted biological taxonomy families.",
        "mmseqs_version": subprocess.run([exe, "version"], capture_output=True, text=True).stdout.strip(),
        "min_sequence_identity": identity,
        "minimum_coverage_both_sequences": coverage,
        "coverage_mode": 0,
        "n_unique_sequences": len(records),
        "n_clusters": int(cl.representative.nunique()),
        "n_reference_clusters": len(train_cluster_ids),
        "cluster_tsv_sha256": sha256_file(cluster_path),
        "fasta_sha256": sha256_file(fasta),
        "cluster_path": str(cluster_path.resolve()),
    }
    return seq_to_cluster, {**manifest, "train_cluster_ids": sorted(train_cluster_ids)}


def _training_data(pepbi_train_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    rows = p3._read_rows(pepbi_train_path)
    seqs = [r["peptide_sequence"] for r in rows]
    native_map = p3._native_scores(sorted(set(seqs)))
    for row in rows:
        row["native_sequence_score"] = float(native_map[row["peptide_sequence"]])
        row.update(base.peptide_descriptors(row["peptide_sequence"]))
    y = np.asarray([r["experimental_dg_kcal_mol"] for r in rows], dtype=float)
    groups = np.asarray([r["binding_group"] for r in rows], dtype=str)
    Xnative = np.asarray([[r["native_sequence_score"]] for r in rows], dtype=float)
    Xfull = np.asarray([[r["native_sequence_score"], *[r[c] for c in CHEM_COLS]] for r in rows], dtype=float)
    if not (np.isfinite(y).all() and np.isfinite(Xnative).all() and np.isfinite(Xfull).all()):
        raise RuntimeError("V4 PEPBI training data contain non-finite labels/features.")
    manifest = {"n_train_rows": len(rows), "n_unique_train_peptides": len(set(seqs)),
                "n_binding_groups": len(set(groups)), "training_pepbi_sha256": sha256_file(pepbi_train_path),
                "features_p3": ["native_sequence_score"], "features_p5": ["native_sequence_score", *CHEM_COLS],
                "sequence_length_filter": "same as phase5_v4 / target_context_external_validation"}
    return Xnative, Xfull, y, groups, seqs, manifest


def _external_features(norm: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    use = norm.copy()
    use["sequence_length"] = use.peptide_sequence.str.len()
    use["target_sequence_length"] = use.protein_sequence.str.len()
    eligible = (
        use.is_canonical.astype(bool)
        & use.sequence_length.between(9, 21)
        & use.target_sequence_length.ge(30)
        & use.delta_g_kcal_mol.notna()
        & use.protein_sequence.map(valid_target_sequence)
    )
    use = use.loc[eligible].copy().reset_index(drop=True)
    if use.empty:
        raise RuntimeError("No ProPepBA rows remained after canonical 9-21 aa and label/target-sequence filters.")
    seqs = sorted(set(use.peptide_sequence.tolist()))
    native = p3._native_scores(seqs)
    for c in CHEM_COLS:
        use[c] = use.peptide_sequence.map(lambda s: base.peptide_descriptors(s)[c])
    use["native_sequence_score"] = use.peptide_sequence.map(native)
    Xnative = use[["native_sequence_score"]].to_numpy(float)
    Xfull = use[["native_sequence_score", *CHEM_COLS]].to_numpy(float)
    if not (np.isfinite(Xnative).all() and np.isfinite(Xfull).all()):
        raise RuntimeError("Non-finite external feature values detected.")
    return use, Xnative, Xfull


def _fit_final_models(Xnative: np.ndarray, Xfull: np.ndarray, y: np.ndarray,
                      groups: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    # Hyperparameter selection sees PEPBI training data only.
    alpha_p3 = v4._tune_ridge(Xnative, y, groups, None)
    alpha_p5 = v4._tune_ridge(Xfull, y, groups, groups)
    w5 = v4._sample_weights(groups)
    p3_model = {"alpha": float(alpha_p3), "prediction_features": ["native_sequence_score"]}
    p5_model = {"alpha": float(alpha_p5), "prediction_features": ["native_sequence_score", *CHEM_COLS],
                "weighting": "equal total training weight per PEPBI binding group"}
    return {"p3": p3_model, "p5": p5_model, "p5_weights": w5}, {"alpha_p3": alpha_p3, "alpha_p5": alpha_p5}


def _bootstrap_predict(X_train: np.ndarray, y_train: np.ndarray, groups_train: np.ndarray,
                       X_eval: np.ndarray, *, alpha: float, n_members: int, seed: int,
                       dataset_name: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    unique = np.asarray(sorted(set(groups_train.astype(str).tolist())))
    if len(unique) < 3:
        raise RuntimeError("Group bootstrap requires at least three independent training groups.")
    by_group = {g: np.flatnonzero(groups_train.astype(str) == g) for g in unique}
    preds = []
    member_rows = []
    for member in range(n_members):
        sampled = rng.choice(unique, size=len(unique), replace=True).tolist()
        idxs = []
        weight_groups = []
        draw_counts: dict[str, int] = {}
        for g in sampled:
            draw_counts[g] = draw_counts.get(g, 0) + 1
            occurrence = f"{g}__draw{draw_counts[g]}"
            idx = by_group[g]
            idxs.extend(idx.tolist())
            weight_groups.extend([occurrence] * len(idx))
        idx = np.asarray(idxs, dtype=int)
        wg = np.asarray(weight_groups, dtype=str)
        weights = v4._sample_weights(wg)
        pred = v4._fit_ridge(X_train[idx], y_train[idx], X_eval, alpha, weights)
        preds.append(pred)
        member_rows.append({"dataset": dataset_name, "member_id": member,
                            "seed": int(seed), "sampled_group_occurrences": json.dumps(sampled),
                            "prediction_mean": pred.tolist()})
    arr = np.vstack(preds)
    return arr.mean(axis=0), arr.std(axis=0, ddof=1), pd.DataFrame(member_rows)


def _conformal_group_quantile(group_scores: list[float], coverage: float) -> float:
    scores = np.asarray(group_scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    n = len(scores)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * coverage))
    if k > n:
        return float("inf")
    return float(np.sort(scores)[k - 1])


def _calibration_oof(X: np.ndarray, y: np.ndarray, groups: np.ndarray, *,
                     n_members: int, seed: int) -> tuple[pd.DataFrame, dict[str, float], dict[str, Any]]:
    unique = sorted(set(groups.astype(str).tolist()))
    pred_mean = np.full(len(y), np.nan)
    pred_sd = np.full(len(y), np.nan)
    alpha_rows = []
    for fold, held in enumerate(unique):
        te = np.flatnonzero(groups.astype(str) == held)
        tr = np.flatnonzero(groups.astype(str) != held)
        alpha = v4._tune_ridge(X[tr], y[tr], groups[tr], groups[tr])
        mean, sd, _ = _bootstrap_predict(X[tr], y[tr], groups[tr], X[te], alpha=alpha,
                                         n_members=n_members, seed=seed + fold, dataset_name=f"pepbi_oof_{held}")
        pred_mean[te] = mean
        pred_sd[te] = sd
        alpha_rows.append({"heldout_binding_group": held, "n_test": len(te), "alpha": alpha})
    if not np.isfinite(pred_mean).all() or not np.isfinite(pred_sd).all():
        raise RuntimeError("PEPBI group-held-out uncertainty calibration did not cover every row.")
    residual = np.abs(y - pred_mean)
    standardized = residual / np.maximum(pred_sd, 1e-8)
    tmp = pd.DataFrame({"binding_group": groups.astype(str), "y_true": y, "oof_prediction": pred_mean,
                        "ensemble_sd": pred_sd, "absolute_error": residual,
                        "standardized_absolute_error": standardized})
    # One conservative nonconformity score per independent binding group.
    group_scores = tmp.groupby("binding_group").standardized_absolute_error.max().astype(float).tolist()
    quantiles = {str(int(c * 100)): _conformal_group_quantile(group_scores, c) for c in (.50, .80, .90, .95)}
    info = {"n_oof_rows": len(y), "n_calibration_groups": len(group_scores),
            "method": "leave-one-binding-group-out residuals; group-maximum standardized absolute error",
            "finite_sample_order_statistic": "k=ceil((n_groups+1)*nominal_coverage); intervals are unbounded when k>n_groups",
            "coverage_assumption": "No distribution-free OOD guarantee is claimed; exchangeability between PEPBI calibration groups and ProPepBA target families is not established.",
            "alphas_by_fold": alpha_rows}
    return tmp, quantiles, info


def _cluster_metrics(y: np.ndarray, pred: np.ndarray, groups: np.ndarray, model_name: str) -> tuple[dict[str, float], pd.DataFrame]:
    group_rows = []
    for g in sorted(set(groups.astype(str).tolist())):
        idx = groups.astype(str) == g
        group_rows.append({"target_family_cluster": g, "n_measurements": int(idx.sum()),
                           "mae": float(np.mean(np.abs(y[idx] - pred[idx])))})
    gdf = pd.DataFrame(group_rows)
    return {"model": model_name, "n_target_families": len(gdf), "n_measurements": len(y),
            "pooled_mae_kcal_mol": float(np.mean(np.abs(y - pred))),
            "macro_target_family_mae_kcal_mol": float(gdf.mae.mean()),
            "worst_target_family_mae_kcal_mol": float(gdf.mae.max())}, gdf


def _assay_stratified_metrics(y: np.ndarray, prediction: np.ndarray, assays: np.ndarray,
                              model_name: str) -> pd.DataFrame:
    a = np.asarray([clean_text(x) or "unspecified" for x in assays], dtype=str)
    rows = []
    for assay in sorted(set(a.tolist())):
        idx = a == assay
        rows.append({"model": model_name, "assay": assay, "n_measurements": int(idx.sum()),
                     "pooled_mae_kcal_mol": float(np.mean(np.abs(y[idx] - prediction[idx])))})
    return pd.DataFrame(rows)


def _paired_cluster_bootstrap(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray,
                              groups: np.ndarray, *, reference_label: str = "P3_native_sequence_only",
                              challenger_label: str = MODEL_P5, seed: int = 20261110,
                              reps: int = 10000) -> dict[str, Any]:
    rows = []
    group_names = sorted(set(groups.astype(str).tolist()))
    for g in group_names:
        idx = groups.astype(str) == g
        rows.append((float(np.mean(np.abs(y[idx] - p_a[idx]))),
                     float(np.mean(np.abs(y[idx] - p_b[idx])))))
    arr = np.asarray(rows, float)
    # Positive reduction favors model B (reference A minus challenger B).
    delta = arr[:, 0] - arr[:, 1]
    rng = np.random.default_rng(seed)
    sims = rng.choice(delta, size=(reps, len(delta)), replace=True).mean(axis=1)
    return {"reference": reference_label, "challenger": challenger_label,
            "macro_target_family_mae_reduction": float(delta.mean()),
            "group_bootstrap_ci95": [float(np.quantile(sims, .025)), float(np.quantile(sims, .975))],
            "target_families_improved": int((delta > 0).sum()),
            "target_families_worsened": int((delta < 0).sum()),
            "target_families_tied": int((delta == 0).sum()),
            "n_target_families": len(delta),
            "interpretation": "Descriptive paired cluster bootstrap on one external dataset; not a prospective assay or model-selection p-value."}


def _interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    width = hi - lo
    below = y < lo
    above = y > hi
    score = width.copy()
    score[below] += (2.0 / alpha) * (lo[below] - y[below])
    score[above] += (2.0 / alpha) * (y[above] - hi[above])
    return float(np.mean(score))


def _risk_coverage(sd: np.ndarray, abs_error: np.ndarray, groups: np.ndarray, *, reps: int = 2000,
                   seed: int = 20261110) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Risk-coverage analysis with independent target-sequence clusters as units."""
    g = np.asarray(groups).astype(str)
    u = sorted(set(g.tolist()))
    g_unc = np.asarray([float(np.mean(sd[g == name])) for name in u])
    g_risk = np.asarray([float(np.mean(abs_error[g == name])) for name in u])
    n = len(u)
    if n < 3:
        raise RuntimeError("Risk-coverage needs at least three independent target sequence clusters.")
    order = np.argsort(g_unc, kind="mergesort")
    coverages = np.linspace(.2, 1.0, 5)
    rows = []
    selected_auc = []
    for c in coverages:
        k = max(1, int(math.ceil(c * n)))
        risk = float(g_risk[order[:k]].mean())
        selected_auc.append(risk)
        rows.append({"target_cluster_coverage": float(k / n), "n_target_clusters": k,
                     "macro_cluster_mae": risk,
                     "mean_uncertainty_included": float(g_unc[order[:k]].mean())})
    rng = np.random.default_rng(seed)
    random_aurcs = []
    for _ in range(reps):
        perm = rng.permutation(n)
        vals = []
        for c in coverages:
            k = max(1, int(math.ceil(c * n)))
            vals.append(float(g_risk[perm[:k]].mean()))
        random_aurcs.append(float(np.mean(vals)))
    aurc = float(np.mean(selected_auc))
    rand = float(np.mean(random_aurcs))
    return pd.DataFrame(rows), {
        "selective_macro_cluster_aurc": aurc,
        "random_macro_cluster_aurc_mean": rand,
        "random_macro_cluster_aurc_95pct": [float(np.quantile(random_aurcs, .025)), float(np.quantile(random_aurcs, .975))],
        "relative_aurc_reduction_vs_random": float((rand - aurc) / rand) if rand > 0 else None,
        "n_target_clusters": n,
        "unit_of_analysis": "target sequence cluster, not individual measurement",
        "note": "Uncertainty ranking is evaluated on the external set and is descriptive only. It does not tune the uncertainty estimator or guarantee OOD coverage."
    }


def _mutation_inventory(norm: pd.DataFrame, raw: pd.DataFrame, cols: dict[str, str | None], out_dir: Path) -> dict[str, Any]:
    rows = []
    for _, row in norm.iterrows():
        rawrow = raw.iloc[int(row.source_row_index)]
        pep_mut = clean_text(rawrow.get(cols["peptide_mutation"], "")) if cols["peptide_mutation"] else ""
        prot_mut = clean_text(rawrow.get(cols["protein_mutation"], "")) if cols["protein_mutation"] else ""
        ddg = finite_float(rawrow.get(cols["ddg"], "")) if cols["ddg"] else None
        # Normalize case and repeated whitespace before interpreting annotations.
        pep_norm = " ".join(pep_mut.split()).casefold()
        prot_norm = " ".join(prot_mut.split()).casefold()

        wild_type_annotations = {
            "", "wild type", "wild-type", "wildtype",
            "wt", "none", "not given", "na", "n/a", "x"
        }

        # A literal zero is ambiguous, not proof of either WT or a mutation.
        ambiguous_annotations = {"0", "unknown", "ambiguous"}

        pep_ambiguous = pep_norm in ambiguous_annotations
        prot_ambiguous = prot_norm in ambiguous_annotations

        pep_wt = pep_norm in wild_type_annotations
        prot_wt = prot_norm in wild_type_annotations
        if pep_ambiguous or prot_ambiguous:
            category = "ambiguous_mutation_annotation"
        elif not pep_wt and prot_wt:
            category = "peptide_side_variant_only"
        elif pep_wt and not prot_wt:
            category = "protein_side_variant_annotation"
        elif not pep_wt and not prot_wt:
            category = "both_sides_or_ambiguous"
        else:
            category = "no_mutation_annotation"
        rows.append({"entry_id": row.entry_id, "mutation_category": category,
                     "peptide_wt_mut_annotation": pep_mut, "protein_wt_mut_annotation": prot_mut,
                     "ddg_available": bool(ddg is not None),
                     "eligible_for_peptide_side_mutation_inventory": bool(category == "peptide_side_variant_only" and ddg is not None)})
    inv = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    inv.to_csv(out_dir / "propepba_mutation_endpoint_inventory.csv", index=False)
    summary = {
        "n_rows": int(len(inv)),
        "counts_by_mutation_category": {str(k): int(v) for k, v in inv.mutation_category.value_counts(dropna=False).items()},
        "n_peptide_side_variant_records_with_ddg": int(inv.eligible_for_peptide_side_mutation_inventory.sum()),
        "published_endpoint_semantics": "ProPepBA defines DeltaDeltaG as mutant-peptide DeltaG minus corresponding wild-type-peptide DeltaG.",
        "compatibility_with_p5h": "NOT COMPATIBLE as external validation of the existing SKEMPI protein-interface mutation model. This is a ligand/peptide-side mutation endpoint. A separately specified ligand-side model would be a different task.",
        "model_scoring_performed": False,
    }
    (out_dir / "propepba_mutation_endpoint_inventory.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _reported_dg_consistency_audit(norm: pd.DataFrame) -> dict[str, Any]:
    """Check reported ΔG against Kd/T only when units are explicitly identifiable."""
    if "kd_reported" not in norm or "temperature" not in norm:
        return {"n_checked": 0, "status": "Kd or temperature columns unavailable; reported ΔG retained without recomputation."}
    rt_constant = 0.00198720425864083  # kcal mol-1 K-1
    checked, discrepancies = [], []
    for row in norm.itertuples():
        kd = finite_float(getattr(row, "kd_reported", ""))
        temp = finite_float(getattr(row, "temperature", ""))
        dg = finite_float(getattr(row, "delta_g_kcal_mol", None))
        kd_col = clean_text(getattr(row, "kd_column", "")).lower()
        temp_col = clean_text(getattr(row, "temperature_column", "")).lower()
        if kd is None or kd <= 0 or temp is None or dg is None:
            continue
        # Never infer units from numeric magnitude. Only use explicitly named units.
        if "nm" in kd_col:
            kd_m = kd * 1e-9
        elif re.search(r"\bkd\s*\(\s*m\s*\)", kd_col) or kd_col.strip() in {"kd (m)", "dissociation constant (m)"}:
            kd_m = kd
        else:
            continue
        if "°c" in temp_col or "celsius" in temp_col:
            temp_k = temp + 273.15
        elif "kelvin" in temp_col or re.search(r"\(\s*k\s*\)", temp_col) or temp_col.strip() in {"t k", "temperature k"}:
            temp_k = temp
        else:
            continue
        if temp_k <= 0:
            continue
        recomputed = rt_constant * temp_k * math.log(kd_m)
        diff = dg - recomputed
        checked.append(diff)
        if abs(diff) > 0.25:
            discrepancies.append({"entry_id": getattr(row, "entry_id", ""), "reported_dg": dg,
                                  "recomputed_from_kd_t": recomputed, "difference": diff})
    if not checked:
        return {"n_checked": 0, "status": "No rows had explicitly parseable Kd and temperature units; reported ΔG field used as declared."}
    return {"n_checked": len(checked), "n_abs_difference_gt_0_25_kcal_mol": len(discrepancies),
            "median_reported_minus_recomputed_kcal_mol": float(np.median(checked)),
            "max_abs_difference_kcal_mol": float(np.max(np.abs(checked))),
            "discrepancy_examples": discrepancies[:25],
            "policy": "Consistency audit only. Model target remains the database-reported ΔG; no missing-label imputation or Kd-based fallback is performed."}


def load_and_filter(propepba_path: Path, pepbi_reference_path: Path, pepbi_train_path: Path,
                    out_dir: Path, *, mmseqs_identity: float = .40,
                    mmseqs_coverage: float = .50) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame]:
    raw = _read_csv(propepba_path)
    cols = _match_propepba_columns(raw)
    ref_df = _read_pepbi_reference(pepbi_reference_path)
    full_refs = _canonical_ref_records(
        ref_df, "PEPBI_full_329_reference",
        source_row_offset=(3 if pepbi_reference_path.suffix.lower() in {".xlsx", ".xls"} else 2),
    )
    if len(full_refs) < 250:
        raise RuntimeError(f"Only {len(full_refs)} PEPBI reference rows loaded; expected the complete ~329-record source workbook. Refusing a weak overlap audit.")
    # Add the exact V4 training rows as a safety supplement. Report these separately;
    # do not inflate the published full-reference record count.
    train_ref = p3._read_rows(pepbi_train_path)
    train_supplement = []
    full_keys = {(r["peptide_sequence"], tuple(r["pdb_ids"])) for r in full_refs}
    for r in train_ref:
        key = (r["peptide_sequence"], tuple(sorted(pdb_tokens(r["pdb_id"]))))
        if key not in full_keys:
            train_supplement.append({"source": "PEPBI_V4_training_subset_supplement", "source_row": r["source_row"],
                     "complex_name": r["complex_name"], "peptide_sequence": r["peptide_sequence"],
                     "protein_sequence": clean_protein_sequence(r["protein_sequence"]),
                     "pdb_ids": sorted(pdb_tokens(r["pdb_id"])), "dois": set(), "pmids": set()})
    refs = full_refs + train_supplement
    norm, ledger = _make_overlap_ledger(raw, cols, refs)
    # Outcome consistency is computed only after the one-shot prediction run.
    # Preflight itself must remain label/assay-blind.
    # Fail closed on unparseable sequence/target/label and strict source overlap.
    norm["eligible_canonical_9_21"] = norm.is_canonical & norm.peptide_sequence.str.len().between(9, 21)
    norm["has_target_sequence"] = norm.protein_sequence.map(valid_target_sequence)
    norm["has_dg"] = norm.delta_g_kcal_mol.notna()
    norm["pre_family_eligible"] = norm.eligible_canonical_9_21 & norm.has_target_sequence & norm.has_dg & (~norm.is_source_overlap)
    candidate = norm.loc[norm.pre_family_eligible].copy().reset_index(drop=True)
    if candidate.empty:
        raise RuntimeError("No candidate rows remain after source-overlap and canonical 9-21 aa filters.")
    # Hold out entire 40%-identity target families shared with the PEPBI reference set.
    ref_proteins = sorted({r["protein_sequence"] for r in refs if valid_target_sequence(r["protein_sequence"])})
    if len(ref_proteins) < 10:
        raise RuntimeError(
            f"Only {len(ref_proteins)} unique PEPBI target sequences are available for homology exclusion; "
            "refusing to call this an adequate target-family leakage audit."
        )
    mapping, cluster_manifest = _mmseqs_cluster(ref_proteins, candidate.protein_sequence.tolist(),
                                                out_dir / "target_clustering", identity=mmseqs_identity,
                                                coverage=mmseqs_coverage)
    candidate["target_family_cluster"] = candidate.protein_sequence.map(mapping)
    train_cluster_ids = set(cluster_manifest.pop("train_cluster_ids"))
    candidate["shares_pepbi_target_family"] = candidate.target_family_cluster.isin(train_cluster_ids)
    family_excluded = candidate.loc[candidate.shares_pepbi_target_family].copy()
    clean = candidate.loc[~candidate.shares_pepbi_target_family].copy().reset_index(drop=True)
    if clean.empty:
        raise RuntimeError("No ProPepBA records remain after PEPBI target-family exclusion.")
    if clean.target_family_cluster.nunique() < 5:
        raise RuntimeError(f"Only {clean.target_family_cluster.nunique()} target-family clusters remain; too few for a useful macro-family evaluation.")
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(out_dir / "propepba_overlap_exclusion_ledger.csv", index=False)
    preflight_norm = norm.drop(columns=[
        "delta_g_kcal_mol", "kd_reported", "kd_column", "temperature",
        "temperature_column", "pH", "assay"
    ], errors="ignore")
    preflight_norm.to_csv(out_dir / "propepba_normalized_source_audit.csv", index=False)
    family_excluded.drop(columns=["delta_g_kcal_mol", "kd_reported", "kd_column", "temperature",
                                  "temperature_column", "pH", "assay"], errors="ignore").to_csv(
        out_dir / "propepba_target_family_exclusions.csv", index=False)
    # Preflight is fully label/assay-blind: no affinity, assay or condition values
    # are exported before the frozen one-shot evaluation.
    clean.drop(columns=["delta_g_kcal_mol", "kd_reported", "kd_column", "temperature",
                        "temperature_column", "pH", "assay"], errors="ignore").to_csv(
        out_dir / "propepba_strict_external_test_cohort_manifest.csv", index=False)
    summary = {
        "created_utc": utc_now(),
        "propepba_source": str(propepba_path.resolve()), "propepba_sha256": sha256_file(propepba_path),
        "pepbi_reference_source": str(pepbi_reference_path.resolve()), "pepbi_reference_sha256": sha256_file(pepbi_reference_path),
        "pepbi_training_source": str(pepbi_train_path.resolve()), "pepbi_training_sha256": sha256_file(pepbi_train_path),
        "n_propepba_raw_rows": int(len(raw)),
        "reported_delta_g_consistency_audit": {
            "status": "deferred_until_after_frozen_external_predictions",
            "outcomes_not_exported_during_preflight": True,
        },
        "n_pepbi_full_reference_rows": int(len(full_refs)),
        "n_v4_training_rows_checked_as_supplement": int(len(train_ref)),
        "n_additional_v4_reference_records_not_already_in_full_reference": int(len(train_supplement)),
        "n_pepbi_reference_records_used_for_overlap_and_clustering": int(len(refs)),
        "n_unique_pepbi_target_sequences_for_homology_audit": int(len(ref_proteins)),
        "n_propepba_source_overlap_excluded": int(norm.is_source_overlap.sum()),
        "n_excluded_exact_peptide_sequence": int(ledger.exact_peptide_match.sum()),
        "n_excluded_shared_pdb": int(ledger.overlap_reasons.str.contains("shared_pdb_id", regex=False).sum()),
        "n_excluded_shared_doi": int(ledger.overlap_reasons.str.contains("shared_doi", regex=False).sum()),
        "n_excluded_shared_pmid": int(ledger.overlap_reasons.str.contains("shared_pmid", regex=False).sum()),
        "n_canonical_9_21_with_target_and_dg_before_family_filter": int(len(candidate)),
        "n_target_family_overlap_excluded": int(len(family_excluded)),
        "n_strict_external_test_rows": int(len(clean)),
        "n_strict_external_unique_peptides": int(clean.peptide_sequence.nunique()),
        "n_strict_external_target_families": int(clean.target_family_cluster.nunique()),
        "target_clustering": cluster_manifest,
        "overlap_policy": "Conservative multi-key exclusion by shared PDB ID, DOI, PMID, or exact peptide sequence. The key counts are non-mutually-exclusive. Raw ProPepBA source CSV is never modified; every excluded row remains in an auditable ledger.",
        "peptide_length_policy": "9-21 aa to match the existing V4 PEPBI training population.",
        "endpoint_policy": "Use the ProPepBA-reported DeltaG (kcal/mol) field only. No fallback conversion from Kd is performed. Missing DeltaG records are excluded.",
        "target_family_policy": "MMseqs2 operational target-sequence clustering at 40% identity and 50% bidirectional coverage using the full PEPBI reference and remaining ProPepBA target sequences; any test cluster containing a PEPBI reference sequence is excluded. These clusters are not asserted as formal biological families.",
        "limitations": ["ProPepBA values are retrospective database records, not prospectively generated candidates.",
                        "The V4 P5 model uses peptide-only features and does not explicitly encode the target protein sequence.",
                        "The model is peptide-only and does not use the target protein sequence; the test evaluates cross-target transport of a target-agnostic score model, not a target-conditioned affinity predictor.",
                        "ProPepBA ΔG is calculated from experimental Kd and temperature where temperature is available; PEPBI training ΔG is compiled from ITC thermodynamic data, so assay/endpoint heterogeneity must be reported.",
                        "The evaluation can reveal poor cross-target generalization; it cannot establish HERV-K Env activity."]
    }
    (out_dir / "p5_v5_preflight_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return clean, raw, summary, pd.DataFrame([{"n_raw": len(raw), "n_overlap": int(norm.is_source_overlap.sum()),
                                                "n_family_excluded": len(family_excluded), "n_test": len(clean)}])


def run_external(propepba_path: Path, pepbi_reference_path: Path, pepbi_train_path: Path,
                 out_dir: Path, *, n_bootstrap: int = 100, seed: int = 20261110,
                 mmseqs_identity: float = .40, mmseqs_coverage: float = .50) -> dict[str, Any]:
    seal = out_dir / "external_eval_sealed.json"
    prior_predictions = out_dir / "p5_v5a_external_predictions.csv"
    if seal.exists():
        raise RuntimeError(f"This V5 output directory is already sealed: {seal}. Do not rerun on the same external test set.")
    if prior_predictions.exists():
        raise RuntimeError(
            f"A prior external prediction file already exists in {out_dir}. "
            "Refusing to overwrite or re-open the same test set. Preserve it and use a new, pre-registered run directory only for a genuinely distinct dataset/version."
        )
    # First-stage audit and strict external cohort freeze.
    clean, raw, preflight, _ = load_and_filter(propepba_path, pepbi_reference_path, pepbi_train_path,
                                               out_dir, mmseqs_identity=mmseqs_identity,
                                               mmseqs_coverage=mmseqs_coverage)
    claim_path = claim_external_dataset_once(
        preflight["propepba_sha256"], preflight["pepbi_reference_sha256"],
        preflight["pepbi_training_sha256"], out_dir)
    # PEPBI-only training and hyperparameter selection.
    Xp3, Xp5, y_train, train_groups, train_sequences, train_manifest = _training_data(pepbi_train_path)
    # Build external features with the exact same C score and frozen peptide vectorizer.
    p3_native_map = p3._native_scores(sorted(set(clean.peptide_sequence.tolist())))
    for c in CHEM_COLS:
        clean[c] = clean.peptide_sequence.map(lambda s: base.peptide_descriptors(s)[c])
    clean["native_sequence_score"] = clean.peptide_sequence.map(p3_native_map)
    Xext_p3 = clean[["native_sequence_score"]].to_numpy(float)
    Xext_p5 = clean[["native_sequence_score", *CHEM_COLS]].to_numpy(float)
    y_ext = clean.delta_g_kcal_mol.to_numpy(float)
    test_groups = clean.target_family_cluster.astype(str).to_numpy()

    models, alpha_info = _fit_final_models(Xp3, Xp5, y_train, train_groups)
    pred_mean_p3 = v4._fit_ridge(Xp3, y_train, Xext_p3, alpha_info["alpha_p3"], None)
    pred_point_p5 = v4._fit_ridge(Xp5, y_train, Xext_p5, alpha_info["alpha_p5"], v4._sample_weights(train_groups))
    pred_training_mean = np.full(len(y_ext), float(np.mean(y_train)), dtype=float)

    # P5-C calibrator: leave-one-PEPBI-binding-group-out, group-max standardized residuals.
    cal_df, q, cal_info = _calibration_oof(Xp5, y_train, train_groups,
                                           n_members=max(30, min(n_bootstrap, 100)), seed=seed)
    pred_mean_ens, pred_sd, member_summary = _bootstrap_predict(
        Xp5, y_train, train_groups, Xext_p5, alpha=alpha_info["alpha_p5"],
        n_members=n_bootstrap, seed=seed + 10000, dataset_name="ProPepBA_external")

    pred = clean[["entry_id", "peptide_sequence", "protein_sequence", "uniprot_id", "protein_name",
                  "pdb_ids", "dois", "pmids", "assay", "pH", "temperature", "kd_reported",
                  "target_family_cluster", "delta_g_kcal_mol"]].copy()
    pred["training_global_mean_prediction"] = pred_training_mean
    pred["P3_native_sequence_only_prediction"] = pred_mean_p3
    pred["P5_V4_binding_balanced_point_prediction"] = pred_point_p5
    pred["P5_V4_bootstrap_mean_prediction"] = pred_mean_ens
    pred["P5_V4_bootstrap_sd"] = pred_sd
    for c, mult in q.items():
        if np.isfinite(mult):
            pred[f"PI{c}_lower"] = pred_mean_ens - mult * pred_sd
            pred[f"PI{c}_upper"] = pred_mean_ens + mult * pred_sd
        else:
            pred[f"PI{c}_lower"] = np.nan
            pred[f"PI{c}_upper"] = np.nan
    pred.to_csv(out_dir / "p5_v5a_external_predictions.csv", index=False)
    cal_df.to_csv(out_dir / "p5_v5c_pepbi_oof_calibration.csv", index=False)

    metrics = []
    metrics.append(_cluster_metrics(y_ext, pred_training_mean, test_groups, "training_global_mean_baseline")[0])
    metrics.append(_cluster_metrics(y_ext, pred_mean_p3, test_groups, MODEL_P3)[0])
    metrics.append(_cluster_metrics(y_ext, pred_point_p5, test_groups, MODEL_P5)[0])
    metric_df = pd.DataFrame(metrics)
    metric_df.to_csv(out_dir / "p5_v5a_external_metrics.csv", index=False)
    paired_vs_p3 = _paired_cluster_bootstrap(y_ext, pred_mean_p3, pred_point_p5, test_groups,
                                              reference_label=MODEL_P3, challenger_label=MODEL_P5)
    paired_vs_mean = _paired_cluster_bootstrap(y_ext, pred_training_mean, pred_point_p5, test_groups,
                                                reference_label="training_global_mean_baseline", challenger_label=MODEL_P5,
                                                seed=seed + 1)
    mean_g = _cluster_metrics(y_ext, pred_training_mean, test_groups, "training_global_mean_baseline")[1].rename(columns={"mae": "training_mean_mae"})
    p3g = _cluster_metrics(y_ext, pred_mean_p3, test_groups, MODEL_P3)[1].rename(columns={"mae": "p3_mae"})
    p5g = _cluster_metrics(y_ext, pred_point_p5, test_groups, MODEL_P5)[1].rename(columns={"mae": "p5_mae"})
    fam_g = mean_g.merge(p3g, on=["target_family_cluster", "n_measurements"], how="inner", validate="one_to_one")
    fam_g = fam_g.merge(p5g, on=["target_family_cluster", "n_measurements"], how="inner", validate="one_to_one")
    fam_g.to_csv(out_dir / "p5_v5a_external_target_cluster_metrics.csv", index=False)
    assay_df = pd.concat([
        _assay_stratified_metrics(y_ext, pred_training_mean, clean.assay.to_numpy(str), "training_global_mean_baseline"),
        _assay_stratified_metrics(y_ext, pred_mean_p3, clean.assay.to_numpy(str), MODEL_P3),
        _assay_stratified_metrics(y_ext, pred_point_p5, clean.assay.to_numpy(str), MODEL_P5),
    ], ignore_index=True)
    assay_df.to_csv(out_dir / "p5_v5a_external_assay_stratified_metrics.csv", index=False)

    # P5-C: interval empirical coverage and uncertainty ranking, all frozen before test metrics.
    interval_rows = []
    coverage_errors = []
    for c in (50, 80, 90, 95):
        lo = pred[f"PI{c}_lower"].to_numpy(float)
        hi = pred[f"PI{c}_upper"].to_numpy(float)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            interval_rows.append({"nominal_coverage": c / 100.0, "empirical_coverage": None,
                                  "mean_width": None, "interval_score": None,
                                  "status": "not_estimable_from_10_independent_PEPBI_calibration_groups"})
            continue
        covered = (y_ext >= lo) & (y_ext <= hi)
        empirical = float(np.mean(covered))
        macro_cluster_coverage = float(np.mean([covered[test_groups == g].mean() for g in sorted(set(test_groups.tolist()))]))
        width = float(np.mean(hi - lo))
        macro_cluster_width = float(np.mean([(hi[test_groups == g] - lo[test_groups == g]).mean()
                                              for g in sorted(set(test_groups.tolist()))]))
        score = _interval_score(y_ext, lo, hi, alpha=1.0 - c / 100.0)
        coverage_errors.append(abs(macro_cluster_coverage - c / 100.0))
        interval_rows.append({"nominal_coverage": c / 100.0, "pooled_empirical_coverage": empirical,
                              "macro_target_cluster_coverage": macro_cluster_coverage,
                              "mean_width_kcal_mol": width, "macro_target_cluster_mean_width_kcal_mol": macro_cluster_width,
                              "interval_score": score,
                              "macro_cluster_coverage_error": macro_cluster_coverage - c / 100.0,
                              "status": "evaluated_on_external_test_labels_descriptive_no_ood_guarantee"})
    interval_df = pd.DataFrame(interval_rows)
    interval_df.to_csv(out_dir / "p5_v5c_external_interval_audit.csv", index=False)
    abs_err = np.abs(y_ext - pred_mean_ens)
    risk_df, risk_summary = _risk_coverage(pred_sd, abs_err, test_groups, seed=seed)
    risk_df.to_csv(out_dir / "p5_v5c_external_risk_coverage.csv", index=False)
    cluster_unc = np.asarray([float(np.mean(pred_sd[test_groups == g])) for g in sorted(set(test_groups.tolist()))])
    cluster_err = np.asarray([float(np.mean(abs_err[test_groups == g])) for g in sorted(set(test_groups.tolist()))])
    rho = spearmanr(cluster_unc, cluster_err) if len(cluster_unc) >= 3 else None
    reliability = {
        "calibration": cal_info,
        "group_conformal_multipliers": q,
        "intervals": interval_rows,
        "mean_absolute_macro_cluster_coverage_error": float(np.mean(coverage_errors)) if coverage_errors else None,
        "macro_target_cluster_uncertainty_error_spearman_rho": float(rho.statistic) if rho is not None else None,
        "macro_target_cluster_uncertainty_error_p_descriptive_only": float(rho.pvalue) if rho is not None else None,
        "risk_coverage": risk_summary,
        "warning": "These are empirical out-of-domain results. PEPBI calibration groups and ProPepBA target families are not assumed exchangeable; no guaranteed conformal coverage is claimed. ECE is not used because these are regression intervals, not class probabilities."
    }
    (out_dir / "p5_v5c_external_reliability.json").write_text(json.dumps(reliability, indent=2) + "\n")

    raw_for_mutation = raw
    raw_cols = _match_propepba_columns(raw_for_mutation)
    mutation_summary = _mutation_inventory(clean, raw_for_mutation, raw_cols, out_dir)

    hotspot_status = {
        "status": "NOT_VALIDATED_BY_PROPEPBA",
        "reason": "ProPepBA ΔΔG is peptide-side mutant ΔG minus wild-type peptide ΔG. Current P5-H is trained on SKEMPI protein-interface mutations; these are different mutation sides and prediction tasks.",
        "propepba_use": "Inventory peptide-side and protein-side mutation annotations separately; do not score the existing P5-H model with peptide-side ΔΔG.",
        "candidate_external_source_for_future_p5h": {
            "name": "NM_single.xls single-mutation set",
            "source": "NIH/NLM Mutation_binding supplementary dataset",
            "reported_size": 242,
            "reported_complexes": 9,
            "source_paper_doi": "10.1021/ct401022c",
            "download_index": "https://ftp.ncbi.nih.gov/pub/panch/Mutation_binding/",
            "compatibility_status": "Candidate only. Schema, experimental endpoint, structure IDs, chain numbering, and location-feature compatibility must be audited before a frozen external evaluation. The source paper describes it as a separate non-SKEMPI set.",
        },
        "no_external_p5h_score_reported": True,
    }
    (out_dir / "p5_v5h_external_status.json").write_text(json.dumps(hotspot_status, indent=2) + "\n")

    summary = {
        "run_timestamp_utc": utc_now(),
        "protocol": "P5-V5 single-pass external verification; no tuning or feature selection uses ProPepBA labels.",
        "propepba_article_doi": PROPEPBA_DOI,
        "pepbi_source_doi": PEPBI_DOI,
        "preflight": preflight,
        "single_pass_dataset_claim": str(claim_path.resolve()),
        "training": train_manifest,
        "locked_model_protocol": {"P3_alpha_selected_on_PEPBI_only": float(alpha_info["alpha_p3"]),
                                  "P5_alpha_selected_on_PEPBI_only": float(alpha_info["alpha_p5"]),
                                  "P5_model": MODEL_P5, "P5_features": ["native_sequence_score", *CHEM_COLS],
                                  "P5_weighting": "equal total weight per PEPBI binding group",
                                  "coefficient_status": "No serialized V4 coefficient artifact was supplied. Final Ridge coefficients are refit using PEPBI training rows and the V4-selected feature/weighting protocol; ProPepBA labels are never used to fit or tune.",
                                  "test_target_features_used": False},
        "external_metrics": metrics,
        "paired_target_cluster_comparison_vs_p3": paired_vs_p3,
        "paired_target_cluster_comparison_vs_training_mean": paired_vs_mean,
        "reliability": reliability,
        "mutation_endpoint_audit": mutation_summary,
        "reported_delta_g_consistency_audit_after_prediction": _reported_dg_consistency_audit(clean),
        "scientific_claim_boundary": {
            "affinity_prediction": "This is the first independent ProPepBA assessment of the frozen peptide-only V4 P5-A feature set, conditional on the declared exclusions and compatible DeltaG field. It is not an HERV-K-specific result.",
            "hotspot_transfer": "Not established by ProPepBA: its published DeltaDeltaG is defined for peptide-side mutations and is not an external test of the SKEMPI protein-interface mutation classifier. NM_single.xls is identified as a candidate separate single-mutation cohort but has not yet passed schema/feature-compatibility review.",
            "experimental_activity": "Not established. No physical binding, neutralization, or biological activity assay is included in this computational benchmark."
        },
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit_learn": sklearn.__version__, "module_sha256": sha256_file(Path(__file__))},
        "outputs": ["p5_v5a_external_predictions.csv", "p5_v5a_external_metrics.csv",
                    "p5_v5a_external_target_family_metrics.csv", "p5_v5c_pepbi_oof_calibration.csv",
                    "p5_v5a_external_assay_stratified_metrics.csv", "p5_v5c_external_interval_audit.csv",
                    "p5_v5c_external_risk_coverage.csv", "p5_v5c_external_reliability.json",
                    "propepba_mutation_endpoint_inventory.csv", "p5_v5h_external_status.json"],
        "interpretation": "A performance decrease is a valid external generalization result and must be reported without retuning. A performance increase remains benchmark-specific until independently replicated."
    }
    (out_dir / "p5_v5_external_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    code_provenance = {}
    for rel in [
        "prototype4/phase5_v5_external.py",
        "prototype4/phase5_v4.py",
        "prototype4/phase5_predictive_extensions.py",
        "prototype4/target_context_external_validation.py",
        "c/bridge.py",
        "c/libsafety.so",
    ]:
        candidate = ROOT / rel
        code_provenance[rel] = {
            "present": candidate.is_file(),
            "sha256": sha256_file(candidate) if candidate.is_file() else None,
        }
    seal_payload = {"sealed_utc": utc_now(), "summary_sha256": sha256_file(out_dir / "p5_v5_external_summary.json"),
                    "predictions_sha256": sha256_file(out_dir / "p5_v5a_external_predictions.csv"),
                    "raw_propepba_sha256": preflight["propepba_sha256"],
                    "single_pass_dataset_claim_sha256": sha256_file(claim_path),
                    "pepbi_reference_sha256": preflight["pepbi_reference_sha256"],
                    "pepbi_training_sha256": preflight["pepbi_training_sha256"],
                    "frozen_code_hashes": code_provenance,
                    "single_pass_policy": "This output directory is sealed; do not rerun/tune against this test set."}
    (out_dir / "external_eval_sealed.json").write_text(json.dumps(seal_payload, indent=2) + "\n")
    print("[P5-V5] External evaluation complete and sealed.")
    print(metric_df.to_string(index=False))
    print(json.dumps({"vs_P3": paired_vs_p3, "vs_training_mean": paired_vs_mean}, indent=2))
    print(json.dumps(mutation_summary, indent=2))
    return summary


def preflight_only(propepba_path: Path, pepbi_reference_path: Path, pepbi_train_path: Path,
                   out_dir: Path, mmseqs_identity: float = .40, mmseqs_coverage: float = .50) -> dict[str, Any]:
    _, raw, summary, _ = load_and_filter(propepba_path, pepbi_reference_path, pepbi_train_path,
                                         out_dir, mmseqs_identity=mmseqs_identity,
                                         mmseqs_coverage=mmseqs_coverage)
    cols = _match_propepba_columns(raw)
    inventory = _mutation_inventory(pd.DataFrame([{
        "source_row_index": i, "entry_id": clean_text(raw.iloc[i].get(cols["entry_id"], f"row_{i}")) if cols["entry_id"] else f"row_{i}"
    } for i in range(len(raw))]), raw, cols, out_dir)
    summary["mutation_inventory"] = inventory
    summary["reported_delta_g_consistency_audit"] = {
        "status": "computed internally for source QC; outcome-level values withheld from preflight output",
        "outcome_metrics_not_opened": True,
    }
    (out_dir / "p5_v5_preflight_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def inspect_mutation_source_schema(input_path: Path, out_dir: Path) -> dict[str, Any]:
    """Inspect spreadsheet/CSV headers without exporting mutation outcomes or row values.

    This is a schema-only gate for the independent NM_single.xls candidate source.
    It deliberately does not calculate metrics, fit models, or print measurement values.
    """
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    sheets: dict[str, pd.DataFrame] = {}
    if suffix in {".xls", ".xlsx", ".xlsm"}:
        engine = "xlrd" if suffix == ".xls" else "openpyxl"
        try:
            book = pd.ExcelFile(path, engine=engine)
        except ImportError as exc:
            dep = "xlrd" if suffix == ".xls" else "openpyxl"
            raise RuntimeError(f"Reading {suffix} requires {dep} in the active venv: python3 -m pip install {dep}") from exc
        for sheet in book.sheet_names:
            sheets[sheet] = pd.read_excel(book, sheet_name=sheet, header=None, dtype=str)
    elif suffix == ".csv":
        sheets["csv"] = pd.read_csv(path, header=None, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    else:
        raise ValueError("Supported schema-inspection formats: .xls, .xlsx, .xlsm, .csv")

    report = {
        "source_file": str(path.resolve()),
        "source_sha256": sha256_file(path),
        "schema_only": True,
        "outcome_values_exported": False,
        "sheets": {},
        "next_gate": "Manually map mutation, chain, residue position, wild-type/mutant, complex/PDB, experimental endpoint, temperature, and source identifiers before implementing an external P5-H score. No model was run.",
    }
    for name, frame in sheets.items():
        candidates = []
        scan_n = min(12, len(frame))
        header_terms = ("pdb", "structure", "mutation", "chain", "residue", "position",
                        "wild", "mutant", "delta", "ddg", "affinity", "kd", "temperature",
                        "complex", "protein", "peptide", "binding", "energy", "pmid", "doi")
        for i in range(scan_n):
            row = [clean_text(x) for x in frame.iloc[i].tolist()]
            nonempty = [x for x in row if x]
            normalized = [norm_header(x) for x in nonempty]
            header_hits = sum(any(term in cell for term in header_terms) for cell in normalized)
            # Only output likely header rows. Never serialize arbitrary example/data rows.
            if nonempty and header_hits >= 2:
                candidates.append({"row_index_zero_based": i, "nonempty_cell_count": len(nonempty),
                                   "header_term_hits": int(header_hits), "candidate_column_names": nonempty})
        report["sheets"][str(name)] = {
            "n_rows": int(len(frame)), "n_columns": int(frame.shape[1]),
            "candidate_header_rows_first_12": candidates,
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "p5_v5h_independent_mutation_source_schema.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    report["schema_report_path"] = str(target.resolve())
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


PREDICTION_LEDGER_FIELDS = {"schema_version", "timestamp_utc", "prediction_run_id", "model_version",
                            "model_source_path", "model_source_sha256", "native_backend_path", "native_backend_sha256", "target_structure_path", "target_structure_id", "target_structure_sha256", "target_chain", "target_site",
                            "candidate_id", "sequence", "sequence_sha256", "prediction_score_name",
                            "prediction_score", "prediction_score_units", "score_direction",
                            "estimated_error", "uncertainty_method", "source_csv_sha256",
                            "source_row_number", "previous_record_sha256", "record_sha256"}
FORBIDDEN_ASSAY_FIELDS = {"kd", "kd_nm", "kd_m", "kon", "koff", "ic50", "ec50", "activity",
                         "neutralization", "binding_assay", "experimental_dg", "assay_result", "measured_activity"}


def is_assay_or_measurement_column(column: Any) -> bool:
    key = norm_header(column).replace(" ", "_")
    tokens = ("kd", "kon", "koff", "ic50", "ec50", "dissociation_constant", "binding_affinity",
              "neutralization", "experimental", "measured", "assay", "spr", "bli", "itc", "elisa", "ddg")
    return key in FORBIDDEN_ASSAY_FIELDS or any(t in key for t in tokens)


def _json_hash(record: dict[str, Any]) -> str:
    return sha256_text(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def register_prediction_file(input_csv: Path, ledger_path: Path, *, model_version: str,
                             prediction_run_id: str, target_structure_id: str = "9SYA",
                             target_structure_path: Path | None = None, model_source_path: Path | None = None,
                             native_backend_path: Path | None = None, target_chain: str = "",
                             target_site: str = "Arg203/Arg205", sequence_column: str = "Sequence",
                             score_column: str = "Overall Score", score_name: str = "overall_score",
                             score_units: str = "unitless", score_direction: str = "higher_is_better",
                             estimated_error_column: str = "", uncertainty_method: str = "") -> dict[str, Any]:
    df = _read_csv(input_csv)
    forbidden = sorted(c for c in df.columns if is_assay_or_measurement_column(c))
    if forbidden:
        raise ValueError(f"Prediction-only registry refuses files containing assay/measurement columns: {forbidden}")
    if sequence_column not in df.columns or score_column not in df.columns:
        raise ValueError(f"Candidate file needs columns {sequence_column!r} and {score_column!r}; found {list(df.columns)}")
    if not model_version.strip() or not prediction_run_id.strip():
        raise ValueError("model_version and prediction_run_id are required")
    if score_direction not in {"higher_is_better", "lower_is_better", "unknown"}:
        raise ValueError("score_direction must be higher_is_better, lower_is_better, or unknown")
    if target_structure_path is None or not Path(target_structure_path).is_file():
        raise ValueError("A local target-structure file is required so the prospective record can bind to its SHA-256 hash.")
    target_hash = sha256_file(target_structure_path)
    model_source_path = Path(model_source_path) if model_source_path else Path(v4.__file__)
    if not model_source_path.is_file():
        raise FileNotFoundError(f"Model source for provenance hash not found: {model_source_path}")
    model_hash = sha256_file(model_source_path)
    if native_backend_path is None:
        default_backend = ROOT / "c" / "libsafety.so"
        native_backend_path = default_backend if default_backend.is_file() else None
    if native_backend_path is not None:
        native_backend_path = Path(native_backend_path)
        if not native_backend_path.is_file():
            raise FileNotFoundError(f"Native backend for provenance hash not found: {native_backend_path}")
        native_backend_hash = sha256_file(native_backend_path)
    else:
        native_backend_hash = None
    source_hash = sha256_file(input_csv)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    previous = "GENESIS"
    if ledger_path.exists():
        audit = audit_prediction_ledger(ledger_path)
        if not audit["valid"]:
            raise RuntimeError("Existing prediction ledger failed hash-chain audit; refusing to append.")
        lines = ledger_path.read_text(encoding="utf-8").splitlines()
        if lines:
            existing = [json.loads(line) for line in lines]
            if any(rec.get("prediction_run_id") == prediction_run_id for rec in existing):
                raise ValueError(f"prediction_run_id already exists in ledger: {prediction_run_id}")
            previous = existing[-1]["record_sha256"]
    records = []
    stamp = utc_now()
    for idx, row in df.iterrows():
        seq = clean_sequence(row[sequence_column])
        if not canonical_sequence(seq):
            raise ValueError(f"Invalid/unmodified canonical amino-acid sequence at source row {idx + 2}")
        score = finite_float(row[score_column])
        if score is None:
            raise ValueError(f"Non-finite prediction score at source row {idx + 2}")
        err = finite_float(row[estimated_error_column]) if estimated_error_column and estimated_error_column in df.columns else None
        candidate_id = sha256_text("|".join([sha256_text(seq), target_structure_id, target_chain, target_site]))[:20]
        payload = {
            "schema_version": 1, "timestamp_utc": stamp, "prediction_run_id": prediction_run_id,
            "model_version": model_version, "model_source_path": str(Path(model_source_path).resolve()), "model_source_sha256": model_hash,
            "native_backend_path": str(native_backend_path.resolve()) if native_backend_path else None,
            "native_backend_sha256": native_backend_hash,
            "target_structure_path": str(Path(target_structure_path).resolve()),
            "target_structure_id": target_structure_id,
            "target_structure_sha256": target_hash, "target_chain": target_chain, "target_site": target_site,
            "candidate_id": candidate_id, "sequence": seq, "sequence_sha256": sha256_text(seq),
            "prediction_score_name": score_name, "prediction_score": score,
            "prediction_score_units": score_units, "score_direction": score_direction,
            "estimated_error": err, "uncertainty_method": uncertainty_method,
            "source_csv_sha256": source_hash, "source_row_number": int(idx + 2),
            "previous_record_sha256": previous,
        }
        digest = _json_hash(payload)
        record = {**payload, "record_sha256": digest}
        records.append(record)
        previous = digest
    with ledger_path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
    manifest = {"created_or_updated_utc": stamp, "ledger_path": str(ledger_path.resolve()),
                "ledger_sha256": sha256_file(ledger_path), "records_total": sum(1 for _ in ledger_path.open(encoding="utf-8")),
                "records_appended": len(records), "last_record_sha256": previous,
                "source_csv_sha256": source_hash, "model_source_sha256": model_hash,
                "model_source_path": str(model_source_path.resolve()),
                "native_backend_sha256": native_backend_hash,
                "native_backend_path": str(native_backend_path.resolve()) if native_backend_path else None,
                "target_structure_id": target_structure_id,
                "target_structure_sha256": target_hash,
                "policy": "Prediction-only hash-chained log. No assay or measured-activity fields are stored. Hashes make edits detectable, not mathematically impossible.",
                "activity_claim": "No physical binding or biological activity is asserted."}
    manifest_path = ledger_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def audit_prediction_ledger(ledger_path: Path) -> dict[str, Any]:
    if not ledger_path.is_file():
        raise FileNotFoundError(ledger_path)
    previous = "GENESIS"
    n = 0
    errors = []
    for line_no, line in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"line_{line_no}: invalid_json")
            continue
        missing_fields = sorted(PREDICTION_LEDGER_FIELDS - set(rec))
        if missing_fields:
            errors.append(f"line_{line_no}: missing_required_fields:{missing_fields}")
        if rec.get("schema_version") != 1:
            errors.append(f"line_{line_no}: unsupported_schema_version")
        stored = rec.get("record_sha256", "")
        payload = {k: v for k, v in rec.items() if k != "record_sha256"}
        if rec.get("previous_record_sha256") != previous:
            errors.append(f"line_{line_no}: previous_hash_mismatch")
        if _json_hash(payload) != stored:
            errors.append(f"line_{line_no}: record_hash_mismatch")
        if sha256_text(clean_sequence(rec.get("sequence", ""))) != rec.get("sequence_sha256"):
            errors.append(f"line_{line_no}: sequence_hash_mismatch")
        forbidden = sorted(k for k in rec if is_assay_or_measurement_column(k))
        if forbidden:
            errors.append(f"line_{line_no}: assay_fields_present:{forbidden}")
        previous = stored
        n += 1
    return {"valid": not errors, "records": n, "errors": errors,
            "ledger_sha256": sha256_file(ledger_path), "last_record_sha256": previous,
            "note": "Tamper-evident hash chain; local filesystem permissions and backups remain necessary for operational protection."}


def run_self_test() -> dict[str, Any]:
    """Fast local tests for overlap logic, protein normalization, conformal limits and registry integrity."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="p5v5_selftest_") as td:
        tmp = Path(td)
        assert canonical_sequence("ACDEFGHIK")
        assert not canonical_sequence("ACDEFGHIX")
        assert valid_target_sequence(clean_protein_sequence("MKWVTFISLLLLFSSAYSRGVFRRXXXXXX"))
        assert "X" in clean_protein_sequence("MKWVTFIS*?X")
        refs = [{"pdb_ids": ["1ABC"], "dois": ["10.1000/test"], "pmids": ["12345678"],
                 "peptide_sequence": "ACDEFGHIK", "protein_sequence": "M" * 100}]
        pro = pd.DataFrame([{
            "Entry ID": "overlap_all", "Peptide Sequence": "ACDEFGHIK", "Protein Sequence": "M" * 100,
            "PDB Complex": "1ABC", "DOI": "10.1000/test", "PMID": "12345678", "ΔG (kcal/mol)": "-7.2"
        }, {
            "Entry ID": "clean_unique", "Peptide Sequence": "KLMNPQRST", "Protein Sequence": "M" * 100,
            "PDB Complex": "2XYZ", "DOI": "10.2000/other", "PMID": "87654321", "ΔG (kcal/mol)": "-6.1"
        }])
        cols = {"entry_id": "Entry ID", "peptide": "Peptide Sequence", "protein": "Protein Sequence",
                "pdb": "PDB Complex", "doi": "DOI", "pmid": "PMID", "dg": "ΔG (kcal/mol)",
                "uniprot": None, "protein_name": None, "assay": None, "ph": None, "temperature": None,
                "kd": None}
        norm, ledger = _make_overlap_ledger(pro, cols, refs)
        assert bool(ledger.loc[0, "exclude_from_strict_test"])
        assert not bool(ledger.loc[1, "exclude_from_strict_test"])
        assert math.isinf(_conformal_group_quantile([1.0] * 10, .95))
        assert math.isfinite(_conformal_group_quantile([1.0] * 10, .90))
        assert is_assay_or_measurement_column("Kd (nM)")
        assert is_assay_or_measurement_column("SPR assay result")
        candidates = tmp / "candidates.csv"
        pd.DataFrame({"Sequence": ["ACDEFGHIK", "KLMNPQRST"], "Overall Score": [0.3, 0.6]}).to_csv(candidates, index=False)
        ledger_path = tmp / "predictions.jsonl"
        target_file = tmp / "9SYA.cif"
        target_file.write_text("synthetic target structure placeholder for hash-chain unit test\n")
        register_prediction_file(candidates, ledger_path, model_version="selftest_v5",
                                 prediction_run_id="selftest_001", target_structure_id="9SYA",
                                 target_structure_path=target_file)
        audit = audit_prediction_ledger(ledger_path)
        assert audit["valid"] and audit["records"] == 2
        first_record = json.loads(ledger_path.read_text(encoding="utf-8").splitlines()[0])
        assert "target_structure_sha256" in first_record
        assert "model_source_sha256" in first_record
        assert "native_backend_sha256" in first_record
        payload = ledger_path.read_text(encoding="utf-8")
        ledger_path.write_text(payload.replace("ACDEFGHIK", "ACDEFGHIL", 1), encoding="utf-8")
        audit_after_tamper = audit_prediction_ledger(ledger_path)
        assert not audit_after_tamper["valid"]
        schema_input = tmp / "nm_schema.csv"
        schema_input.write_text("PDB,Mutation,DeltaDeltaG\n1ABC,A12V,1.2\n", encoding="utf-8")
        schema_out = tmp / "schema_out"
        schema_report = inspect_mutation_source_schema(schema_input, schema_out)
        assert schema_report["schema_only"] and not schema_report["outcome_values_exported"]
        schema_text = (schema_out / "p5_v5h_independent_mutation_source_schema.json").read_text()
        assert "1.2" not in schema_text
        claim_dir = tmp / "claims"
        claim_external_dataset_once("a" * 64, "b" * 64, "c" * 64, tmp / "run1", claim_dir)
        claim_refused = False
        try:
            claim_external_dataset_once("a" * 64, "b" * 64, "c" * 64, tmp / "run2", claim_dir)
        except RuntimeError:
            claim_refused = True
        assert claim_refused
    result = {"status": "PASS", "tests": [
        "strict_peptide_vs_ambiguous_protein_sequence_handling",
        "multi_key_overlap_ledger",
        "finite_sample_group_conformal_limit",
        "prediction_registry_hash_chain",
        "tamper_detection",
        "assay_field_rejection",
        "independent_mutation_source_schema_only_audit",
        "single_pass_dataset_hash_claim"]}
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    for name in ("preflight", "run", "mutation-audit"):
        p = sub.add_parser(name)
        p.add_argument("--propepba", type=Path, default=DEFAULT_PROPEPBA)
        p.add_argument("--pepbi-reference", type=Path, default=DEFAULT_PEPBI_REFERENCE)
        p.add_argument("--pepbi-train", type=Path, default=DEFAULT_PEPBI_TRAIN)
        p.add_argument("--out", type=Path, default=DEFAULT_OUT)
        p.add_argument("--mmseqs-identity", type=float, default=.40)
        p.add_argument("--mmseqs-coverage", type=float, default=.50)
        if name == "run":
            p.add_argument("--bootstrap-members", type=int, default=100)
            p.add_argument("--seed", type=int, default=20261110)
    p = sub.add_parser("mutation-schema")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "prototype4/results/phase5/v5h_schema_audit")
    p = sub.add_parser("registry")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--ledger", type=Path, default=ROOT / "prototype4/results/phase5/candidate_validation/prospective_predictions_v5.jsonl")
    p.add_argument("--model-version", required=True)
    p.add_argument("--prediction-run-id", required=True)
    p.add_argument("--target-structure-id", default="9SYA")
    p.add_argument("--target-structure", type=Path, required=True)
    p.add_argument("--model-source", type=Path, help="Model/source file to SHA-256 hash; defaults to prototype4/phase5_v4.py")
    p.add_argument("--native-backend", type=Path, help="Optional native C shared library to hash; defaults to c/libsafety.so when present")
    p.add_argument("--target-chain", default="")
    p.add_argument("--target-site", default="Arg203/Arg205")
    p.add_argument("--sequence-column", default="Sequence")
    p.add_argument("--score-column", default="Overall Score")
    p.add_argument("--score-name", default="overall_score")
    p.add_argument("--score-units", default="unitless")
    p.add_argument("--score-direction", default="higher_is_better")
    p.add_argument("--estimated-error-column", default="")
    p.add_argument("--uncertainty-method", default="")
    p = sub.add_parser("registry-audit")
    p.add_argument("--ledger", type=Path, default=ROOT / "prototype4/results/phase5/candidate_validation/prospective_predictions_v5.jsonl")
    args = ap.parse_args()
    if args.command == "self-test":
        result = run_self_test()
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "preflight":
        preflight_only(args.propepba, args.pepbi_reference, args.pepbi_train, args.out,
                       args.mmseqs_identity, args.mmseqs_coverage)
    elif args.command == "run":
        run_external(args.propepba, args.pepbi_reference, args.pepbi_train, args.out,
                     n_bootstrap=args.bootstrap_members, seed=args.seed,
                     mmseqs_identity=args.mmseqs_identity, mmseqs_coverage=args.mmseqs_coverage)
    elif args.command == "mutation-audit":
        raw = _read_csv(args.propepba)
        cols = _match_propepba_columns(raw)
        # All rows are inventoried; no predictive model is run for this incompatible endpoint.
        dummy = pd.DataFrame([{"source_row_index": i, "entry_id": str(i)} for i in range(len(raw))])
        summary = _mutation_inventory(dummy, raw, cols, args.out)
        print(json.dumps(summary, indent=2))
    elif args.command == "mutation-schema":
        inspect_mutation_source_schema(args.input, args.out)
    elif args.command == "registry":
        res = register_prediction_file(args.input, args.ledger, model_version=args.model_version,
                                       prediction_run_id=args.prediction_run_id,
                                       target_structure_id=args.target_structure_id,
                                       target_structure_path=args.target_structure,
                                       model_source_path=args.model_source,
                                       native_backend_path=args.native_backend,
                                       target_chain=args.target_chain, target_site=args.target_site,
                                       sequence_column=args.sequence_column, score_column=args.score_column,
                                       score_name=args.score_name, score_units=args.score_units,
                                       score_direction=args.score_direction,
                                       estimated_error_column=args.estimated_error_column,
                                       uncertainty_method=args.uncertainty_method)
        print(json.dumps(res, indent=2))
    else:
        print(json.dumps(audit_prediction_ledger(args.ledger), indent=2))
        return 0 if audit_prediction_ledger(args.ledger)["valid"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
