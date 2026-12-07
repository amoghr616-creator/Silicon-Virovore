#!/usr/bin/env python3

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import inspect
import json
import math
import re
import sys

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DB = (
    ROOT / "prototype4/data/p4_closed_loop_registry.sqlite"
)

DEFAULT_FEATURES = (
    ROOT
    / "prototype4/results/phase6/"
    / "structural_feature_v3_pair_sasa/"
    / "p6_training_structural_features_v3.csv"
)

DEFAULT_OUTPUT = (
    ROOT
    / "prototype4/results/phase6/"
    / "integrated_training_v1"
)

LABEL_FUNCTION = "extract_single_mutation_effects"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_raw_id(value) -> str:
    if pd.isna(value):
        raise ValueError("MISSING_RAW_ID")

    result = str(value).strip()

    if re.fullmatch(r"\d+\.0+", result):
        result = result.split(".")[0]

    return result


def locate_canonical_function():
    """
    Locate the existing repository implementation.
    Never create a replacement experimental-label formula.
    """

    matches = []

    for path in ROOT.rglob("*.py"):

        if any(
            part in {
                ".venv",
                "__pycache__",
                "archive",
                "archives",
            }
            for part in path.parts
        ):
            continue

        try:
            tree = ast.parse(
                path.read_text(encoding="utf-8")
            )
        except (SyntaxError, OSError, UnicodeDecodeError):
            continue

        for node in tree.body:

            if (
                isinstance(node, ast.FunctionDef)
                and node.name == LABEL_FUNCTION
            ):
                matches.append(path)

    if len(matches) != 1:
        raise RuntimeError(
            "CANONICAL_LABEL_FUNCTION_NOT_UNIQUE. "
            f"Matches: {[str(p) for p in matches]}"
        )

    source_path = matches[0].resolve()

    relative = source_path.relative_to(ROOT).with_suffix("")

    module_name = ".".join(relative.parts)

    print(
        f"[INFO] Canonical label function: {source_path}"
    )

    module = importlib.import_module(module_name)

    function = getattr(
        module,
        LABEL_FUNCTION,
        None,
    )

    if not callable(function):
        raise RuntimeError(
            "CANONICAL_LABEL_FUNCTION_IMPORT_FAILED"
        )

    return function, source_path


def call_canonical_label_function(
    function,
    db_path: Path,
) -> pd.DataFrame:

    signature = inspect.signature(function)

    positional = [
        p for p in signature.parameters.values()
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]

    if len(positional) == 0:
        result = function()

    elif len(positional) == 1:
        result = function(db_path)

    else:
        raise RuntimeError(
            "UNEXPECTED_CANONICAL_FUNCTION_SIGNATURE:"
            f"{signature}"
        )

    if not isinstance(result, pd.DataFrame):
        raise TypeError(
            "CANONICAL_FUNCTION_DID_NOT_RETURN_DATAFRAME"
        )

    return result.copy()


def require_columns(
    df: pd.DataFrame,
    required: set[str],
    name: str,
):
    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"{name}_MISSING_COLUMNS:{sorted(missing)}"
        )


def normalized_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def check_equal(
    df: pd.DataFrame,
    label_column: str,
    feature_column: str,
    description: str,
):
    left = normalized_text(df[label_column])
    right = normalized_text(df[feature_column])

    mismatch = left != right

    if mismatch.any():

        examples = df.loc[
            mismatch,
            [
                "raw_id",
                label_column,
                feature_column,
            ],
        ].head(10)

        raise RuntimeError(
            f"{description}_MISMATCH:\n"
            f"{examples.to_string(index=False)}"
        )

    print(
        f"[PASS] {description}: {len(df)} records"
    )


def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Integrate canonical experimental mutation labels "
            "with audited P6 structural features."
        )
    )

    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
    )

    parser.add_argument(
        "--features",
        type=Path,
        default=DEFAULT_FEATURES,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    db_path = args.db.resolve()
    feature_path = args.features.resolve()
    output_dir = args.output_dir.resolve()

    if not db_path.is_file():
        raise FileNotFoundError(db_path)

    if not feature_path.is_file():
        raise FileNotFoundError(feature_path)

    if output_dir.exists():
        raise FileExistsError(
            f"OUTPUT_ALREADY_EXISTS:{output_dir}"
        )

    # ----------------------------------------------------------
    # LOAD STRUCTURAL FEATURES
    # ----------------------------------------------------------

    features = pd.read_csv(
        feature_path
    )

    required_features = {
        "raw_id",
        "mutation_index",
        "pdb_id",
        "heldout_group",
        "mutation_cleaned",
        "mutation_original_pdb",
        "author_chain",
        "author_residue_number",
        "cleaned_residue_number",
        "wt",
        "mut",
        "feature_status",
    }

    require_columns(
        features,
        required_features,
        "STRUCTURAL_FEATURES",
    )

    if not features.feature_status.eq("PASS").all():
        raise RuntimeError(
            "STRUCTURAL_FEATURES_CONTAIN_FAILURES"
        )

    features["raw_id"] = (
        features["raw_id"].map(normalize_raw_id)
    )

    features["mutation_key"] = (
        features["raw_id"].astype(str)
        + ":"
        + features["mutation_index"].astype(str)
    )

    if features.raw_id.duplicated().any():
        raise RuntimeError(
            "MULTIPLE_FEATURE_ROWS_PER_RAW_ID"
        )

    if features.mutation_key.duplicated().any():
        raise RuntimeError(
            "DUPLICATE_FEATURE_MUTATION_KEYS"
        )

    print(
        f"[INFO] Structural feature records: {len(features)}"
    )

    # ----------------------------------------------------------
    # LOAD CANONICAL EXPERIMENTAL LABELS
    # ----------------------------------------------------------

    label_function, label_source = (
        locate_canonical_function()
    )

    labels = call_canonical_label_function(
        label_function,
        db_path,
    )

    required_labels = {
        "raw_id",
        "complex_id",
        "if30_group",
        "chain",
        "position",
        "wt_aa",
        "mut_aa",
        "ddG_mutation_kcal_mol",
    }

    require_columns(
        labels,
        required_labels,
        "EXPERIMENTAL_LABELS",
    )

    labels["raw_id"] = (
        labels["raw_id"].map(normalize_raw_id)
    )

    if labels.raw_id.duplicated().any():
        raise RuntimeError(
            "CANONICAL_LABEL_RAW_IDS_NOT_UNIQUE"
        )

    if labels.if30_group.isna().any():
        raise RuntimeError(
            "MISSING_IF30_GROUP"
        )

    labels["ddG_mutation_kcal_mol"] = (
        pd.to_numeric(
            labels["ddG_mutation_kcal_mol"],
            errors="raise",
        )
    )

    if not labels[
        "ddG_mutation_kcal_mol"
    ].map(math.isfinite).all():

        raise RuntimeError(
            "NONFINITE_EXPERIMENTAL_LABEL"
        )

    print(
        f"[INFO] Experimental label records: {len(labels)}"
    )

    print(
        f"[INFO] Experimental IF30 groups: "
        f"{labels.if30_group.nunique()}"
    )

    # ----------------------------------------------------------
    # COHORT RECONCILIATION
    # ----------------------------------------------------------

    feature_ids = set(features.raw_id)
    label_ids = set(labels.raw_id)

    only_features = feature_ids - label_ids
    only_labels = label_ids - feature_ids

    print("\n========== RAW ID RECONCILIATION ==========")

    print(
        "Feature-only records:",
        len(only_features),
    )

    print(
        "Label-only records:",
        len(only_labels),
    )

    if only_features or only_labels:

        raise RuntimeError(
            "FEATURE_LABEL_COHORT_MISMATCH: "
            f"feature_only={sorted(only_features)[:20]}, "
            f"label_only={sorted(only_labels)[:20]}"
        )

    # ----------------------------------------------------------
    # ONE-TO-ONE MERGE
    # ----------------------------------------------------------

    merged = features.merge(
        labels,
        on="raw_id",
        how="inner",
        validate="one_to_one",
        suffixes=("_feature", "_label"),
    )

    if len(merged) != len(features):
        raise RuntimeError(
            "MERGED_ROW_COUNT_CHANGED"
        )

    print(
        f"[PASS] One-to-one raw_id merge: {len(merged)}"
    )

    # ----------------------------------------------------------
    # MUTATION IDENTITY VALIDATION
    # ----------------------------------------------------------

    check_equal(
        merged,
        "chain",
        "author_chain",
        "Mutation chain",
    )

    check_equal(
        merged,
        "wt_aa",
        "wt",
        "Wild-type amino acid",
    )

    check_equal(
        merged,
        "mut_aa",
        "mut",
        "Mutant amino acid",
    )

    label_positions = pd.to_numeric(
        merged["position"],
        errors="raise",
    )

    cleaned_positions = pd.to_numeric(
        merged["cleaned_residue_number"],
        errors="raise",
    )

    position_mismatch = (
        label_positions != cleaned_positions
    )

    if position_mismatch.any():

        examples = merged.loc[
            position_mismatch,
            [
                "raw_id",
                "position",
                "cleaned_residue_number",
                "author_residue_number",
            ],
        ].head(10)

        raise RuntimeError(
            "CLEANED_POSITION_MISMATCH:\n"
            f"{examples.to_string(index=False)}"
        )

    print(
        f"[PASS] Cleaned mutation positions: {len(merged)}"
    )

    # ----------------------------------------------------------
    # COMPLEX AND GROUP VALIDATION
    # ----------------------------------------------------------

    def accession(value):
        return str(value).strip().upper().split("_")[0]

    label_accessions = (
        merged["complex_id"].map(accession)
    )

    feature_accessions = (
        normalized_text(merged["pdb_id"])
    )

    complex_mismatch = (
        label_accessions != feature_accessions
    )

    if complex_mismatch.any():

        examples = merged.loc[
            complex_mismatch,
            [
                "raw_id",
                "complex_id",
                "pdb_id",
            ],
        ].head(10)

        raise RuntimeError(
            "COMPLEX_ID_MISMATCH:\n"
            f"{examples.to_string(index=False)}"
        )

    print(
        f"[PASS] PDB complex accessions: {len(merged)}"
    )

    group_mismatch = (
        normalized_text(merged["if30_group"])
        != normalized_text(merged["heldout_group"])
    )

    if group_mismatch.any():

        examples = merged.loc[
            group_mismatch,
            [
                "raw_id",
                "if30_group",
                "heldout_group",
            ],
        ].head(10)

        raise RuntimeError(
            "IF30_GROUP_MISMATCH:\n"
            f"{examples.to_string(index=False)}"
        )

    print(
        f"[PASS] IF30 group assignments: {len(merged)}"
    )

    # ----------------------------------------------------------
    # LABEL SEMANTICS
    # ----------------------------------------------------------

    merged["experimental_endpoint"] = (
        "mutation-induced protein-protein binding change"
    )

    merged["ddG_sign_interpretation"] = (
        "positive = weakened binding; "
        "negative = strengthened binding"
    )

    # Preserve both numbering systems:
    # position = canonical cleaned training coordinate
    # author_residue_number = original structure coordinate

    merged = merged.sort_values(
        ["if30_group", "raw_id"]
    ).reset_index(drop=True)

    # ----------------------------------------------------------
    # OUTPUT
    # ----------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    csv_path = (
        output_dir
        / "p6_experimental_structural_training_v1.csv"
    )

    manifest_path = (
        output_dir
        / "manifest.json"
    )

    merged.to_csv(
        csv_path,
        index=False,
    )

    manifest = {

        "project": "Silicon Virovore",
        "phase": "P6",
        "artifact": "Experimental-label and structural-feature integration",

        "status": "PASS",

        "records": len(merged),

        "unique_raw_ids": int(
            merged.raw_id.nunique()
        ),

        "if30_groups": int(
            merged.if30_group.nunique()
        ),

        "pdb_complexes": int(
            merged.pdb_id.nunique()
        ),

        "duplicate_raw_ids": 0,

        "unmatched_feature_records": 0,

        "unmatched_label_records": 0,

        "mutation_identity_validation": "PASS",

        "cleaned_position_validation": "PASS",

        "complex_accession_validation": "PASS",

        "if30_group_validation": "PASS",

        "experimental_label_source_function": (
            LABEL_FUNCTION
        ),

        "experimental_label_source_file": str(
            label_source
        ),

        "experimental_label_source_sha256": (
            sha256_file(label_source)
        ),

        "database_path": str(db_path),

        "database_sha256": sha256_file(db_path),

        "feature_csv_path": str(feature_path),

        "feature_csv_sha256": sha256_file(
            feature_path
        ),

        "experimental_endpoint": (
            "Mutation-induced protein-protein binding change"
        ),

        "experimental_label_column": (
            "ddG_mutation_kcal_mol"
        ),

        "experimental_label_formula": (
            "R_KCAL * temperature_K * "
            "ln(Kd_mut / Kd_wt)"
        ),

        "positive_ddG_means": (
            "Weakened binding"
        ),

        "negative_ddG_means": (
            "Strengthened binding"
        ),

        "output_csv": str(csv_path),

        "output_csv_sha256": sha256_file(
            csv_path
        ),

        "training_performed": False,

        "independent_test_data_used": False,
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

    print("\n========== P6 INTEGRATION SUMMARY ==========")

    print(
        "Integrated records:",
        len(merged),
    )

    print(
        "Unique raw IDs:",
        merged.raw_id.nunique(),
    )

    print(
        "IF30 groups:",
        merged.if30_group.nunique(),
    )

    print(
        "PDB complexes:",
        merged.pdb_id.nunique(),
    )

    print(
        "Label range:",
        round(
            merged.ddG_mutation_kcal_mol.min(),
            4,
        ),
        "to",
        round(
            merged.ddG_mutation_kcal_mol.max(),
            4,
        ),
        "kcal/mol",
    )

    print("Status: PASS")

    print("CSV:", csv_path)
    print("Manifest:", manifest_path)

    print(
        "Model training performed: NO"
    )

    print("============================================")

    return 0


if __name__ == "__main__":

    try:
        sys.exit(main())

    except Exception as exc:

        print(
            f"[FATAL] {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)
