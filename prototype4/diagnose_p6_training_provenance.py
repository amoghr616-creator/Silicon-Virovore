from pathlib import Path
import inspect
import sqlite3
import pandas as pd

from prototype4.phase5_predictive_extensions import (
    DEFAULT_DB,
    extract_single_mutation_effects,
)

ROOT = Path("prototype4")
DB = Path(DEFAULT_DB)
SK_PATH = ROOT / "data/source/skempi_v2.csv"
OUT = ROOT / "results/phase6/provenance_audit_v1"

OUT.mkdir(parents=True, exist_ok=True)

print("\n========== TRAINING EXTRACTION FUNCTION ==========")
print(inspect.getsource(extract_single_mutation_effects))

train = extract_single_mutation_effects(DEFAULT_DB).copy()

examples = train[
    train["complex_id"].astype(str).str.startswith(
        ("1BRS", "1CHO", "1JTG", "1LFD", "1KNE", "2WPT")
    )
]

print("\n========== TRAINING RECORD EXAMPLES ==========")
print(
    examples[[
        "raw_id", "complex_id", "if30_group",
        "mutation", "wt_aa", "mut_aa",
        "chain", "position"
    ]].head(50).to_string(index=False)
)

print("\n========== SQLITE DATABASE INVENTORY ==========")

uri = f"file:{DB.resolve()}?mode=ro"
con = sqlite3.connect(uri, uri=True)

tables = pd.read_sql_query(
    """
    SELECT name, type
    FROM sqlite_master
    WHERE type IN ('table', 'view')
    ORDER BY type, name
    """,
    con
)

print(tables.to_string(index=False))

for table in tables["name"]:
    safe_table = '"' + str(table).replace('"', '""') + '"'
    schema = pd.read_sql_query(
        f"PRAGMA table_info({safe_table})", con
    )

    count = pd.read_sql_query(
        f"SELECT COUNT(*) AS n FROM {safe_table}", con
    )["n"].iloc[0]

    print(f"\nTABLE: {table} | rows={count}")
    print("COLUMNS:", schema["name"].tolist())

    candidate_cols = {
        x.lower() for x in schema["name"].astype(str)
    }

    if candidate_cols & {
        "raw_id", "mutation", "complex_id",
        "pdb_id", "source", "reference"
    }:
        print("SAMPLE ROWS:")
        sample = pd.read_sql_query(
            f"SELECT * FROM {safe_table} LIMIT 3", con
        )
        print(sample.to_string(index=False))

    if "raw_id" in candidate_cols:
        raw_values = [
            str(x) for x in examples["raw_id"].dropna().unique()[:15]
        ]

        if raw_values:
            placeholders = ",".join("?" for _ in raw_values)
            query = (
                f"SELECT * FROM {safe_table} "
                f"WHERE CAST(raw_id AS TEXT) IN ({placeholders}) "
                f"LIMIT 30"
            )
            matches = pd.read_sql_query(
                query, con, params=raw_values
            )
            if not matches.empty:
                print("SELECTED RAW-ID RECORDS:")
                print(matches.to_string(index=False))

con.close()

print("\n========== SKEMPI SOURCE COMPARISON ==========")

sk = pd.read_csv(
    SK_PATH,
    sep=";",
    dtype=str,
    keep_default_na=False,
    skipinitialspace=True
)
sk.columns = sk.columns.str.strip()

for pdb in ["1BRS", "1CHO", "1JTG", "1LFD", "1KNE", "2WPT"]:
    source = sk[sk["#Pdb"].str.strip().str.upper() == pdb]

    target = train[
        train["complex_id"].astype(str).str.startswith(pdb)
    ]

    print(f"\n{pdb}: training={len(target)} SKEMPI_source_rows={len(source)}")

    if not source.empty:
        print(
            source[[
                "#Pdb", "Mutation(s)_PDB",
                "Mutation(s)_cleaned", "Reference",
                "Protein 1", "Protein 2", "Notes"
            ]].head(8).to_string(index=False)
        )

    if not target.empty:
        print("TRAINING MUTATIONS:")
        print(
            target[[
                "raw_id", "mutation", "wt_aa",
                "mut_aa", "chain", "position"
            ]].to_string(index=False)
        )

print("\n========== SOURCE FILE METADATA ==========")
print("Training DB:", DB.resolve())
print("SKEMPI CSV:", SK_PATH.resolve())
print("Training rows:", len(train))
print("Training raw IDs:", train["raw_id"].nunique())

print("\nREAD-ONLY PROVENANCE AUDIT COMPLETE")
