# TargetSpec v3 1A3N validation CLI — import-path hotfix

## What this fixes

The validation CLI previously failed when launched from the repository root with:

```text
ModuleNotFoundError: No module named 'src'
```

Python puts the script's `scripts/` directory at the front of `sys.path` when
executing `python scripts/validate_targetspec_v3_1a3n.py`. This hotfix resolves
the repository root from `__file__`, inserts it into `sys.path` before project
imports, and anchors the default structure/output paths to that root. This also
allows the CLI to be invoked from another current working directory.

## Install

From the repository root:

```bash
unzip -o ~/Downloads/targetspec_v3_1a3n_import_path_hotfix.zip \
  -d "$HOME/Desktop/Silicon-Virovore"

shasum -a 256 -c TARGETSPEC_V3_1A3N_IMPORT_PATH_HOTFIX_SHA256.txt
```

## Verify without downloading

```bash
.venv/bin/python -m pytest -q tests/test_targetspec_v3_1a3n_harness.py
```

One added test launches the script from a temporary directory and runs `--help`;
this exercises the import path without network access or a structure download.

## Retry the real structure run

```bash
.venv/bin/python scripts/validate_targetspec_v3_1a3n.py --download
```

The fix only addresses project import resolution and default path anchoring. It
does not bypass network, mmCIF, chain mapping, coordinate, or Stage 1 checks. A
successful `--help` test is not evidence that the 1A3N structure has been ingested.
