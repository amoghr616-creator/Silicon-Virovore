"""Fail-closed native-complex EvoEF2 scoring adapter.

This adapter only scores an unmodified native complex with EvoEF2's
``ComputeBinding`` command.  It does not build mutants and does not produce
mutation-specific scores.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "evoef2-native-complex-v1"
SCORE_LABEL = "native_complex_interface_energy_score"
KNOWN_SOURCE_COMMIT = "38df01d305ed728ef067c3e0d22072058f33e255"

# Keep the resource paths explicit.  A typo here would weaken provenance and
# could make the adapter report a score from a different installation.
REQUIRED_PARAMETERS = {
    "param_charmm19_lk.prm": Path("library/param_charmm19_lk.prm"),
    "top_polh19_prot.inp": Path("library/top_polh19_prot.inp"),
    "dun2010bb3per.lib": Path("library/dun2010bb3per.lib"),
    "weight_EvoEF2.txt": Path("wread/weight_EvoEF2.txt"),
}

EXPECTED_ENERGY_TERMS = (
    tuple(
        f"reference_{name}"
        for name in (
            "ALA",
            "CYS",
            "ASP",
            "GLU",
            "PHE",
            "GLY",
            "HIS",
            "ILE",
            "LYS",
            "LEU",
            "MET",
            "ASN",
            "PRO",
            "GLN",
            "ARG",
            "SER",
            "THR",
            "VAL",
            "TRP",
            "TYR",
        )
    )
    + tuple(
        f"intraR_{name}"
        for name in (
            "vdwatt",
            "vdwrep",
            "electr",
            "deslvP",
            "deslvH",
            "hbscbb_dis",
            "hbscbb_the",
            "hbscbb_phi",
        )
    )
    + tuple(
        f"{prefix}_{name}"
        for prefix in ("interS", "interD")
        for name in (
            "vdwatt",
            "vdwrep",
            "electr",
            "deslvP",
            "deslvH",
            "ssbond",
            "hbbbbb_dis",
            "hbbbbb_the",
            "hbbbbb_phi",
            "hbscbb_dis",
            "hbscbb_the",
            "hbscbb_phi",
            "hbscsc_dis",
            "hbscsc_the",
            "hbscsc_phi",
        )
    )
    + ("Total",)
)

ENERGY_ASSIGNMENT_RE = re.compile(
    r"^\s*(?P<term>[A-Za-z][A-Za-z0-9_]*)\s*=\s*(?P<value>.*?)\s*$"
)
HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _absolute_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve(strict=False)


def _base_result(
    *,
    structure_path: Path,
    target_chains: list[str] | None,
    partner_chains: list[str] | None,
    evoef2_executable: Path,
    evoef2_root: Path,
    timeout_seconds: float,
    execution_timestamp: str,
    output_path: Path | None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "FAIL",
        "error_code": None,
        "error_details": None,
        "score_label": SCORE_LABEL,
        "score": None,
        "native_complex_total_score": None,
        "energy_components": {},
        "structure_path": str(structure_path),
        "structure_sha256": None,
        "input_sha256": None,
        "target_chains": target_chains,
        "partner_chains": partner_chains,
        "canonical_split": None,
        "evoef2_executable": str(evoef2_executable),
        "executable_sha256": None,
        "evoef2_root": str(evoef2_root),
        "source_commit": None,
        "expected_source_commit": KNOWN_SOURCE_COMMIT,
        "parameter_paths": {},
        "parameter_hashes": {},
        "resource_links": {},
        "command_arguments": None,
        "timeout_seconds": timeout_seconds,
        "process_return_code": None,
        "stdout_sha256": None,
        "stderr_sha256": None,
        "execution_timestamp": execution_timestamp,
        "output_path": str(output_path) if output_path else None,
    }


def _write_json_atomically(result: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, output_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _finish(
    result: dict[str, Any],
    output_path: Path | None,
) -> dict[str, Any]:
    if output_path is None:
        return result

    try:
        _write_json_atomically(result, output_path)
    except Exception as exc:  # pragma: no cover - filesystem dependent
        result = dict(result)
        result.update({
            "status": "FAIL",
            "error_code": "ERR_PROVENANCE_WRITE",
            "error_details": (
                f"Could not atomically write {output_path}: "
                f"{type(exc).__name__}: {exc}"
            ),
            "score": None,
            "native_complex_total_score": None,
        })
    return result


def _fail(
    result: dict[str, Any],
    code: str,
    details: str,
    output_path: Path | None,
) -> dict[str, Any]:
    result.update({
        "status": "FAIL",
        "error_code": code,
        "error_details": details,
        "score": None,
        "native_complex_total_score": None,
    })
    return _finish(result, output_path)


def _normalize_group(value: Any, label: str) -> tuple[list[str] | None, str | None]:
    if value is None:
        return None, f"{label} is missing"
    if isinstance(value, str):
        group = list(value)
    else:
        try:
            group = list(value)
        except TypeError:
            return None, f"{label} must be a sequence of chain identifiers"

    if not group:
        return None, f"{label} must be nonempty"

    normalized = []
    for chain_id in group:
        if not isinstance(chain_id, str) or len(chain_id) != 1 or not chain_id.strip():
            return None, f"{label} contains invalid chain identifier: {chain_id!r}"
        normalized.append(chain_id)

    if len(set(normalized)) != len(normalized):
        return None, f"{label} contains duplicate chain identifiers: {normalized}"

    return normalized, None


def _validate_partition(
    target_chains: Any,
    partner_chains: Any,
    present_chains: set[str],
) -> tuple[list[str] | None, list[str] | None, str | None, str | None]:
    target, error = _normalize_group(target_chains, "target_chains")
    if error:
        return None, None, "ERR_INVALID_CHAIN_PARTITION", error

    partner, error = _normalize_group(partner_chains, "partner_chains")
    if error:
        return None, None, "ERR_INVALID_CHAIN_PARTITION", error

    assert target is not None
    assert partner is not None

    overlap = sorted(set(target) & set(partner))
    if overlap:
        return (
            None,
            None,
            "ERR_INVALID_CHAIN_PARTITION",
            f"target and partner groups overlap: {overlap}",
        )

    missing = sorted((set(target) | set(partner)) - present_chains)
    if missing:
        return (
            None,
            None,
            "ERR_INVALID_CHAIN_PARTITION",
            f"declared chains are absent from PDB input: {missing}",
        )

    return target, partner, None, None


def _read_structure(path: Path) -> tuple[bytes | None, set[str], str | None, str | None]:
    if not path.exists():
        return None, set(), "ERR_STRUCTURE_MISSING", f"Structure does not exist: {path}"
    if not path.is_file() or not os.access(path, os.R_OK):
        return None, set(), "ERR_STRUCTURE_UNREADABLE", f"Structure is not readable: {path}"

    try:
        data = path.read_bytes()
    except OSError as exc:
        return None, set(), "ERR_STRUCTURE_UNREADABLE", f"{type(exc).__name__}: {exc}"

    chains = set()
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if line.startswith(("ATOM  ", "HETATM")):
            if len(line) < 22:
                return (
                    None,
                    set(),
                    "ERR_STRUCTURE_MALFORMED",
                    f"PDB atom line {line_number} is shorter than 22 columns",
                )
            chain_id = line[21].strip()
            if chain_id:
                chains.add(chain_id)

    if not chains:
        return (
            None,
            set(),
            "ERR_STRUCTURE_CHAINS_MISSING",
            f"No ATOM/HETATM chain identifiers found in {path}",
        )

    return data, chains, None, None


def _verify_readable_file(path: Path, missing_code: str, label: str) -> tuple[str | None, str | None, str | None]:
    if not path.exists() or not path.is_file():
        return None, missing_code, f"{label} is missing: {path}"
    if not os.access(path, os.R_OK):
        return None, "ERR_RESOURCE_UNREADABLE", f"{label} is not readable: {path}"
    try:
        digest = _sha256_file(path)
    except OSError as exc:
        return None, "ERR_RESOURCE_UNREADABLE", f"{label}: {type(exc).__name__}: {exc}"
    return digest, None, None


def _resolve_source_git_dir(root: Path) -> Path | None:
    dot_git = root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        content = dot_git.read_text(encoding="utf-8").strip()
        if content.startswith("gitdir:"):
            git_dir = Path(content.split(":", 1)[1].strip())
            return git_dir if git_dir.is_absolute() else (root / git_dir).resolve()
    return None


def _read_verified_source_commit(root: Path) -> tuple[str | None, str | None, str | None]:
    git_dir = _resolve_source_git_dir(root)
    if git_dir is None:
        return None, "ERR_SOURCE_COMMIT_UNVERIFIED", f"No git checkout metadata under {root}"

    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = head[5:].strip()
            ref_path = git_dir / ref
            if ref_path.exists():
                commit = ref_path.read_text(encoding="utf-8").strip()
            else:
                commit = ""
                packed_refs = git_dir / "packed-refs"
                if packed_refs.exists():
                    for line in packed_refs.read_text(encoding="utf-8").splitlines():
                        if line and not line.startswith("#") and not line.startswith("^"):
                            sha, packed_ref = line.split(" ", 1)
                            if packed_ref == ref:
                                commit = sha
                                break
        else:
            commit = head
    except (OSError, UnicodeError, ValueError) as exc:
        return None, "ERR_SOURCE_COMMIT_UNVERIFIED", f"Could not read git HEAD: {exc}"

    if not GIT_COMMIT_RE.match(commit):
        return None, "ERR_SOURCE_COMMIT_UNVERIFIED", f"Invalid installed source commit: {commit!r}"
    if commit != KNOWN_SOURCE_COMMIT:
        return (
            commit,
            "ERR_SOURCE_COMMIT_MISMATCH",
            f"Expected {KNOWN_SOURCE_COMMIT}, installed checkout is {commit}",
        )
    return commit, None, None


def _parse_energy_summary(stdout: str) -> tuple[dict[str, float] | None, str | None, str | None]:
    assignments: dict[str, list[str]] = {}
    for line in stdout.splitlines():
        match = ENERGY_ASSIGNMENT_RE.match(line)
        if match:
            assignments.setdefault(match.group("term"), []).append(match.group("value"))

    if not assignments:
        return None, "ERR_ENERGY_OUTPUT_MISSING", "No energy assignments were found in stdout"

    duplicates = sorted(
        term
        for term, values in assignments.items()
        if len(values) > 1 and term in EXPECTED_ENERGY_TERMS
    )
    if duplicates:
        return None, "ERR_DUPLICATE_ENERGY_TERM", f"Duplicate required energy terms: {duplicates}"

    missing = sorted(set(EXPECTED_ENERGY_TERMS) - set(assignments))
    if missing:
        return None, "ERR_ENERGY_SUMMARY_TRUNCATED", f"Missing required energy terms: {missing}"

    parsed = {}
    for term in EXPECTED_ENERGY_TERMS:
        raw_value = assignments[term][0].strip()
        try:
            value = float(raw_value)
        except ValueError:
            return None, "ERR_MALFORMED_ENERGY_TERM", f"Malformed numeric value for {term}: {raw_value!r}"
        if not math.isfinite(value):
            return None, "ERR_NONFINITE_ENERGY_TERM", f"Non-finite numeric value for {term}: {raw_value!r}"
        parsed[term] = value

    return parsed, None, None


def score_native_complex(
    structure_path: str | Path,
    target_chains: Any,
    partner_chains: Any,
    expected_structure_sha256: str,
    evoef2_executable: str | Path,
    evoef2_root: str | Path,
    timeout_seconds: float = 60,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score an unmodified native complex with EvoEF2 ComputeBinding.

    Every failure returns a structured ``FAIL`` result with ``score`` set to
    ``None``.  The function never builds mutants or invokes mutation commands.
    """
    structure = _absolute_path(structure_path)
    executable = _absolute_path(evoef2_executable)
    root = _absolute_path(evoef2_root)
    output = _absolute_path(output_path) if output_path is not None else None
    timestamp = _utc_timestamp()
    timeout_value = float(timeout_seconds)
    result = _base_result(
        structure_path=structure,
        target_chains=None,
        partner_chains=None,
        evoef2_executable=executable,
        evoef2_root=root,
        timeout_seconds=timeout_value,
        execution_timestamp=timestamp,
        output_path=output,
    )

    if not math.isfinite(timeout_value) or timeout_value <= 0:
        return _fail(result, "ERR_INVALID_TIMEOUT", "timeout_seconds must be finite and positive", output)

    if not isinstance(expected_structure_sha256, str) or not HEX_SHA256_RE.match(expected_structure_sha256.lower()):
        return _fail(result, "ERR_INVALID_EXPECTED_STRUCTURE_HASH", "expected_structure_sha256 must be a 64-character SHA-256 hex digest", output)

    try:
        data, present_chains, error_code, error_details = _read_structure(structure)
    except UnicodeDecodeError as exc:
        return _fail(result, "ERR_STRUCTURE_UNREADABLE", f"Structure is not UTF-8 text: {exc}", output)
    if error_code:
        return _fail(result, error_code, error_details or "Structure validation failed", output)
    assert data is not None

    structure_sha256 = _sha256_bytes(data)
    result["structure_sha256"] = structure_sha256
    result["input_sha256"] = structure_sha256
    if structure_sha256 != expected_structure_sha256.lower():
        return _fail(
            result,
            "ERR_STRUCTURE_CHECKSUM_MISMATCH",
            f"Expected {expected_structure_sha256.lower()}, observed {structure_sha256}",
            output,
        )

    target, partner, error_code, error_details = _validate_partition(
        target_chains,
        partner_chains,
        present_chains,
    )
    if error_code:
        return _fail(result, error_code, error_details or "Chain partition validation failed", output)
    assert target is not None
    assert partner is not None
    target = sorted(target)
    partner = sorted(partner)
    result["target_chains"] = target
    result["partner_chains"] = partner
    result["canonical_split"] = f"{''.join(target)},{''.join(partner)}"

    if not executable.exists() or not executable.is_file():
        return _fail(result, "ERR_EXECUTABLE_MISSING", f"EvoEF2 executable is missing: {executable}", output)
    if not os.access(executable, os.X_OK):
        return _fail(result, "ERR_EXECUTABLE_NOT_EXECUTABLE", f"EvoEF2 executable is not executable: {executable}", output)
    try:
        result["executable_sha256"] = _sha256_file(executable)
    except OSError as exc:
        return _fail(result, "ERR_EXECUTABLE_UNREADABLE", f"Could not hash executable: {exc}", output)

    if not root.is_dir():
        return _fail(result, "ERR_EVOEF2_ROOT_MISSING", f"EvoEF2 root is not a directory: {root}", output)

    result["parameter_paths"] = {
        name: str(root / relative_path)
        for name, relative_path in REQUIRED_PARAMETERS.items()
    }
    result["parameter_hashes"] = {
        name: None
        for name in REQUIRED_PARAMETERS
    }

    for name, relative_path in REQUIRED_PARAMETERS.items():
        path = root / relative_path
        digest, error_code, error_details = _verify_readable_file(
            path,
            "ERR_PARAMETER_MISSING",
            f"Required parameter {name}",
        )
        if error_code:
            return _fail(result, error_code, error_details or "Parameter validation failed", output)
        assert digest is not None
        result["parameter_hashes"][name] = digest

    for link_name in ("library", "wread"):
        link_path = root / "build" / link_name
        try:
            resolved = link_path.resolve(strict=True)
        except OSError as exc:
            return _fail(result, "ERR_RESOURCE_LINK_UNRESOLVED", f"Could not resolve {link_path}: {exc}", output)
        if not resolved.is_dir():
            return _fail(result, "ERR_RESOURCE_LINK_UNRESOLVED", f"Resolved resource link is not a directory: {link_path} -> {resolved}", output)
        result["resource_links"][str(link_path)] = str(resolved)

    source_commit, error_code, error_details = _read_verified_source_commit(root)
    result["source_commit"] = source_commit
    if error_code:
        return _fail(result, error_code, error_details or "Source commit verification failed", output)

    command = [
        str(executable),
        "--command=ComputeBinding",
        f"--pdb={structure}",
        f"--split_chains={result['canonical_split']}",
    ]
    result["command_arguments"] = command

    try:
        completed = subprocess.run(
            command,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout_value,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        result["stdout_sha256"] = _sha256_bytes(stdout.encode("utf-8"))
        result["stderr_sha256"] = _sha256_bytes(stderr.encode("utf-8"))
        return _fail(result, "ERR_SCORER_TIMEOUT", f"EvoEF2 exceeded {timeout_value} seconds", output)
    except OSError as exc:
        return _fail(result, "ERR_SCORER_EXECUTION", f"Could not execute EvoEF2: {type(exc).__name__}: {exc}", output)

    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    result["stdout_sha256"] = _sha256_bytes(stdout.encode("utf-8"))
    result["stderr_sha256"] = _sha256_bytes(stderr.encode("utf-8"))
    result["process_return_code"] = completed.returncode
    if completed.returncode != 0:
        return _fail(result, "ERR_SCORER_EXECUTION", f"EvoEF2 returned nonzero exit code {completed.returncode}", output)

    energy_components, error_code, error_details = _parse_energy_summary(stdout)
    if error_code:
        return _fail(result, error_code, error_details or "Energy summary validation failed", output)
    assert energy_components is not None

    total = energy_components["Total"]
    if not math.isfinite(total):
        return _fail(result, "ERR_NONFINITE_ENERGY_TERM", "Total energy is not finite", output)

    result.update({
        "status": "PASS",
        "error_code": None,
        "error_details": None,
        "score": total,
        "native_complex_total_score": total,
        "energy_components": energy_components,
    })
    return _finish(result, output)
