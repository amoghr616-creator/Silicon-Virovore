import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


ADAPTER_PATH = (
    Path(__file__).resolve().parents[1]
    / "prototype4"
    / "evoef2_adapter.py"
)


def load_adapter():
    spec = importlib.util.spec_from_file_location(
        "evoef2_adapter",
        ADAPTER_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


adapter = load_adapter()


def synthetic_pdb() -> bytes:
    lines = []
    serial = 1
    for chain in ("H", "L", "V", "W"):
        lines.append(
            f"ATOM  {serial:5d}  CA  ALA {chain}{1:4d}    "
            "0.000   0.000   0.000  1.00 20.00           C  "
        )
        serial += 1
    lines.append("END")
    return ("\n".join(lines) + "\n").encode("ascii")


@pytest.fixture
def installation(tmp_path, monkeypatch):
    root = tmp_path / "EvoEF2"
    library = root / "library"
    wread = root / "wread"
    build = root / "build"
    library.mkdir(parents=True)
    wread.mkdir()
    build.mkdir()
    (build / "library").symlink_to("../library", target_is_directory=True)
    (build / "wread").symlink_to("../wread", target_is_directory=True)

    executable = build / "EvoEF2"
    executable.write_text("fake executable\n", encoding="utf-8")
    executable.chmod(0o755)

    parameter_contents = {
        "library/param_charmm19_lk.prm": "param\n",
        "library/top_polh19_prot.inp": "topology\n",
        "library/dun2010bb3per.lib": "rotamer\n",
        "wread/weight_EvoEF2.txt": "weights\n",
    }
    for relative, contents in parameter_contents.items():
        path = root / relative
        path.write_text(contents, encoding="utf-8")

    structure = tmp_path / "native.pdb"
    structure.write_bytes(synthetic_pdb())

    # Unit tests isolate subprocess behavior. The real adapter still verifies
    # the installed checkout through this helper during the smoke test.
    monkeypatch.setattr(
        adapter,
        "_read_verified_source_commit",
        lambda _root: (adapter.KNOWN_SOURCE_COMMIT, None, None),
    )

    return {
        "root": root,
        "executable": executable,
        "structure": structure,
        "expected_hash": hashlib.sha256(structure.read_bytes()).hexdigest(),
    }


def score_kwargs(installation, **overrides):
    values = {
        "structure_path": installation["structure"],
        "target_chains": ["H", "L"],
        "partner_chains": ["V", "W"],
        "expected_structure_sha256": installation["expected_hash"],
        "evoef2_executable": installation["executable"],
        "evoef2_root": installation["root"],
    }
    values.update(overrides)
    return values


def assert_failed(result, error_code):
    assert result["status"] == "FAIL"
    assert result["score"] is None
    assert result["native_complex_total_score"] is None
    assert result["error_code"] == error_code
    assert result["error_details"]


def mock_completed(stdout, returncode=0, stderr=""):
    return SimpleNamespace(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def complete_output(total="-68.46"):
    lines = []
    for term in adapter.EXPECTED_ENERGY_TERMS:
        value = total if term == "Total" else "0.00"
        lines.append(f"{term:<24} = {value}")
    return "\n".join(lines) + "\n"


def test_missing_structure_fails_before_subprocess(installation):
    missing = installation["structure"].with_name("missing.pdb")
    with patch.object(adapter.subprocess, "run") as run:
        result = adapter.score_native_complex(
            **score_kwargs(installation, structure_path=missing)
        )

    assert_failed(result, "ERR_STRUCTURE_MISSING")
    run.assert_not_called()


def test_structure_checksum_mismatch_fails_before_subprocess(installation):
    with patch.object(adapter.subprocess, "run") as run:
        result = adapter.score_native_complex(
            **score_kwargs(installation, expected_structure_sha256="0" * 64)
        )

    assert_failed(result, "ERR_STRUCTURE_CHECKSUM_MISMATCH")
    run.assert_not_called()


@pytest.mark.parametrize(
    ("target", "partner", "detail"),
    [
        (["H", "H"], ["V", "W"], "duplicate"),
        (["H", "V"], ["V", "W"], "overlap"),
        (["H", "L"], ["V", "X"], "absent"),
    ],
)
def test_invalid_chain_partition_fails_before_subprocess(
    installation,
    target,
    partner,
    detail,
):
    with patch.object(adapter.subprocess, "run") as run:
        result = adapter.score_native_complex(
            **score_kwargs(
                installation,
                target_chains=target,
                partner_chains=partner,
            )
        )

    assert_failed(result, "ERR_INVALID_CHAIN_PARTITION")
    assert detail in result["error_details"]
    run.assert_not_called()


def test_empty_chain_partition_fails_before_subprocess(installation):
    with patch.object(adapter.subprocess, "run") as run:
        result = adapter.score_native_complex(
            **score_kwargs(installation, target_chains=[])
        )

    assert_failed(result, "ERR_INVALID_CHAIN_PARTITION")
    run.assert_not_called()


def test_empty_partner_partition_fails_before_subprocess(installation):
    with patch.object(adapter.subprocess, "run") as run:
        result = adapter.score_native_complex(
            **score_kwargs(installation, partner_chains=[])
        )

    assert_failed(result, "ERR_INVALID_CHAIN_PARTITION")
    run.assert_not_called()


def test_missing_executable_fails_closed_without_subprocess(installation):
    installation["executable"].unlink()
    with patch.object(adapter.subprocess, "run") as run:
        result = adapter.score_native_complex(**score_kwargs(installation))

    assert_failed(result, "ERR_EXECUTABLE_MISSING")
    run.assert_not_called()


def test_missing_parameter_file_fails_closed_without_subprocess(installation):
    (installation["root"] / "library" / "top_polh19_prot.inp").unlink()
    with patch.object(adapter.subprocess, "run") as run:
        result = adapter.score_native_complex(**score_kwargs(installation))

    assert_failed(result, "ERR_PARAMETER_MISSING")
    run.assert_not_called()


def test_nonzero_process_exit_fails_closed(installation):
    with patch.object(adapter.subprocess, "run", return_value=mock_completed("", 7, "error")) as run:
        result = adapter.score_native_complex(**score_kwargs(installation))

    assert_failed(result, "ERR_SCORER_EXECUTION")
    run.assert_called_once()
    assert result["process_return_code"] == 7


def test_subprocess_timeout_fails_closed(installation):
    timeout = __import__("subprocess").TimeoutExpired(
        cmd=["EvoEF2"],
        timeout=1,
        output="partial",
        stderr="still running",
    )
    with patch.object(adapter.subprocess, "run", side_effect=timeout) as run:
        result = adapter.score_native_complex(**score_kwargs(installation))

    assert_failed(result, "ERR_SCORER_TIMEOUT")
    run.assert_called_once()


def test_truncated_output_fails_closed(installation):
    output = complete_output().replace("reference_ALA", "reference_AAA", 1)
    with patch.object(adapter.subprocess, "run", return_value=mock_completed(output)):
        result = adapter.score_native_complex(**score_kwargs(installation))

    assert_failed(result, "ERR_ENERGY_SUMMARY_TRUNCATED")


def test_missing_total_fails_closed(installation):
    output = "\n".join(
        line
        for line in complete_output().splitlines()
        if not line.startswith("Total")
    )
    with patch.object(adapter.subprocess, "run", return_value=mock_completed(output)):
        result = adapter.score_native_complex(**score_kwargs(installation))

    assert_failed(result, "ERR_ENERGY_SUMMARY_TRUNCATED")
    assert "Total" in result["error_details"]


def test_malformed_energy_term_fails_closed(installation):
    output = complete_output().replace("0.00", "not-a-number", 1)
    with patch.object(adapter.subprocess, "run", return_value=mock_completed(output)):
        result = adapter.score_native_complex(**score_kwargs(installation))

    assert_failed(result, "ERR_MALFORMED_ENERGY_TERM")


def test_nonfinite_energy_term_fails_closed(installation):
    output = complete_output().replace("0.00", "nan", 1)
    with patch.object(adapter.subprocess, "run", return_value=mock_completed(output)):
        result = adapter.score_native_complex(**score_kwargs(installation))

    assert_failed(result, "ERR_NONFINITE_ENERGY_TERM")


def test_duplicate_energy_term_fails_closed(installation):
    output = complete_output() + "Total                    = -68.46\n"
    with patch.object(adapter.subprocess, "run", return_value=mock_completed(output)):
        result = adapter.score_native_complex(**score_kwargs(installation))

    assert_failed(result, "ERR_DUPLICATE_ENERGY_TERM")


def test_valid_mock_output_parses_all_terms_and_score(installation, tmp_path):
    output_path = tmp_path / "native-score.json"
    with patch.object(
        adapter.subprocess,
        "run",
        return_value=mock_completed(complete_output()),
    ) as run:
        result = adapter.score_native_complex(
            **score_kwargs(
                installation,
                target_chains=["L", "H"],
                partner_chains=["W", "V"],
                output_path=output_path,
            )
        )

    assert result["status"] == "PASS"
    assert result["error_code"] is None
    assert result["score"] == pytest.approx(-68.46)
    assert result["native_complex_total_score"] == pytest.approx(-68.46)
    assert set(result["energy_components"]) == set(adapter.EXPECTED_ENERGY_TERMS)
    assert result["score_label"] == "native_complex_interface_energy_score"
    assert result["canonical_split"] == "HL,VW"
    assert result["target_chains"] == ["H", "L"]
    assert result["partner_chains"] == ["V", "W"]
    run.assert_called_once()
    command = run.call_args.args[0]
    assert command[1:] == [
        "--command=ComputeBinding",
        f"--pdb={installation['structure'].resolve()}",
        "--split_chains=HL,VW",
    ]
    persisted = json.loads(output_path.read_text(encoding="utf-8"))
    assert persisted == result
    assert "json_sha256" not in persisted


def test_canonical_split_is_reproducible_and_orientation_preserving(installation):
    with patch.object(
        adapter.subprocess,
        "run",
        return_value=mock_completed(complete_output()),
    ):
        first = adapter.score_native_complex(
            **score_kwargs(
                installation,
                target_chains=["L", "H"],
                partner_chains=["W", "V"],
            )
        )
        second = adapter.score_native_complex(
            **score_kwargs(
                installation,
                target_chains=["H", "L"],
                partner_chains=["V", "W"],
            )
        )

    assert first["status"] == second["status"] == "PASS"
    assert first["canonical_split"] == second["canonical_split"] == "HL,VW"
    assert first["target_chains"] == second["target_chains"] == ["H", "L"]
    assert first["partner_chains"] == second["partner_chains"] == ["V", "W"]
