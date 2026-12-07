import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    path = ROOT / "prototype4" / f"analyze_grand_protocol_{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


m2 = load("module2")
m3 = load("module3")
m4 = load("module4")


def test_module2_real_inputs_have_one_to_one_joins_and_oov_statuses():
    predictions, structural, _hashes = m2.load_module2_inputs()
    diagnostics = pd.read_csv(
        m2.DEFAULT_INPUTS["oov_diagnostics"],
        dtype={m2.COMPONENT: str, m2.GROUP: str},
    )

    status = m2.reconstruct_oov_status(predictions, diagnostics)
    assert len(predictions) == len(structural) == len(status) == 218
    assert status[m2.RAW_ID].is_unique
    assert set(status["oov_status"]) == {"OOV", "SEEN"}


def test_module2_rejects_nonfinite_values():
    frame = pd.DataFrame({"value": [1.0, np.nan]})
    with pytest.raises(ValueError, match="NONFINITE_VALUES:test:value"):
        m2._finite(frame, ["value"], "test")


def test_module2_component_bootstrap_uses_component_draws():
    draws = m2.component_draws(["C1", "C2", "C3"], replicates=20, seed=7)
    assert draws.shape == (20, 3)
    assert np.all((draws >= 0) & (draws < 3))


def test_module2_burial_regimes_are_deterministic():
    predictions, structural, _hashes = m2.load_module2_inputs()
    diagnostics = pd.read_csv(
        m2.DEFAULT_INPUTS["oov_diagnostics"],
        dtype={m2.COMPONENT: str, m2.GROUP: str},
    )
    result = m2.analyze_module2(predictions, structural, diagnostics, replicates=3, seed=20261125)
    regimes = result["joined"]["burial_regime"]
    assert set(regimes) == {"core", "rim", "middle"}
    assert result["summary"]["records"] == 218
    assert result["summary"]["components"] == 19


def test_module3_exercises_actual_gate_and_preserves_negative_behavior():
    rows, summary = m3.evaluate_gate_scenarios()
    by_name = {row["scenario"]: row for row in rows}
    assert by_name["valid_passing_evidence"]["actual_decision"] == "ELIGIBLE_FOR_MULTI_OBJECTIVE_REVIEW"
    assert by_name["missing_evidence"]["actual_decision"] == "ABSTAIN"
    # The repaired gate rejects the previously accepted invalid assignment.
    assert by_name["invalid_chain_assignment"]["gate_passed"] is False
    assert summary["invalid_evidence_acceptance_rate"] == 0
    assert summary["experiment_b"]["status"] == "BLOCKED"


def test_module3_missing_independent_oracle_blocks_experiment_b():
    _rows, summary = m3.evaluate_gate_scenarios()
    assert summary["experiment_b"]["status"] == "BLOCKED"
    assert "independent evaluation oracle" in summary["experiment_b"]["reason"]


def test_module4_outcome_endpoints_are_distinct():
    negative = m4.classify_experimental_outcome(-1.2)
    zero = m4.classify_experimental_outcome(0.0)
    positive = m4.classify_experimental_outcome(1.2)
    assert negative["large_effect_abs_ddG_ge_1"] is True
    assert negative["affinity_strengthening_ddG_lt_0"] is True
    assert negative["non_destabilizing_ddG_le_0"] is True
    assert zero["exact_zero_ddG_eq_0"] is True
    assert zero["destabilizing_ddG_gt_0"] is False
    assert positive["large_effect_abs_ddG_ge_1"] is True
    assert positive["destabilizing_ddG_gt_0"] is True


def test_module4_exact_crosswalk_reports_duplicate_and_ambiguous_matches():
    selection = {
        "selection_id": "s1",
        "pdb_id": "1ABC",
        "author_chain": "A",
        "author_residue_number": 10,
        "author_insertion_code": "",
        "wt": "A",
        "mut": "V",
    }
    # Empty insertion codes are not accepted as exact identities.
    assert m4.exact_mutation_crosswalk([selection], []) [0]["match_status"] == "unmatched"

    selection["author_insertion_code"] = " "
    experimental = [
        {**selection, "raw_id": "r1"},
        {**selection, "raw_id": "r2"},
    ]
    assert m4.exact_mutation_crosswalk([selection], experimental)[0]["match_status"] == "ambiguous"


def test_module4_label_isolation_rejects_heldout_labels():
    assert m4.verify_no_heldout_label_leakage({"pdb_id", "structure_sha256"}, {"ddG_mutation_kcal_mol"})
    with pytest.raises(ValueError, match="HELDOUT_LABEL_LEAKAGE"):
        m4.verify_no_heldout_label_leakage({"ddG_mutation_kcal_mol"}, {"ddG_mutation_kcal_mol"})


def test_module4_is_blocked_without_selection_history_and_does_not_fabricate_claims(tmp_path):
    report = m4.run_module4(tmp_path / "module4")
    assert report["status"] == "BLOCKED"
    assert report["selection_artifacts_identified"] is False
    assert report["selection_stability_status"] == "NOT_TESTED"
    assert (tmp_path / "module4" / "module4_readiness_report.json").is_file()


def test_module4_existing_output_is_not_overwritten(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="OUTPUT_ALREADY_EXISTS"):
        m4.run_module4(output)
    assert sentinel.read_text(encoding="utf-8") == "keep"
