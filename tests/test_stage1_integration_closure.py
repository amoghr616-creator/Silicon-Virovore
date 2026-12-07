import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "prototype4" / "close_stage1_integration.py"


def load_module():
    spec = importlib.util.spec_from_file_location("stage1_closure", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


closure = load_module()


def test_real_candidate_object_caller_closure_passes():
    rows = closure.evaluate_integration_cases()
    assert len(rows) == 6
    assert all(row["classification_correct"] for row in rows)


def test_valid_receipt_reaches_live_caller():
    receipt = closure.valid_receipt()
    candidate = closure._candidate(receipt)
    result = closure.adjudicate_candidate_objects([candidate])[0]
    assert result["decision"] == "ELIGIBLE_FOR_MULTI_OBJECTIVE_REVIEW"
    assert result["target_optimization"]["receipt_status"] == "PASS"


def test_invalid_chain_partition_abstains():
    row = next(
        row for row in closure.evaluate_integration_cases()
        if row["scenario_id"] == "invalid_chain_partition"
    )
    assert row["actual_decision"] == "ABSTAIN"


def test_changed_hash_and_identity_mismatch_abstain():
    rows = closure.evaluate_integration_cases()
    selected = {
        row["scenario_id"]: row
        for row in rows
        if row["scenario_id"] in {
            "changed_structure_hash",
            "candidate_receipt_identity_mismatch",
        }
    }
    assert all(row["actual_decision"] == "ABSTAIN" for row in selected.values())
    assert all(row["scalar_fitness_generated"] is False for row in selected.values())


def test_original_valid_candidate_workflow_remains_operational():
    row = next(
        row for row in closure.evaluate_integration_cases()
        if row["scenario_id"] == "original_valid_candidate_workflow"
    )
    assert row["target_valid"] is True
    assert row["actual_decision"] == "ABSTAIN"
    assert row["scalar_fitness_generated"] is False


def test_closure_output_does_not_overwrite_existing_directory(tmp_path):
    output = tmp_path / "closure"
    output.mkdir()
    sentinel = output / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    try:
        closure.run_closure(output)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing output directory was overwritten")
    assert sentinel.read_text(encoding="utf-8") == "keep"
