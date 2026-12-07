import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "prototype4" / "arise_v2.py"


def load_module():
    spec = importlib.util.spec_from_file_location("arise_v2", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


arise = load_module()


def test_actual_production_arise_interface_is_identified():
    audit = arise.build_arise_v1_implementation_audit()
    assert audit["status"] == "BLOCKED / NOT REPLAYABLE"
    assert "MutationCreditARISE" in audit["actual_arise_selection_function"]
    assert audit["experimental_labels_can_influence_selection"] is False


def test_production_interface_is_inspected_without_running_search():
    interface = arise.actual_production_arise_interface()
    assert interface["candidate_generator_callable"] is True
    assert interface["mutation_credit_engine_callable"] is True
    assert interface["production_search_executed"] is False
    assert interface["v2_adapter_status"] == "BLOCKED"


def test_objectives_are_separate_and_have_no_composite_score():
    frame = pd.DataFrame({arise.M3: [-2.0, -0.5, 1.0], arise.COMPONENT: ["C1"] * 3})
    importance = arise.objective_score(frame, "mutation_importance")
    improvement = arise.objective_score(frame, "affinity_improvement")
    assert importance.tolist() == [2.0, 0.5, 1.0]
    assert improvement.tolist() == [2.0, 0.5, -1.0]
    assert not hasattr(arise, "combined_score")


def test_deterministic_tie_handling_uses_raw_id():
    frame = pd.DataFrame({
        arise.RAW_ID: ["b", "a"],
        arise.COMPONENT: ["C1", "C1"],
        arise.M3: [1.0, 1.0],
    })
    ranked = arise.rank_candidates(frame, "mutation_importance")
    assert ranked[arise.RAW_ID].tolist() == ["a", "b"]
    assert ranked["nomination_rank"].tolist() == [1, 2]


def test_exact_six_field_identity_is_preserved():
    row = {
        "pdb_id": "1BJ1",
        "author_chain": "H",
        "author_residue_number": 31,
        "author_insertion_code": "",
        "wt": "N",
        "mut": "A",
    }
    assert arise.exact_mutation_identity(row) == ("1BJ1", "H", 31, "", "N", "A")


def test_real_frozen_inputs_join_and_receipts_verify():
    frame, hashes = arise.load_and_join_inputs()
    assert len(frame) == 218
    assert hashes["predictions"] == arise.PREDICTION_SHA256
    verified = arise.attach_receipts(frame)
    assert verified["receipt_verification_status"].eq("PASS").all()
    assert verified["receipt_sha256"].notna().all()


def test_disagreement_is_diagnostic_and_percentile_is_within_component():
    frame = pd.DataFrame({
        arise.M2: [0.0, 1.0, 2.0, 0.0],
        arise.M3: [0.0, 3.0, 1.0, 2.0],
        arise.COMPONENT: ["C1", "C1", "C2", "C2"],
    })
    percentile = arise.disagreement_percentiles(frame)
    assert percentile.tolist() == [0.5, 1.0, 0.5, 1.0]


def test_exact_342_refit_schedule_and_nested_component_exclusion():
    groups = [f"C{i:02d}" for i in range(19)]
    schedule = arise.jackknife_schedule(groups)
    assert len(schedule) == 342
    for item in schedule:
        assert item["heldout_component"] not in item["remaining_training_components"]
        assert item["omitted_training_component"] not in item["remaining_training_components"]
        assert len(item["remaining_training_components"]) == 17
        assert len(set(item["remaining_training_components"])) == 17


def test_jackknife_runner_records_all_refits_without_expensive_model_fit(monkeypatch):
    rows = []
    for component_index in range(19):
        for candidate_index in range(2):
            rows.append({
                arise.RAW_ID: f"r{component_index:02d}_{candidate_index}",
                arise.COMPONENT: f"C{component_index:02d}",
                arise.GROUP: f"C{component_index:02d}",
                "wt_aa": "N",
                "mut_aa": "A",
                arise.LABEL: float(candidate_index),
                arise.M2: 0.1,
                arise.M3: 0.2 + candidate_index,
                "relative_sasa_isolated": 0.4,
                "relative_sasa_complex": 0.2,
                "min_partner_heavy_atom_distance_A": 3.0,
                "heavy_atom_contact_pairs_4_5A": 2.0,
                "partner_residue_contacts_4_5A": 1.0,
                "polar_NO_atom_pairs_3_5A": 1.0,
            })
    frame = pd.DataFrame(rows)
    calls = []

    def fake_fit(train, predict, module):
        calls.append((set(train[arise.GROUP]), set(predict[arise.GROUP])))
        return np.arange(len(predict), dtype=float), 1.0

    monkeypatch.setattr(arise, "_fit_m3", fake_fit)
    refits, stability, summary = arise.run_jackknife(frame)
    assert len(refits) == 342
    assert summary["completed_refits"] == 342
    assert len(stability) == 19 * 2 * 2
    refit_calls = [call for call in calls if len(call[0]) == 17]
    assert len(refit_calls) == 342
    assert all(len(train) == 17 for train, _predict in refit_calls)
    assert all(len(predict) == 1 for _train, predict in refit_calls)


def test_heldout_label_access_audit_is_source_based():
    audit = arise.heldout_label_access_audit()
    assert audit["heldout_label_withheld"] is True
    assert arise.LABEL not in audit["selection_input_fields"]
    assert audit["overlap"] == []


def test_invalid_receipt_is_not_backfilled():
    assert "automatic_backfill" not in arise.OBJECTIVES
    source = SCRIPT.read_text(encoding="utf-8")
    assert "no automatic backfill" in source.lower()


def test_existing_output_directory_is_not_overwritten(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    try:
        arise.run_stage2(output)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing output directory was overwritten")
    assert sentinel.read_text(encoding="utf-8") == "keep"
