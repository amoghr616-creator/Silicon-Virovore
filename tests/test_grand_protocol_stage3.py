import importlib.util
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "prototype4" / "analyze_grand_protocol_stage3.py"


def load_module():
    spec = importlib.util.spec_from_file_location("stage3", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


stage3 = load_module()


def test_frozen_stage2_inputs_and_priority_provenance():
    provenance, refits, hashes = stage3.load_and_verify_stage2()
    assert len(provenance) == 436
    assert len(refits) == 342
    assert hashes["provenance"] == stage3.STAGE2_HASHES["provenance"]
    audit = stage3.verify_priority_implementation(provenance)
    assert audit["status"] == "PASS"
    assert audit["composite_weights_used"] is False


def test_exact_six_field_identity_and_crosswalk():
    row = {
        "pdb_id": "1BJ1",
        "author_chain": "H",
        "author_residue_number": 31,
        "author_insertion_code": "",
        "wt": "N",
        "mut": "A",
    }
    assert stage3.exact_identity(row) == ("1BJ1", "H", 31, "", "N", "A")
    structural = pd.DataFrame([{stage3.RAW_ID: "r1", **row}])
    experimental = structural.copy()
    provenance = pd.DataFrame([{stage3.RAW_ID: "r1", "component_id": "C1", "if30_group": "G1", **row}])
    crosswalk = stage3.build_crosswalk(provenance, structural, experimental)
    assert crosswalk.iloc[0]["structural_match_status"] == "exact"
    assert crosswalk.iloc[0]["experimental_match_status"] == "exact"


def test_crosswalk_duplicate_identity_is_not_exact():
    row = {"pdb_id": "1BJ1", "author_chain": "H", "author_residue_number": 31, "author_insertion_code": "", "wt": "N", "mut": "A"}
    provenance = pd.DataFrame([{stage3.RAW_ID: "r1", "component_id": "C1", "if30_group": "G1", **row}])
    structural = pd.DataFrame([{stage3.RAW_ID: "r1", **row}, {stage3.RAW_ID: "r1", **row}])
    crosswalk = stage3.build_crosswalk(provenance, structural, structural)
    assert crosswalk.iloc[0]["structural_match_status"] == "ambiguous"


def test_hamilton_allocation_is_exact_and_deterministic():
    counts = {"C1": 20, "C2": 20, "C3": 20, "C4": 20}
    first = stage3.hamilton_quotas(counts, 22)
    second = stage3.hamilton_quotas(counts, 22)
    assert first == second
    assert sum(first.values()) == 22
    assert stage3.hamilton_quotas(counts, 44) == {key: 11 for key in counts}


def test_primary_selection_arms_share_component_quotas():
    rows = []
    for component in ("C1", "C2", "C3"):
        for index in range(4):
            rows.append({
                stage3.RAW_ID: f"{component}-{index}",
                stage3.COMPONENT: component,
                "if30_group": component,
                stage3.M3: float(index),
                "nomination_rank": 4 - index,
                "affinity_nomination_rank": index + 1,
                "receipt_verification_status": "PASS",
            })
    candidate = pd.DataFrame(rows)
    quotas = stage3.hamilton_quotas({"C1": 4, "C2": 4, "C3": 4}, 6)
    selected_a, _, _ = stage3.select_ids(candidate, quotas, "arm_a_random", 6, "primary_component_quota", 7)
    selected_c, _, _ = stage3.select_ids(candidate, quotas, "arm_c_arise_importance", 6, "primary_component_quota", 7)
    assert len(selected_a) == len(selected_c) == 6
    assert candidate[candidate[stage3.RAW_ID].isin(selected_a)].groupby(stage3.COMPONENT).size().to_dict() == quotas
    assert candidate[candidate[stage3.RAW_ID].isin(selected_c)].groupby(stage3.COMPONENT).size().to_dict() == quotas


def test_invalid_receipt_abstains_without_backfill():
    candidate = pd.DataFrame([
        {stage3.RAW_ID: "a", stage3.COMPONENT: "C1", "if30_group": "C1", stage3.M3: 2.0, "nomination_rank": 1, "affinity_nomination_rank": 1, "receipt_verification_status": "FAIL"},
        {stage3.RAW_ID: "b", stage3.COMPONENT: "C1", "if30_group": "C1", stage3.M3: 1.0, "nomination_rank": 2, "affinity_nomination_rank": 2, "receipt_verification_status": "PASS"},
    ])
    selected, nominated, records = stage3.select_ids(candidate, {"C1": 1}, "arm_c_arise_importance", 1, "primary_component_quota", 1)
    assert nominated == {"a"}
    assert selected == set()
    assert any(row["decision_reason"] == "abstained; no backfill" for row in records if row["nominated"])


def test_endpoint_boundaries_are_exact():
    values = pd.Series([-1.0, -0.1, 0.0, 0.1, 1.0])
    endpoints = stage3._endpoint_values(values)
    assert endpoints["large_effect"].tolist() == [True, False, False, False, True]
    assert endpoints["non_destabilizing"].tolist() == [True, True, True, False, False]
    assert endpoints["strengthening"].tolist() == [True, True, False, False, False]
    assert endpoints["exact_zero"].tolist() == [False, False, True, False, False]


def test_component_bootstrap_preserves_component_sampling():
    data = pd.DataFrame({
        stage3.RAW_ID: ["a", "b", "c", "d"],
        stage3.COMPONENT: ["C1", "C1", "C2", "C2"],
        stage3.LABEL: [-1.0, 1.0, -1.0, 1.0],
    })
    result = stage3.component_bootstrap_difference(data, {"a", "c"}, {"b", "d"}, "strengthening", 3)
    assert result["valid_bootstrap_replicates"] + result["undefined_bootstrap_replicates"] == stage3.BOOTSTRAP_REPLICATES


def test_heldout_label_isolation_audit():
    provenance, _refits, _hashes = stage3.load_and_verify_stage2()
    assert stage3.LABEL not in provenance.columns
    candidate = stage3.make_candidate_frame(provenance)
    assert stage3.LABEL not in candidate.columns


def test_historical_arise_v1_remains_blocked():
    audit_path = ROOT / "prototype4" / "results" / "phase6" / "grand_protocol_v1" / "stage2_arise_v2" / "arise_v1_implementation_audit.json"
    audit = __import__("json").loads(audit_path.read_text(encoding="utf-8"))
    assert audit["status"] == "BLOCKED / NOT REPLAYABLE"


def test_existing_stage3_output_is_not_overwritten(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="OUTPUT_ALREADY_EXISTS"):
        stage3.run_stage3(output)
    assert sentinel.read_text(encoding="utf-8") == "keep"
