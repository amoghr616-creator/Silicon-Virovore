import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "prototype4"
    / "analyze_grand_protocol_module1.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("grand_protocol_module1", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


module = load_module()


def make_prediction_frame(group_sizes=(5, 5)):
    rows = []
    raw_number = 1
    for group_number, size in enumerate(group_sizes, start=1):
        component = f"C{group_number:02d}"
        group = f"IF30_{group_number}"
        for offset in range(size):
            outcome = float(offset - 2 + group_number / 10)
            rows.append({
                "raw_id": f"raw-{raw_number}",
                "component_id": component,
                "if30_group": group,
                "ddG_mutation_kcal_mol": outcome,
                "M2_chemistry_prediction": outcome + 0.25,
                "M3_structure_prediction": outcome - 0.1,
            })
            raw_number += 1
    return pd.DataFrame(rows)


def make_218_inputs(tmp_path, duplicate=False, nonfinite=False):
    frame = make_prediction_frame((12,) * 9 + (11,) * 10)
    if duplicate:
        frame.loc[1, "raw_id"] = frame.loc[0, "raw_id"]
    if nonfinite:
        frame.loc[3, "M3_structure_prediction"] = np.nan

    metrics_rows = []
    for component, group in frame.groupby(["component_id", "if30_group"], sort=True):
        component_id, group_id = component
        metrics_rows.append({
            "component_id": component_id,
            "if30_group": group_id,
            "records": len(group),
            "M2_MAE": np.mean(np.abs(group["ddG_mutation_kcal_mol"] - group["M2_chemistry_prediction"])),
            "M3_MAE": np.mean(np.abs(group["ddG_mutation_kcal_mol"] - group["M3_structure_prediction"])),
        })
    metrics = pd.DataFrame(metrics_rows)

    predictions_path = tmp_path / "predictions.csv"
    metrics_path = tmp_path / "component_metrics.csv"
    manifest_path = tmp_path / "analysis_manifest.json"
    frame.to_csv(predictions_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    manifest_path.write_text("{}\n", encoding="utf-8")

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    hashes = {
        "predictions": digest(predictions_path),
        "component_metrics": digest(metrics_path),
        "analysis_manifest": digest(manifest_path),
    }
    return predictions_path, metrics_path, manifest_path, hashes


def test_global_metrics_and_paired_differences():
    frame = pd.DataFrame({
        "raw_id": ["a", "b", "c", "d"],
        "component_id": ["C1"] * 4,
        "if30_group": ["G1"] * 4,
        "ddG_mutation_kcal_mol": [1.0, 2.0, 3.0, 4.0],
        "M2_chemistry_prediction": [1.0, 2.0, 3.0, 4.0],
        "M3_structure_prediction": [4.0, 3.0, 2.0, 1.0],
    })

    result = module.compute_ranking_metrics(frame)

    assert result["models"]["M2_chemistry"]["global_spearman_rho"] == pytest.approx(1.0)
    assert result["models"]["M3_structure"]["global_pearson_r"] == pytest.approx(-1.0)
    assert result["models"]["M2_chemistry"]["pooled_mae_kcal_mol"] == pytest.approx(0.0)
    assert result["paired_differences"]["delta_spearman_M3_minus_M2"] == pytest.approx(-2.0)


def test_component_bootstrap_draws_whole_components_and_preserves_pairs():
    draws = module.draw_component_indices(3, replicates=25, seed=20261125)
    assert draws.shape == (25, 3)
    assert np.all((draws >= 0) & (draws < 3))

    frame = make_prediction_frame((5, 5, 5))
    within, _summary = module.compute_within_component_correlations(frame)
    result = module.compute_component_bootstrap_intervals(frame, within, replicates=25, seed=20261125)

    assert result["repeated_component_draws_preserved"] is True
    assert result["valid_replicates"]["global_spearman_M2"] == 25
    assert result["valid_replicates"]["paired_global_spearman_M3_minus_M2"] == 25


def test_component_eligibility_reports_exclusion_reasons():
    frame = make_prediction_frame((5, 4, 5, 5, 5))
    frame.loc[frame["component_id"].eq("C03"), "ddG_mutation_kcal_mol"] = 1.0
    frame.loc[frame["component_id"].eq("C04"), "M2_chemistry_prediction"] = 2.0
    frame.loc[frame["component_id"].eq("C05"), "M3_structure_prediction"] = 3.0

    table, summary = module.compute_within_component_correlations(frame)

    assert summary["eligible_component_count"] == 1
    assert table.loc[table.component_id.eq("C02"), "exclusion_reason"].item() == "fewer_than_5_records"
    assert "experimental_target_constant" in table.loc[table.component_id.eq("C03"), "exclusion_reason"].item()
    assert "M2_prediction_constant" in table.loc[table.component_id.eq("C04"), "exclusion_reason"].item()
    assert "M3_prediction_constant" in table.loc[table.component_id.eq("C05"), "exclusion_reason"].item()


def test_ties_are_broken_deterministically_by_raw_id():
    frame = pd.DataFrame({
        "raw_id": ["z", "a", "m", "b"],
        "component_id": ["C1"] * 4,
        "if30_group": ["G1"] * 4,
        "ddG_mutation_kcal_mol": [1.0, -1.0, 2.0, -2.0],
        "M2_chemistry_prediction": [0.0] * 4,
        "M3_structure_prediction": [0.0] * 4,
    })

    selected = module.select_top_candidates(frame, "M2_chemistry", "pooled_raw_prediction", 0.5)
    assert selected["raw_id"].tolist() == ["a", "b"]


def test_within_component_percentile_ranking_is_not_pooled():
    frame = pd.DataFrame({
        "raw_id": ["a1", "a2", "b1", "b2"],
        "component_id": ["C1", "C1", "C2", "C2"],
        "if30_group": ["G1", "G1", "G2", "G2"],
        "ddG_mutation_kcal_mol": [1.0, 2.0, 3.0, 4.0],
        "M2_chemistry_prediction": [1.0, 2.0, 100.0, 101.0],
        "M3_structure_prediction": [1.0, 2.0, 100.0, 101.0],
    })

    selected = module.select_top_candidates(
        frame,
        "M2_chemistry",
        "within_component_percentile",
        0.5,
    )
    assert selected["raw_id"].tolist() == ["a1", "b1"]


def test_top_ten_and_twenty_percent_use_ceiling_counts_and_classify_non_destabilizing():
    frame = make_prediction_frame((12,) * 9 + (11,) * 10)
    enrichment, selected = module.compute_top_candidate_enrichment(frame)

    assert len(frame) == 218
    assert set(selected["selection_size"]) == {22, 44}
    assert selected.groupby(["selection_fraction", "model", "ranking_method"]).size().eq(
        selected.groupby(["selection_fraction", "model", "ranking_method"])["selection_size"].first()
    ).all()
    model_rows = enrichment[enrichment["row_type"].eq("MODEL")]
    assert set(model_rows["number_selected"]) == {22, 44}
    assert set(selected["non_destabilizing"].unique()) <= {True, False}
    assert bool((selected["non_destabilizing"] == (selected[module.OUTCOME] <= 0)).all())


def test_invalid_hash_fails_closed(tmp_path):
    predictions, metrics, manifest, _hashes = make_218_inputs(tmp_path)

    with pytest.raises(ValueError, match="INPUT_HASH_MISMATCH:predictions"):
        module.load_and_validate_inputs(
            predictions,
            metrics,
            manifest,
            expected_hashes={
                "predictions": "0" * 64,
                "component_metrics": "0" * 64,
                "analysis_manifest": "0" * 64,
            },
        )


def test_duplicate_raw_id_fails_closed(tmp_path):
    predictions, metrics, manifest, hashes = make_218_inputs(tmp_path, duplicate=True)

    with pytest.raises(ValueError, match="DUPLICATE_RAW_IDS"):
        module.load_and_validate_inputs(predictions, metrics, manifest, hashes)


def test_nonfinite_data_fails_closed(tmp_path):
    predictions, metrics, manifest, hashes = make_218_inputs(tmp_path, nonfinite=True)

    with pytest.raises(ValueError, match="NONFINITE_VALUES:predictions:M3_structure_prediction"):
        module.load_and_validate_inputs(predictions, metrics, manifest, hashes)


def test_existing_output_directory_is_never_overwritten(tmp_path):
    output = tmp_path / "existing-output"
    output.mkdir()
    sentinel = output / "sentinel.txt"
    sentinel.write_text("preserve me", encoding="utf-8")

    with pytest.raises(FileExistsError, match="OUTPUT_ALREADY_EXISTS"):
        module.run_module1(
            predictions_path=tmp_path / "missing.csv",
            component_metrics_path=tmp_path / "missing_metrics.csv",
            input_manifest_path=tmp_path / "missing.json",
            output_dir=output,
            bootstrap_replicates=2,
        )

    assert sentinel.read_text(encoding="utf-8") == "preserve me"


def test_module1_writes_all_outputs_to_new_directory(tmp_path):
    output = tmp_path / "module1-output"
    manifest = module.run_module1(
        output_dir=output,
        bootstrap_replicates=2,
        seed=20261125,
    )

    assert manifest["status"] == "COMPLETED"
    assert set(path.name for path in output.iterdir()) == {
        "ranking_metrics.json",
        "within_component_correlations.csv",
        "top_candidate_enrichment.csv",
        "selected_candidates.csv",
        "component_bootstrap_intervals.json",
        "module1_manifest.json",
    }
    persisted_manifest = json.loads((output / "module1_manifest.json").read_text(encoding="utf-8"))
    assert persisted_manifest["input_sha256"] == module.EXPECTED_INPUT_SHA256
    assert persisted_manifest["ranking_methodology"]["selection_sizes"] == {
        "top_10_percent": 22,
        "top_20_percent": 44,
    }
