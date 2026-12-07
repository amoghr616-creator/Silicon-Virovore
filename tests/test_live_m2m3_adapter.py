import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.mutation_context import (
    MULTIPLE_SUBSTITUTIONS,
    build_mutation_context,
)
from src.p4_integrated_gate import (
    make_structural_validation_receipt,
    structural_receipt_sha256,
)
from src.p4_live_m2m3_adapter import (
    LiveM2M3Adapter,
    LiveAssessmentLedger,
    STRUCTURAL_DESCRIPTORS,
    TRAINING_PATH,
)
from src.population_runner import generate_candidates


ROOT = Path(__file__).resolve().parents[1]
STRUCTURE = ROOT / "prototype4" / "data" / "structures" / "mmcif" / "1bj1.cif"


@pytest.fixture(scope="module")
def training():
    return pd.read_csv(TRAINING_PATH, dtype={"raw_id": str})


@pytest.fixture(scope="module")
def row_4886(training):
    return training.loc[training["raw_id"] == "4886"].iloc[0].to_dict()


@pytest.fixture(scope="module")
def adapter():
    return LiveM2M3Adapter(
        excluded_components={"IF30_fd8ab95e91"},
        fit_id="test-live-adapter",
    )


def context(parent="NCD", child="HCD", **kwargs):
    return build_mutation_context(
        candidate_id=kwargs.pop("candidate_id", "candidate-1"),
        run_id="test-live",
        generation=1,
        parent_candidate_id=kwargs.pop("parent_candidate_id", "parent-1"),
        parent_sequence=parent,
        child_sequence=child,
        operator_name="test",
        **kwargs,
    )


def receipt_for(row, **overrides):
    path = Path(row["structure_file"])
    receipt = make_structural_validation_receipt(
        raw_id=str(row["raw_id"]),
        pdb_id=str(row["pdb_id"]),
        source_structure_path=path,
        source_structure_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        target_chains=["H", "L"],
        partner_chains=["V", "W"],
        author_chain=str(row["author_chain"]),
        author_residue_number=int(row["author_residue_number"]),
        author_insertion_code="",
        wt_aa=str(row["wt_aa"]),
        validation_timestamp_utc="2026-11-28T00:00:00Z",
    )
    receipt.update(overrides)
    receipt["receipt_sha256"] = structural_receipt_sha256(receipt)
    return receipt


def identity_for(row, **overrides):
    identity = {
        "raw_id": str(row["raw_id"]),
        "if30_group": str(row["if30_group"]),
        "pdb_id": str(row["pdb_id"]),
        "source_structure_path": str(row["structure_file"]),
        "source_structure_sha256": str(row["structure_sha256"]),
        "target_chains": ["H", "L"],
        "partner_chains": ["V", "W"],
        "author_chain": str(row["author_chain"]),
        "author_residue_number": int(row["author_residue_number"]),
        "author_insertion_code": "",
        "wt": str(row["wt_aa"]),
    }
    identity.update(overrides)
    return identity


def features_for(row):
    return {
        key: row[key]
        for key in STRUCTURAL_DESCRIPTORS
    } | {
        "feature_status": row["feature_status"],
        "pdb_id": row["pdb_id"],
        "structure_sha256": row["structure_sha256"],
        "author_chain": row["author_chain"],
        "author_residue_number": int(row["author_residue_number"]),
        "author_insertion_code": (
            "" if pd.isna(row["author_insertion_code"])
            else str(row["author_insertion_code"]).strip().upper()
        ),
        "wt_aa": row["wt_aa"],
        "partner_chain_ids": row["partner_chain_ids"],
    }


def mapped_context_for_row(row):
    """Construct a fixture mutation only after exact parent-chain mapping."""
    from prototype4.extract_p6_structural_features_v3 import (
        load_structure,
        residue_one_letter,
    )
    structure, model = load_structure(Path(row["structure_file"]))
    chain = model[str(row["author_chain"])]
    residues = [
        (residue, residue_one_letter(residue))
        for residue in chain.get_residues()
    ]
    residues = [
        (residue, aa)
        for residue, aa in residues
        if aa in set("ACDEFGHIKLMNPQRSTVWY")
    ]
    parent = "".join(aa for _, aa in residues)
    raw_icode = row.get("author_insertion_code")
    expected_icode = "" if pd.isna(raw_icode) else str(raw_icode).strip().upper()
    matches = [
        index for index, (residue, _) in enumerate(residues)
        if int(residue.id[1]) == int(row["author_residue_number"])
        and str(residue.id[2]).strip().upper() == expected_icode
    ]
    assert len(matches) == 1
    position = matches[0]
    assert parent[position] == str(row["wt_aa"])
    child = parent[:position] + str(row["mut_aa"]) + parent[position + 1:]
    return context(
        parent=parent,
        child=child,
        candidate_id=f"mapped-{row['raw_id']}",
    )


def test_bundle_excludes_entire_1bj1_component(adapter, training):
    assert "IF30_fd8ab95e91" in adapter.bundle.excluded_components
    excluded = set(training.loc[training["if30_group"] == "IF30_fd8ab95e91", "raw_id"])
    assert {"4885", "4886"}.issubset(excluded)
    assert excluded.isdisjoint(set(adapter.bundle.training_record_ids))


def test_valid_m2_inference_is_typed_and_fit_once(adapter):
    result = adapter.assess(context())
    assert result.m2_status == "M2_PASS"
    assert isinstance(result.m2_prediction, float)
    assert result.m3_status == "M3_ABSTAIN_NO_STRUCTURE"
    assert result.m3_prediction is None
    assert result.arise_assessment_status == "TELEMETRY_ONLY_NOT_CONNECTED"
    assert result.ale_integration_status == "ALE_INTEGRATION_BLOCKED_NO_VALIDATED_MAPPING"


def test_valid_1bj1_receipt_produces_m3(adapter, row_4886):
    result = adapter.assess(
        mapped_context_for_row(row_4886),
        candidate_identity=identity_for(row_4886),
        structural_receipt=receipt_for(row_4886),
        structural_features=features_for(row_4886),
    )
    assert result.m2_status == "M2_PASS"
    assert result.m3_status == "M3_PASS"
    assert isinstance(result.m3_prediction, float)
    assert result.structure_receipt_status == "PASS"
    assert result.structure_descriptor_sha256


def test_missing_receipt_abstains_m3_without_replacing_m2(adapter):
    result = adapter.assess(context())
    assert result.m2_status == "M2_PASS"
    assert result.m3_status == "M3_ABSTAIN_NO_STRUCTURE"
    assert result.m3_prediction is None


def test_tampered_structure_hash_abstains_m3(adapter, row_4886):
    receipt = receipt_for(row_4886, source_structure_sha256="0" * 64)
    result = adapter.assess(
        context(),
        candidate_identity=identity_for(row_4886, source_structure_sha256="0" * 64),
        structural_receipt=receipt,
        structural_features=features_for(row_4886),
    )
    assert result.m2_status == "M2_PASS"
    assert result.m3_status == "M3_ABSTAIN_HASH_MISMATCH"
    assert result.m3_prediction is None


def test_wrong_wild_type_abstains_m3(adapter, row_4886):
    receipt = receipt_for(row_4886, wt_aa="A")
    result = adapter.assess(
        context(),
        candidate_identity=identity_for(row_4886, wt="A"),
        structural_receipt=receipt,
        structural_features=features_for(row_4886),
    )
    assert result.m3_status == "M3_ABSTAIN_RESIDUE_MISMATCH"


def test_chain_partition_mismatch_abstains_m3(adapter, row_4886):
    receipt = receipt_for(row_4886)
    result = adapter.assess(
        context(),
        candidate_identity=identity_for(row_4886, partner_chains=["H", "W"]),
        structural_receipt=receipt,
        structural_features=features_for(row_4886),
    )
    assert result.m3_status == "M3_ABSTAIN_CHAIN_MISMATCH"


def test_insertion_code_mismatch_abstains_m3(adapter, row_4886):
    receipt = receipt_for(row_4886, author_insertion_code="A")
    result = adapter.assess(
        context(),
        candidate_identity=identity_for(row_4886, author_insertion_code="A"),
        structural_receipt=receipt,
        structural_features=features_for(row_4886),
    )
    assert result.m3_status == "M3_ABSTAIN_RESIDUE_MISMATCH"


def test_incomplete_or_nonfinite_descriptors_abstain(adapter, row_4886):
    features = features_for(row_4886)
    features.pop("relative_sasa_complex")
    result = adapter.assess(
        context(),
        candidate_identity=identity_for(row_4886),
        structural_receipt=receipt_for(row_4886),
        structural_features=features,
    )
    assert result.m3_status == "M3_ABSTAIN_INCOMPLETE_FEATURES"



def test_feature_row_from_wrong_residue_abstains(adapter, row_4886):
    features = features_for(row_4886)
    features["author_residue_number"] += 1
    result = adapter.assess(
        mapped_context_for_row(row_4886),
        candidate_identity=identity_for(row_4886),
        structural_receipt=receipt_for(row_4886),
        structural_features=features,
    )
    assert result.m3_status == "M3_ABSTAIN_FEATURE_IDENTITY_MISMATCH"
    assert result.m3_prediction is None


def test_multi_mutation_abstains_without_additivity(adapter):
    multi = context(parent="NCD", child="HED", candidate_id="multi")
    result = adapter.assess(multi)
    assert multi.mutation_classification == MULTIPLE_SUBSTITUTIONS
    assert result.m2_status == "M2_ABSTAIN_MULTI_MUTATION"
    assert result.m3_status == "M3_ABSTAIN_MULTI_MUTATION"
    assert result.m2_prediction is None
    assert result.m3_prediction is None


def test_training_overlap_is_rejected_without_component_exclusion(row_4886):
    adapter = LiveM2M3Adapter(fit_id="test-overlap")
    result = adapter.assess(
        context(),
        candidate_identity=identity_for(row_4886),
        structural_receipt=receipt_for(row_4886),
        structural_features=features_for(row_4886),
    )
    assert result.m2_status == "M2_ABSTAIN_TRAINING_OVERLAP"
    assert result.m3_status == "M3_ABSTAIN_MODEL_UNAVAILABLE"


def test_shadow_assessment_reaches_real_candidate_processing_path():
    adapter = LiveM2M3Adapter(fit_id="production-candidate-path")
    ledger = LiveAssessmentLedger()
    parent = "MKLAVFALLVFFAGSSDLIRR"
    candidates = generate_candidates(
        parent,
        population_size=4,
        mutation_rate=0.05,
        arise_enabled=False,
        mutation_guidance_mode="uniform_matched",
        generation=1,
        run_id="production-candidate-path",
        random_seed=31,
        live_m2m3_adapter=adapter,
        live_assessment_ledger=ledger,
        parent_candidate_id="production-candidate-path:root",
    )
    assert len(candidates) == 4
    assert len(ledger.records) == 4
    assert all("live_m2m3_assessment" in candidate.metadata for candidate in candidates)
    assert all(record.m3_status == "M3_ABSTAIN_NO_STRUCTURE" for record in ledger.records)
    assert ledger.summary()["shadow_fitness_changes"] == 0


def test_assessment_records_are_label_free():
    adapter = LiveM2M3Adapter(fit_id="label-free")
    record = adapter.assess(context()).to_dict()
    encoded = json.dumps(record)
    assert "ddG_mutation_kcal_mol" not in encoded
    assert "experimental_endpoint" not in encoded


def test_live_assessment_artifacts_are_created_without_overwrite(tmp_path):
    adapter = LiveM2M3Adapter(fit_id="artifact-test")
    ledger = LiveAssessmentLedger()
    ledger.add(adapter.assess(context()))
    output = tmp_path / "live_arise_v2_shadow_v1"
    ledger.write_artifacts(output, context_summary={"coverage_status": "PARTIAL"})
    expected = {
        "live_model_assessment_provenance.jsonl",
        "live_mutation_context_summary.json",
        "live_m2m3_metrics.json",
        "live_gate_decisions.csv",
        "live_integration_summary.json",
        "live_integration_manifest.json",
        "live_integrity_hashes.txt",
    }
    assert expected == {path.name for path in output.iterdir()}
    with pytest.raises(FileExistsError):
        ledger.write_artifacts(output, context_summary={})

