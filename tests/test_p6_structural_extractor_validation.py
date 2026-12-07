import importlib.util
import json
from pathlib import Path

import pytest


EXTRACTOR_PATH = (
    Path(__file__).resolve().parents[1]
    / "prototype4"
    / "extract_p6_structural_features_v3.py"
)
STRUCTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "prototype4"
    / "data"
    / "structures"
    / "mmcif"
    / "1bj1.cif"
)


def load_extractor_module():
    spec = importlib.util.spec_from_file_location(
        "p6_structural_extractor_v3",
        EXTRACTOR_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


extractor = load_extractor_module()


@pytest.fixture(scope="module")
def model():
    _structure, parsed_model = extractor.load_structure(STRUCTURE_PATH)
    return parsed_model


def h31(**overrides):
    mutation = {
        "wt": "N",
        "chain": "H",
        "position": 31,
        "icode": " ",
        "mut": "A",
    }
    mutation.update(overrides)
    return mutation


def calculate(model, group_1, group_2, mutation=None):
    return extractor.calculate_structural_features(
        model=model,
        mutation=mutation or h31(),
        partner_group_1=group_1,
        partner_group_2=group_2,
    )


def test_orientation_neutrality(model):
    target_first = calculate(model, ["H", "L"], ["V", "W"])
    target_second = calculate(model, ["V", "W"], ["H", "L"])

    assert target_first["partner_chain_ids"] == "V,W"
    assert target_second["partner_chain_ids"] == "V,W"
    assert target_first == target_second


@pytest.mark.parametrize(
    ("group_1", "group_2", "mutation", "message"),
    [
        (
            ["H", "V"],
            ["V", "W"],
            h31(),
            "PARTNER_GROUPS_OVERLAP",
        ),
        (
            ["H", "H"],
            ["V", "W"],
            h31(),
            "DUPLICATE_CHAIN_ID_IN_PARTNER_GROUP_1",
        ),
        (
            [],
            ["V", "W"],
            h31(),
            "PARTNER_GROUP_1_EMPTY",
        ),
        (
            ["H", "L"],
            [],
            h31(),
            "PARTNER_GROUP_2_EMPTY",
        ),
        (
            ["H", "L"],
            ["V", "W"],
            h31(chain="Q"),
            "MUTATION_CHAIN_NOT_IN_EXACTLY_ONE_PARTNER_GROUP",
        ),
        (
            ["H", "L"],
            ["H", "V"],
            h31(),
            "MUTATION_CHAIN_NOT_IN_EXACTLY_ONE_PARTNER_GROUP",
        ),
        (
            ["H", "L"],
            ["V", "X"],
            h31(),
            "PARTNER_CHAINS_MISSING_FROM_STRUCTURE",
        ),
    ],
)
def test_partition_validation(
    model,
    group_1,
    group_2,
    mutation,
    message,
):
    with pytest.raises(ValueError, match=message):
        calculate(model, group_1, group_2, mutation)


def test_wild_type_and_author_numbering(model):
    residue = extractor.get_residue_by_author_id(
        model["H"],
        h31(),
    )

    assert residue.resname == "ASN"
    assert extractor.residue_one_letter(residue) == "N"
    assert calculate(model, ["H", "L"], ["V", "W"])


def test_incorrect_wild_type_raises(model):
    with pytest.raises(ValueError, match="WT_RESIDUE_MISMATCH"):
        calculate(
            model,
            ["H", "L"],
            ["V", "W"],
            h31(wt="A"),
        )


def test_incorrect_insertion_code_raises_existing_missing_position_error(model):
    with pytest.raises(
        ValueError,
        match=r"MUTATION_POSITION_MISSING:H:31:A",
    ):
        calculate(
            model,
            ["H", "L"],
            ["V", "W"],
            h31(icode="A"),
        )


@pytest.mark.parametrize(
    ("identifier", "expected"),
    [
        ("1BJ1_HL_VW", ("1BJ1", ["H", "L"], ["V", "W"])),
        ("1BJ1_VW_HL", ("1BJ1", ["V", "W"], ["H", "L"])),
    ],
)
def test_parser_preserves_supplied_group_order(identifier, expected):
    assert extractor.parse_skempi_complex_identifier(
        {"#Pdb": identifier}
    ) == expected


def test_parser_rejects_overlapping_groups():
    with pytest.raises(
        ValueError,
        match="OVERLAPPING_SKEMPI_CHAIN_GROUPS",
    ):
        extractor.parse_skempi_complex_identifier(
            {"#Pdb": "1BJ1_HV_VW"}
        )


def test_parser_rejects_duplicate_chain_ids_within_group():
    with pytest.raises(
        ValueError,
        match="DUPLICATE_SKEMPI_CHAIN_ID_IN_GROUP",
    ):
        extractor.parse_skempi_complex_identifier(
            {"#Pdb": "1BJ1_HHL_VW"}
        )


def test_failure_row_is_fail_closed():
    row = extractor.failure_row(
        {
            "raw_id": "raw-1",
            "heldout_group": "test",
            "source_version": "v1",
            "source_record_key": "key-1",
            "raw_sha256": "hash",
        },
        "1BJ1",
        "STRUCTURE_FILE_NOT_FOUND:1BJ1",
    )

    assert row["feature_status"] == "FAIL"
    assert row["error"] == "STRUCTURE_FILE_NOT_FOUND:1BJ1"
    assert "relative_sasa_complex" not in row
    assert "interface_burial_A2" not in row
    assert "min_partner_heavy_atom_distance_A" not in row
    assert "heavy_atom_contact_pairs_4_5A" not in row
    assert "partner_residue_contacts_4_5A" not in row


def test_process_record_missing_structure_fails_before_feature_calculation():
    record = {
        "raw_id": "raw-1",
        "original_line": json.dumps(
            {
                "#Pdb": "1BJ1_HL_VW",
                "Mutation(s)_PDB": "NH31A",
            }
        ),
    }

    with pytest.raises(
        ValueError,
        match=r"^STRUCTURE_FILE_NOT_FOUND:1BJ1$",
    ):
        extractor.process_record(
            record=record,
            structure_index={},
            structure_cache={},
            structure_hash_cache={},
        )
