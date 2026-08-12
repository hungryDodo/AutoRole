"""Regression tests for the data-free Indoor/Intel prepared-v2 freeze."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from autorole.experiment.n1_indoor_intel_prepared_v2_contract import (
    CONFIG_PATH,
    DATA_ACCESS_SENTINEL,
    build_indoor_virtual_edges,
    build_intel_coordinate_k4_edges,
    build_contract,
    split_bucket,
    split_payload,
    validate_intel_canonical_epoch_rows,
    validate_contract,
)


def _write(tmp_path: Path, value: object) -> Path:
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_contract_is_design_only_and_freezes_two_anchor_roster() -> None:
    contract = build_contract()
    assert contract["execution"]["execute_authorized"] is False
    assert contract["execution"]["ready_to_execute"] is False
    assert [anchor["dataset_id"] for anchor in contract["anchors"]] == ["indoor_fire", "intel_lab"]
    assert contract["anchors"][0]["windows"]["length_steps"] == 32
    assert contract["anchors"][1]["windows"]["length_steps"] == 64
    assert validate_contract(contract) == contract
    assert DATA_ACCESS_SENTINEL == "no_dataset_paths_or_raw_values_are_opened_by_this_design_validator"


def test_split_payload_is_byte_exact_nfc_utf8_little_endian_and_label_free() -> None:
    payload = split_payload("contract", 7, "file\x1facq\x1f0")
    assert payload == b"contract\0" + (7).to_bytes(8, "little") + b"\0file\x1facq\x1f0"
    assert split_bucket("contract", 7, "file\x1facq\x1f0") == 6
    with pytest.raises(ValueError, match="already be NFC"):
        split_payload("contract", 7, "e\u0301")
    with pytest.raises(ValueError, match="cannot contain NUL"):
        split_payload("contract", 7, "x\0y")


def test_indoor_and_intel_graphs_are_independently_recomputable() -> None:
    indoor = build_indoor_virtual_edges(("a", "b", "c", "d"))
    assert indoor == sorted(indoor) and all(left < right for left, right in indoor)
    intel = build_intel_coordinate_k4_edges()
    assert len(intel) == 216 and intel == sorted(intel)


def test_intel_epoch_aggregation_allows_multiple_motes_and_keeps_complete_block() -> None:
    rows = [
        row
        for epoch in range(1, 513)
        for row in ((epoch, epoch * 1_000_000, 1), (epoch, epoch * 1_000_000, 2))
    ]
    summary = validate_intel_canonical_epoch_rows(rows)
    assert summary == {
        "canonical_row_count": 1024,
        "distinct_epoch_count": 512,
        "segment_lengths": [512],
        "complete_block_count": 1,
        "retained_distinct_epoch_count": 512,
        "dropped_tail_distinct_epoch_count": 0,
    }


def test_intel_epoch_aggregation_rejects_inconsistent_timestamp_and_order() -> None:
    with pytest.raises(ValueError, match="identical UTC timestamp"):
        validate_intel_canonical_epoch_rows([(1, 1_000_000, 1), (1, 2_000_000, 2)])
    with pytest.raises(ValueError, match="distinct epochs must be strictly increasing"):
        validate_intel_canonical_epoch_rows([(2, 1_000_000, 1), (1, 2_000_000, 1)])
    with pytest.raises(ValueError, match="timestamps must be strictly increasing"):
        validate_intel_canonical_epoch_rows([(1, 2_000_000, 1), (2, 1_000_000, 1)])


def test_intel_gap_starts_new_segment_and_drops_only_incomplete_segment_tail() -> None:
    rows = [(epoch, epoch * 1_000_000, 1) for epoch in range(1, 513)]
    rows.append((513, 1_413_000_000, 1))  # 901 s after epoch 512.
    summary = validate_intel_canonical_epoch_rows(rows)
    assert summary["segment_lengths"] == [512, 1]
    assert summary["complete_block_count"] == 1
    assert summary["retained_distinct_epoch_count"] == 512
    assert summary["dropped_tail_distinct_epoch_count"] == 1


@pytest.mark.parametrize(
    ("path", "replacement"),
    [
        (("schema_version",), True),
        (("shared_rules", "split_seed"), True),
        (("shared_rules", "split_buckets", "train", 0), True),
        (("anchors", 0, "source_format", "cadence_seconds"), True),
        (("anchors", 1, "source_format", "maximum_forward_gap_seconds"), True),
        (("anchors", 1, "streaming", "maximum_resident_payload_bytes"), True),
        (("execution", "execute_authorized"), True),
        (("anchors", 0, "graph", "dynamic_neighbors"), True),
    ],
)
def test_contract_rejects_bool_and_execution_relaxation(path: tuple[object, ...], replacement: object) -> None:
    value = build_contract()
    cursor: object = value
    for segment in path[:-1]:
        cursor = cursor[segment]  # type: ignore[index]
    cursor[path[-1]] = replacement  # type: ignore[index]
    with pytest.raises(ValueError):
        validate_contract(value)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda value: value["anchors"].append(deepcopy(value["anchors"][0])),
        lambda value: value["anchors"][0]["raw_files"][0].update(sha256="0" * 64),
        lambda value: value["anchors"][0]["raw_files"][0].update(relative_path="../escape.csv"),
        lambda value: value["anchors"][1]["graph"].update(mode="source_connectivity"),
        lambda value: value["anchors"][1]["streaming"].update(full_tensor_materialization="allowed"),
        lambda value: value["shared_rules"]["output"].update(path="runs/now"),
    ],
)
def test_contract_rejects_roster_path_graph_streaming_and_output_drift(mutate: object) -> None:
    value = build_contract()
    mutate(value)  # type: ignore[operator]
    with pytest.raises(ValueError):
        validate_contract(value)


def test_contract_rejects_duplicate_json_key(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema":"a","schema":"b"}', encoding="utf-8")
    from autorole.experiment.n1_indoor_intel_prepared_v2_contract import load_contract

    # The alternate path itself is rejected before I/O; canonical config parsing
    # separately uses an object_pairs hook.  This is the required no-follow path gate.
    with pytest.raises(ValueError, match="canonical"):
        load_contract(duplicate)


def test_config_path_cannot_be_replaced_or_resealed(tmp_path: Path) -> None:
    replacement = _write(tmp_path, build_contract())
    from autorole.experiment.n1_indoor_intel_prepared_v2_contract import load_contract

    assert replacement != CONFIG_PATH
    with pytest.raises(ValueError, match="canonical"):
        load_contract(replacement)


def test_contract_rejects_unknown_nested_key_and_static_role_drift() -> None:
    value = build_contract()
    value["anchors"][0]["source_format"]["invented"] = "no"
    with pytest.raises(ValueError, match="keys mismatch"):
        validate_contract(value)
    value = build_contract()
    value["anchors"][1]["prospective_group_reset"]["block"] = "64_epochs"
    with pytest.raises(ValueError, match="Intel contract semantics"):
        validate_contract(value)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda value: value["anchors"][0]["row_filter"].update(outcome_or_progress_filter="fire_only"),
        lambda value: value["anchors"][0]["prospective_group_reset"].update(start="scenario_label_change"),
        lambda value: value["anchors"][0]["source_format"]["required_columns"].append("progress_label"),
        lambda value: value["anchors"][0]["tensor"].update(missing_cell="nan"),
        lambda value: value["anchors"][1]["prospective_group_reset"].update(tail="keep_partial"),
        lambda value: value["anchors"][1]["prospective_group_reset"].update(epoch_timestamp="take_first_row"),
        lambda value: value["anchors"][1]["prospective_group_reset"].update(distinct_epoch_order="sort_silently"),
        lambda value: value["anchors"][1]["graph"].update(edge_count=215),
        lambda value: value["anchors"][0]["source_format"].update(header_line_bytes_sha256="0" * 64),
    ],
)
def test_contract_rejects_outcome_leak_tensor_tail_graph_and_header_drift(mutate: object) -> None:
    value = build_contract()
    mutate(value)  # type: ignore[operator]
    with pytest.raises(ValueError):
        validate_contract(value)


def test_design_load_has_no_dataset_access(monkeypatch: pytest.MonkeyPatch) -> None:
    from autorole.experiment import n1_indoor_intel_prepared_v2_contract as module

    original = Path.read_bytes
    seen: list[Path] = []

    def guarded(path: Path) -> bytes:
        seen.append(path)
        if path.resolve() != CONFIG_PATH.resolve():
            raise AssertionError(f"unexpected data access: {path}")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    assert module.build_contract()["status"] == "frozen_design_not_executed"
    assert seen == [CONFIG_PATH]
