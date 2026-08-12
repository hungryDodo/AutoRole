from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from autorole.data.n1_indoor_prepared_v3 import (
    IndoorMetadataRowV3,
    build_indoor_metadata_fixture_v3,
    validate_indoor_metadata_fixture_v3,
)
from autorole.data.n1_prepared_v3 import INDOOR_NODE_IDS, require_real_source_bound_plan_v3
from autorole.data.n1_intel_prepared_v3 import (
    IntelMetadataRowV3,
    build_intel_metadata_fixture_v3,
    validate_intel_metadata_fixture_v3,
)
from autorole.experiment.n1_indoor_intel_prepared_v3_contract import (
    CONFIG_PATH,
    EXPECTED_CONFIG_RAW_SHA256,
    EXPECTED_CONFIG_SEMANTIC_SHA256,
    grid_center_us,
    grid_index,
    load_contract,
    split_bucket,
    validate_contract,
)


def _indoor_rows() -> tuple[IndoorMetadataRowV3, ...]:
    rows: list[IndoorMetadataRowV3] = []
    for acquisition in ("A", "B"):
        for step in range(34):
            timestamp = (
                step * 10_000_000
                if acquisition == "A" or step == 0
                else 1_000_000_000 + (step - 1) * 10_000_000
            )
            for node in INDOOR_NODE_IDS:
                rows.append(IndoorMetadataRowV3(
                    f"{acquisition}-{step}-{node}", timestamp, acquisition, node, len(rows),
                ))
    return tuple(rows)


def _intel_rows(*, steps: int = 512) -> tuple[IntelMetadataRowV3, ...]:
    rows: list[IntelMetadataRowV3] = []
    for step in range(steps):
        center = 15_000_000 + step * 30_000_000
        rows.append(IntelMetadataRowV3(
            f"a-{step}", center - 2_000_000, (7 - step) % 101, 1, step * 2,
        ))
        rows.append(IntelMetadataRowV3(
            f"b-{step}", center + 3_000_000, step % 11, 2, step * 2 + 1,
        ))
    return tuple(rows)


def test_contract_loads_from_one_pinned_canonical_file() -> None:
    contract = load_contract()
    assert contract["schema"] == "autorole.n1.indoor-intel-prepared-v3.contract"
    assert contract["execution"] == {
        "mode": "design_and_metadata_audit_only",
        "execute_authorized": False,
        "ready_to_materialize": False,
        "ready_to_train": False,
        "output_root": None,
    }
    assert len(EXPECTED_CONFIG_RAW_SHA256) == 64
    assert len(EXPECTED_CONFIG_SEMANTIC_SHA256) == 64
    assert CONFIG_PATH.is_file()


def test_contract_validation_is_data_free(monkeypatch: pytest.MonkeyPatch) -> None:
    original = Path.read_bytes
    opened: list[Path] = []

    def guarded(path: Path) -> bytes:
        resolved = path.resolve()
        opened.append(resolved)
        if resolved != CONFIG_PATH.resolve():
            raise AssertionError(f"design validator opened non-contract path: {resolved}")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    assert load_contract()["contract_id"].endswith("_v1")
    assert opened == [CONFIG_PATH.resolve()]


def test_contract_rejects_semantic_and_schema_drift() -> None:
    original = load_contract()
    attacks = []
    changed = json.loads(json.dumps(original)); changed["anchors"][1]["time_grid"]["period_us"] = 60_000_000; attacks.append(changed)
    changed = json.loads(json.dumps(original)); changed["anchors"][1]["time_grid"]["epoch_role"] = "global_clock"; attacks.append(changed)
    changed = json.loads(json.dumps(original)); changed["anchors"][1]["time_grid"]["complete_segment_split_assignment"][0]["split"] = "test"; attacks.append(changed)
    changed = json.loads(json.dumps(original)); changed["anchors"][0]["grouping"]["outcome_fields_allowed"] = True; attacks.append(changed)
    changed = json.loads(json.dumps(original)); changed["anchors"][1]["graph"]["dynamic_neighbors"] = True; attacks.append(changed)
    changed = json.loads(json.dumps(original)); changed["shared_rules"]["caller_metadata_fixture_policy"] = "real_source_evidence"; attacks.append(changed)
    changed = json.loads(json.dumps(original)); changed["shared_rules"]["real_source_evidence_policy"] = "caller_rows_are_enough"; attacks.append(changed)
    changed = json.loads(json.dumps(original)); changed["attacker_field"] = 1; attacks.append(changed)
    changed = json.loads(json.dumps(original)); changed["schema_version"] = True; attacks.append(changed)
    for attack in attacks:
        with pytest.raises(ValueError):
            validate_contract(attack)


def test_contract_loader_rejects_duplicate_json_and_noncanonical_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    duplicate = tmp_path / "contract.json"
    duplicate.write_text(raw.replace("{", '{"schema":"attacker",', 1), encoding="utf-8")
    from autorole.experiment import n1_indoor_intel_prepared_v3_contract as module

    with pytest.raises(ValueError):
        module.load_contract(duplicate)
    monkeypatch.setattr(module, "CONFIG_PATH", duplicate)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        module.load_contract(duplicate)


def test_split_and_grid_bytes_are_frozen() -> None:
    assert split_bucket("data.txt\x1ftime_grid_30s\x1f0\x1f0") == 1
    assert grid_index(0) == 0
    assert grid_index(29_999_999) == 0
    assert grid_index(30_000_000) == 1
    assert grid_center_us(0) == 15_000_000
    assert grid_center_us(1) == 45_000_000
    for value in (True, -1, 1.0, "1"):
        with pytest.raises(ValueError):
            grid_index(value)  # type: ignore[arg-type]


def test_indoor_is_acquisition_first_and_drops_shared_timestamp() -> None:
    rows = _indoor_rows()
    plan = build_indoor_metadata_fixture_v3(rows)
    validate_indoor_metadata_fixture_v3(plan, rows)
    assert plan.dataset_id == "indoor_fire"
    assert plan.caller_metadata_summary["ambiguous_cross_acquisition_timestamp_count"] == 1
    assert plan.caller_metadata_summary["ambiguous_row_count"] == 18
    assert len(plan.groups) == 2
    assert all(len(group.timestamps_us) == 33 for group in plan.groups)
    assert [group.timestamps_us[0] for group in plan.groups] == [10_000_000, 1_000_000_000]
    assert all(group.window_starts == (0,) for group in plan.groups)
    assert plan.graph_manifest["dynamic_neighbors"] is False


def test_indoor_duplicate_cell_and_plan_resign_fail_closed() -> None:
    rows = _indoor_rows()
    with pytest.raises(ValueError, match="duplicate"):
        build_indoor_metadata_fixture_v3(rows + (replace(
            rows[-1], row_id="new-duplicate-cell", source_offset=999_999,
        ),))
    plan = build_indoor_metadata_fixture_v3(rows)
    forged_group = replace(plan.groups[0], split="test" if plan.groups[0].split != "test" else "train")
    forged = replace(plan, groups=(forged_group, *plan.groups[1:]))
    with pytest.raises(ValueError):
        validate_indoor_metadata_fixture_v3(forged, rows)


def test_intel_uses_utc_grid_not_epoch_and_selects_metadata_only() -> None:
    rows = list(_intel_rows())
    # Same mote/bin collision: the exact center wins independent of epoch and payload.
    rows.append(IntelMetadataRowV3("winner", 15_000_000, 999_999, 1, 999_999))
    plan = build_intel_metadata_fixture_v3(tuple(reversed(rows)))
    validate_intel_metadata_fixture_v3(plan, tuple(reversed(rows)))
    assert len(plan.groups) == 1
    group = plan.groups[0]
    assert group.split == "train"
    assert len(group.timestamps_us) == 512
    assert group.timestamps_us[:2] == (15_000_000, 45_000_000)
    assert group.step_ids is None
    first_node = [row for row in group.rows if row.time_index == 0 and row.node_index == 0]
    assert [row.row_id for row in first_node] == ["winner"]
    assert plan.caller_metadata_summary["duplicate_rows_dropped"] == 1
    assert plan.graph_manifest["dynamic_neighbors"] is False


def test_intel_missing_grid_bin_resets_and_drops_incomplete_tails() -> None:
    before = _intel_rows(steps=512)
    after = tuple(
        replace(
            row,
            row_id=f"later-{row.row_id}",
            timestamp_us=row.timestamp_us + 513 * 30_000_000,
            source_offset=row.source_offset + 1_000_000,
        )
        for row in _intel_rows(steps=512)
    )
    plan = build_intel_metadata_fixture_v3(before + after)
    validate_intel_metadata_fixture_v3(plan, before + after)
    assert len(plan.groups) == 2
    assert [group.segment_ordinal for group in plan.groups] == [0, 1]
    assert [group.split for group in plan.groups] == ["train", "val"]
    assert plan.caller_metadata_summary["contiguous_segment_count"] == 2
    assert plan.caller_metadata_summary["dropped_tail_bin_count"] == 0


def test_intel_plan_rejects_duplicate_row_ids_and_resigned_plan() -> None:
    rows = _intel_rows()
    with pytest.raises(ValueError, match="row IDs"):
        build_intel_metadata_fixture_v3(rows + (replace(rows[-1], timestamp_us=rows[-1].timestamp_us + 1),))
    plan = build_intel_metadata_fixture_v3(rows)
    forged = replace(plan, caller_metadata_summary={
        **plan.caller_metadata_summary, "duplicate_rows_dropped": 9,
    })
    with pytest.raises(ValueError):
        validate_intel_metadata_fixture_v3(forged, rows)


def test_metadata_plans_are_input_order_invariant_and_bool_fail_closed() -> None:
    indoor = _indoor_rows()
    intel = _intel_rows()
    assert build_indoor_metadata_fixture_v3(indoor) == build_indoor_metadata_fixture_v3(tuple(reversed(indoor)))
    assert build_intel_metadata_fixture_v3(intel) == build_intel_metadata_fixture_v3(tuple(reversed(intel)))
    with pytest.raises(ValueError):
        build_indoor_metadata_fixture_v3((replace(indoor[0], timestamp_us=True), *indoor[1:]))
    with pytest.raises(ValueError):
        build_intel_metadata_fixture_v3((replace(intel[0], source_offset=True), *intel[1:]))


def test_caller_metadata_fixtures_cannot_masquerade_as_real_source_evidence() -> None:
    fabricated_indoor = tuple(
        IndoorMetadataRowV3(
            f"fabricated-{step}-{node}", step * 10_000_000,
            "FAKE_ACQUISITION", node, step * len(INDOOR_NODE_IDS) + node_index,
        )
        for step in range(32)
        for node_index, node in enumerate(INDOOR_NODE_IDS)
    )
    fabricated_intel = _intel_rows()
    indoor = build_indoor_metadata_fixture_v3(fabricated_indoor)
    intel = build_intel_metadata_fixture_v3(fabricated_intel)
    for fixture in (indoor, intel):
        assert fixture.evidence_class == "untrusted_caller_supplied_metadata_fixture"
        assert fixture.real_source_bound is False
        assert fixture.materialization_authorized is False
        assert fixture.training_authorized is False
        assert fixture.plan_manifest["source_audit_receipt_sha256"] is None
        assert "contract_raw_sha256" not in fixture.plan_manifest
        assert "contract_semantic_sha256" not in fixture.plan_manifest
        assert "raw_source_sha256" not in fixture.plan_manifest
        with pytest.raises(PermissionError, match="not real-source evidence"):
            require_real_source_bound_plan_v3(fixture)
