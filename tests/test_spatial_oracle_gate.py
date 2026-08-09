from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.data.types import SensorGraphData, SplitInfo, save_sensor_graph
from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.checkpoints import processed_fingerprint
from autorole.train.spatial_oracle_gate import (
    SpatialOracleConfig,
    build_seeded_spatial_task,
    execute_spatial_oracle_gate,
    load_spatial_oracle_contract,
    run_spatial_oracle_gate,
    spatial_oracle_plan,
)


ROOT = Path(__file__).resolve().parents[1]


def _fixture() -> SensorGraphData:
    steps, nodes = 240, 9
    groups = np.repeat([f"group_{index}" for index in range(12)], 20)
    event = np.zeros((steps, nodes), dtype=np.float32)
    for group in range(12):
        start = group * 20
        event[start + 2 : start + 18] = 1.0
    split = SplitInfo(
        train=np.arange(0, 80),
        val=np.arange(80, 160),
        test=np.arange(160, 240),
    )
    return SensorGraphData(
        x=np.zeros((steps, nodes, 1), dtype=np.float32),
        mask=np.ones((steps, nodes, 1), dtype=np.float32),
        timestamps=np.arange(steps),
        node_ids=[f"node_{index}" for index in range(nodes)],
        channel_names=["pm"],
        labels={"publisher_fire": event},
        metadata={"dataset": "fixture", "groups_by_time": groups.tolist()},
        split=split,
    )


def _config() -> SpatialOracleConfig:
    return SpatialOracleConfig(
        event_label="publisher_fire",
        channel=0,
        coordinate_seed=71,
        coordinate_area_m=(4.0, 4.0),
        knn_k=3,
        field_sigma_m=0.75,
        field_amplitude_train_std=2.0,
        center_step_std_fraction_of_sigma=0.03,
        reporter_budget_k=3,
        min_oracle_relative_rmse_gain=0.0,
        min_winning_validation_groups=0,
        required_positive_validation_groups=4,
        min_within_group_subset_change_fraction=0.0,
    )


def test_seeded_spatial_task_is_group_safe_and_split_independent() -> None:
    data = _fixture()
    task = build_seeded_spatial_task(data, _config())
    changed = _fixture()
    changed.labels["publisher_fire"][:80] = 0.0
    changed_task = build_seeded_spatial_task(changed, _config())

    np.testing.assert_array_equal(task.coords, changed_task.coords)
    np.testing.assert_array_equal(task.centers[80:160], changed_task.centers[80:160])
    np.testing.assert_array_equal(task.field[80:160], changed_task.field[80:160])
    assert np.isnan(task.centers[0]).all()
    assert np.isfinite(task.centers[2]).all()
    assert np.isnan(task.centers[20]).all()
    assert np.isfinite(task.centers[22]).all()
    assert task.topology_connected is True


def test_later_event_onset_is_independent_of_earlier_event_duration() -> None:
    shorter = _fixture()
    longer = _fixture()
    shorter.labels["publisher_fire"][2:20] = 0.0
    longer.labels["publisher_fire"][2:20] = 0.0
    shorter.labels["publisher_fire"][2:6] = 1.0
    longer.labels["publisher_fire"][2:8] = 1.0
    shorter.labels["publisher_fire"][10:18] = 1.0
    longer.labels["publisher_fire"][10:18] = 1.0

    shorter_task = build_seeded_spatial_task(shorter, _config())
    longer_task = build_seeded_spatial_task(longer, _config())

    np.testing.assert_array_equal(shorter_task.centers[10:18], longer_task.centers[10:18])
    np.testing.assert_array_equal(shorter_task.field[10:18], longer_task.field[10:18])


def test_spatial_task_rejects_cross_split_groups_and_invalid_splits() -> None:
    crossed = _fixture()
    crossed.metadata["groups_by_time"][80] = "group_3"
    with pytest.raises(ValueError, match="crosses train/val"):
        build_seeded_spatial_task(crossed, _config())

    duplicate = _fixture()
    duplicate.split.train = np.append(duplicate.split.train, duplicate.split.train[0])
    with pytest.raises(ValueError, match="duplicate"):
        build_seeded_spatial_task(duplicate, _config())


def test_oracle_gate_uses_exact_budget_and_never_reads_test() -> None:
    data = _fixture()
    result = run_spatial_oracle_gate(data, _config())
    poisoned = deepcopy(data)
    poisoned.labels["publisher_fire"][poisoned.split.test] = np.nan
    poisoned.x[poisoned.split.test] = np.nan
    repeated = run_spatial_oracle_gate(poisoned, _config())

    assert result == repeated
    assert result["held_out_test_consulted"] is False
    assert result["candidate_subset_count"] == 84
    assert len(result["train_static_subset"]) == 3
    assert all(len(row["subset"]) == 3 for row in result["validation_oracle_steps"])
    assert result["arms"]["dynamic_oracle"]["rmse"] <= result["arms"]["train_static"]["rmse"]
    assert result["positive_validation_groups"] == 4


def test_oracle_gate_applies_all_frozen_thresholds() -> None:
    config = _config()
    loose = run_spatial_oracle_gate(_fixture(), config)
    strict = run_spatial_oracle_gate(
        _fixture(),
        SpatialOracleConfig(
            **{
                **config.__dict__,
                "min_oracle_relative_rmse_gain": 1.0,
                "min_winning_validation_groups": 4,
                "min_within_group_subset_change_fraction": 1.0,
            }
        ),
    )

    assert loose["decision"]["passed"] is True
    assert strict["decision"] == {
        "passed": False,
        "action": "stop_without_seed_k_sigma_or_threshold_tuning",
    }


def _contract(tmp_path: Path) -> Path:
    source = tmp_path / "official" / "source"
    save_sensor_graph(_fixture(), source)
    path = ROOT / "configs/experiments/indoor_fire_spatial_oracle_gate_v1.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["source"]["processed"] = str(source)
    payload["source"]["fingerprint"] = processed_fingerprint(source)
    payload["outputs"]["report"] = "runs/fire_cv/_exploratory/gate.json"
    output = tmp_path / "contract.yaml"
    output.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return output


def test_frozen_contract_executes_atomically_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _contract(tmp_path)
    contract, provenance = load_spatial_oracle_contract(path)
    monkeypatch.chdir(tmp_path)
    plan = spatial_oracle_plan(contract, provenance)

    assert plan["held_out_test_consulted"] is False
    assert not Path(plan["output"]).exists()
    result = execute_spatial_oracle_gate(contract, provenance)
    assert result["result_sha256"] == canonical_sha256(
        {key: value for key, value in result.items() if key != "result_sha256"}
    )
    with pytest.raises(ValueError, match="overwrite"):
        execute_spatial_oracle_gate(contract, provenance)


def test_frozen_contract_rejects_test_or_source_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _contract(tmp_path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["source"]["held_out_test_consulted"] = True
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="test held out"):
        load_spatial_oracle_contract(path)

    path = _contract(tmp_path / "second")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["source"]["fingerprint"] = "0" * 64
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    contract, provenance = load_spatial_oracle_contract(path)
    monkeypatch.chdir(tmp_path / "second")
    with pytest.raises(ValueError, match="fingerprint changed"):
        spatial_oracle_plan(contract, provenance)


def test_plan_rejects_post_load_contract_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _contract(tmp_path)
    contract, provenance = load_spatial_oracle_contract(path)
    contract["gate"]["min_oracle_relative_rmse_gain"] = 1.0
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="changed after validation"):
        spatial_oracle_plan(contract, provenance)


@pytest.mark.parametrize(
    "replacement",
    [
        {"min_oracle_relative_rmse_gain": 1.0},
        {"event_label": "nonexistent"},
    ],
)
def test_plan_rejects_resolved_config_substitution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: dict[str, object],
) -> None:
    path = _contract(tmp_path)
    contract, provenance = load_spatial_oracle_contract(path)
    provenance["resolved_config"] = replace(
        provenance["resolved_config"], **replacement
    )
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="resolved config changed"):
        spatial_oracle_plan(contract, provenance)


def test_plan_rejects_output_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _contract(tmp_path / "escape")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["outputs"]["report"] = "runs/fire_cv/_exploratory/../official/gate.json"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    contract, provenance = load_spatial_oracle_contract(path)
    monkeypatch.chdir(tmp_path / "escape")
    with pytest.raises(ValueError, match="escapes"):
        spatial_oracle_plan(contract, provenance)


def test_contract_rejects_physical_provenance_and_section_shadow(tmp_path: Path) -> None:
    path = _contract(tmp_path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["synthetic_spatial_task"]["provenance"] = "registered_physical_geometry"
    payload["gate"]["provenance"] = (
        "real_event_timing_plus_seeded_geometry_field_and_graph_not_physical_geometry"
    )
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="synthetic_spatial_task.provenance"):
        load_spatial_oracle_contract(path)
