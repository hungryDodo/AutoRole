from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.data.types import SensorGraphData, SplitInfo, save_sensor_graph
from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.checkpoints import processed_fingerprint
from autorole.train.propagation_gate import (
    execute_propagation_gate,
    load_propagation_contract,
    propagation_gate_plan,
)


def _source(path: Path) -> None:
    rng = np.random.default_rng(19)
    values = rng.normal(size=180).astype(np.float32)
    data = SensorGraphData(
        x=values[:, None, None],
        mask=np.ones((180, 1, 1), dtype=np.float32),
        timestamps=np.arange(180),
        node_ids=["source"],
        channel_names=["pm"],
        labels={"event": (values > 0.5).astype(np.int64)},
        metadata={
            "dataset": "fixture",
            "groups_by_time": np.repeat(["train", "val", "test"], 60).tolist(),
            "coordinate_provenance": "absent",
            "graph_provenance": "none",
        },
        split=SplitInfo(
            train=np.arange(0, 60),
            val=np.arange(60, 120),
            test=np.arange(120, 180),
        ),
    )
    save_sensor_graph(data, path)


def _contract(tmp_path: Path) -> Path:
    source = tmp_path / "official" / "source"
    _source(source)
    payload = {
        "schema": "autorole.propagation-entry-gate",
        "schema_version": 1,
        "status": "frozen_exploratory",
        "claim_scope": (
            "joint_synthetic_propagation_and_communication_not_physical_geometry"
        ),
        "source": {
            "processed": str(source),
            "fingerprint": processed_fingerprint(source),
            "source_node": 0,
            "channels": [0],
            "held_out_test_consulted": False,
        },
        "virtual_views": {
            "num_nodes": 5,
            "max_lag": 4,
            "noise_std": 0.0,
            "gain_min": 1.0,
            "gain_max": 1.0,
            "lag_strategy": "graph_distance",
            "lag_per_hop": 1,
            "attenuation_per_hop": 1.0,
            "topology_kind": "line",
            "max_neighbors": 2,
            "coordinate_area_m": [4.0, 4.0],
            "seed": 71,
        },
        "gate": {
            "baseline": "previous_local_value",
            "candidate": (
                "previous_local_value_plus_previous_incoming_neighbor_mean"
            ),
            "fit_split": "train",
            "evaluation_split": "val",
            "min_train_samples": 16,
            "min_val_samples": 16,
            "min_rmse_reduction": 0.1,
            "min_improved_node_fraction": 0.8,
            "pass_rule": "every_declared_channel_passes",
            "on_pass": "allow_one_bounded_indoor_fire_ctde_seed",
            "on_failure": "stop_without_threshold_or_topology_tuning",
        },
        "outputs": {
            "processed": str(tmp_path / "data" / "_exploratory" / "virtual"),
            "report": str(tmp_path / "runs" / "_exploratory" / "gate.json"),
        },
    }
    path = tmp_path / "contract.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_plan_is_write_free_and_binds_source(tmp_path: Path) -> None:
    path = _contract(tmp_path)
    contract, provenance = load_propagation_contract(path)

    plan = propagation_gate_plan(contract, provenance)

    assert plan["held_out_test_consulted"] is False
    assert plan["source"]["fingerprint"] == contract["source"]["fingerprint"]
    assert plan["estimated_dense_x_mask_bytes"] == 180 * 5 * 1 * 8
    assert not Path(plan["outputs"]["processed"]).exists()
    assert not Path(plan["outputs"]["report"]).exists()


def test_execute_is_deterministic_validation_only_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    contract, provenance = load_propagation_contract(_contract(tmp_path))

    result = execute_propagation_gate(contract, provenance)

    assert result["held_out_test_consulted"] is False
    assert result["decision"] == {
        "passed": True,
        "action": "allow_one_bounded_indoor_fire_ctde_seed",
    }
    assert result["channel_reports"][0]["held_out_test_consulted"] is False
    assert result["channel_reports"][0]["improved_node_fraction"] >= 0.8
    assert result["result_sha256"] == canonical_sha256(
        {key: value for key, value in result.items() if key != "result_sha256"}
    )
    assert result["output_fingerprint"] == processed_fingerprint(
        contract["outputs"]["processed"]
    )
    with pytest.raises(ValueError, match="overwrite"):
        execute_propagation_gate(contract, provenance)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (("source", "held_out_test_consulted", True), "test held out"),
        (("gate", "fit_split", "val"), "fit on train"),
        (("gate", "min_train_samples", 2), "sample thresholds"),
        (("claim_scope", None, "physical_geometry"), "synthetic-topology"),
    ],
)
def test_contract_rejects_protocol_drift(
    tmp_path: Path, mutation: tuple[str, str | None, object], message: str
) -> None:
    path = _contract(tmp_path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    changed = deepcopy(payload)
    section, field, value = mutation
    if field is None:
        changed[section] = value
    else:
        changed[section][field] = value
    path.write_text(yaml.safe_dump(changed, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_propagation_contract(path)


def test_plan_rejects_changed_source_and_non_exploratory_output(tmp_path: Path) -> None:
    contract, provenance = load_propagation_contract(_contract(tmp_path))
    bad_fingerprint = deepcopy(contract)
    bad_fingerprint["source"]["fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint changed"):
        propagation_gate_plan(bad_fingerprint, provenance)

    bad_output = deepcopy(contract)
    bad_output["outputs"]["report"] = str(tmp_path / "official" / "gate.json")
    with pytest.raises(ValueError, match="_exploratory"):
        propagation_gate_plan(bad_output, provenance)
