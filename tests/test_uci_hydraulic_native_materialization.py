from __future__ import annotations

import json

import numpy as np
import pytest

from autorole.data.types import SensorGraphData, SplitInfo, save_sensor_graph
from autorole.data.uci_hydraulic import PRESSURE_SENSORS
from autorole.data.uci_hydraulic_native_materialization import (
    EXPECTED_CYCLES,
    STEPS_PER_CYCLE,
    audit_native_split,
    validate_materialized_child,
)


def _fixture_data() -> SensorGraphData:
    split_specs = (("train", 1_705, 135), ("val", 236, 29), ("test", 264, 30))
    groups_by_cycle: list[int] = []
    split_cycles: dict[str, list[int]] = {}
    group = 0
    cycle = 0
    for name, cycle_count, group_count in split_specs:
        quotient, remainder = divmod(cycle_count, group_count)
        member_cycles: list[int] = []
        for offset in range(group_count):
            width = quotient + int(offset < remainder)
            groups_by_cycle.extend([group] * width)
            member_cycles.extend(range(cycle, cycle + width))
            group += 1
            cycle += width
        split_cycles[name] = member_cycles
    assert cycle == EXPECTED_CYCLES and group == 194
    rows = EXPECTED_CYCLES * STEPS_PER_CYCLE
    split = SplitInfo(
        **{
            name: np.concatenate(
                [np.arange(value * STEPS_PER_CYCLE, (value + 1) * STEPS_PER_CYCLE) for value in cycles]
            ).astype(np.int64)
            for name, cycles in split_cycles.items()
        }
    )
    shape = (rows, len(PRESSURE_SENSORS), 1)
    return SensorGraphData(
        x=np.zeros(shape, dtype=np.float32),
        mask=np.ones(shape, dtype=np.float32),
        timestamps=np.arange(rows, dtype=np.int64),
        node_ids=list(PRESSURE_SENSORS),
        channel_names=["pressure_bar"],
        labels={"pump_leakage": np.zeros(rows, dtype=np.int64)},
        metadata={
            "groups_by_time": np.repeat(groups_by_cycle, STEPS_PER_CYCLE).tolist(),
            "sequence_reset_indices": list(range(0, rows, STEPS_PER_CYCLE)),
            "split_strategy": "binary_stratified_complete_groups",
        },
        split=split,
    )


def test_native_split_audit_keeps_cycles_and_groups_disjoint() -> None:
    audit = audit_native_split(_fixture_data())
    assert audit["split_group_counts"] == {"train": 135, "val": 29, "test": 30}
    assert audit["split_cycle_counts"] == {"train": 1_705, "val": 236, "test": 264}
    assert audit["test_policy"] == "identity_materialized_but_model_outputs_not_scored"


def test_materialized_child_requires_sealed_train_only_q7_normalization(tmp_path) -> None:
    data = _fixture_data()
    data.fit_normalization(method="q7_robust_symmetric", percentile=99.9, q7_target=0.95)
    child = tmp_path / "child"
    save_sensor_graph(data, child)
    report = validate_materialized_child(child)
    assert len(report["normalization_transform_sha256"]) == 64

    metadata_path = child / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["normalization"]["contract"].pop("train_split_sha256")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="train split identity|prospectively sealed"):
        validate_materialized_child(child)
