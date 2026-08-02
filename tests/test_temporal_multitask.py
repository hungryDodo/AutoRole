from __future__ import annotations

import numpy as np
import pytest

from autorole.data.types import SensorGraphData, SplitInfo
from autorole.graph.topology import named_topology
from autorole.tasks.temporal_multitask import build_temporal_multitask


def _data() -> SensorGraphData:
    x = np.arange(28, dtype=np.float32).reshape(7, 2, 2)
    mask = np.ones_like(x)
    mask[1, 0, 1] = 0
    return SensorGraphData(
        x=x,
        mask=mask,
        timestamps=np.arange(7),
        node_ids=["a", "b"],
        channel_names=["x", "y"],
        labels={"event": np.asarray([0, 0, 1, 1, 0, 0, 0])},
        metadata={"sequence_reset_indices": [0, 3], "run_ids": ["a"] * 3 + ["b"] * 4},
        split=SplitInfo(
            train=np.asarray([0, 1, 2, 3, 4]),
            val=np.asarray([5]),
            test=np.asarray([6]),
        ),
    )


def test_multitask_targets_are_deterministic_and_do_not_cross_reset() -> None:
    topology = named_topology(2, "line", max_neighbors=1)
    first = build_temporal_multitask(
        _data(),
        topology=topology,
        topology_provenance="seeded_virtual:line",
        mask_ratio=0.25,
        seed=7,
    )
    repeated = build_temporal_multitask(
        _data(),
        topology=topology,
        topology_provenance="seeded_virtual:line",
        mask_ratio=0.25,
        seed=7,
    )

    np.testing.assert_array_equal(first.reconstruction_mask, repeated.reconstruction_mask)
    np.testing.assert_array_equal(first.source_indices, [0, 1, 2, 3, 4])
    assert first.forecast_mask[2].sum() == 0  # no forecast across the run/reset boundary
    assert first.forecast_mask[4].sum() == 0  # last available step in the second run
    np.testing.assert_array_equal(first.aggregation_target[:, 0], _data().x[:5, 1])
    assert first.provenance["topology_claim"] == "communication_task_only_not_physical_geometry"


def test_multitask_mask_hides_only_originally_observed_values() -> None:
    batch = build_temporal_multitask(
        _data(), mask_ratio=0.5, mask_mode="point", seed=13
    )

    assert np.all(batch.reconstruction_mask <= _data().mask[:5])
    assert np.all(batch.input[batch.reconstruction_mask > 0] == 0)
    assert np.all(batch.input_mask[batch.reconstruction_mask > 0] == 0)
    assert batch.event_target.shape == (5, 2)
    assert batch.aggregation_mask.sum() == 0


def test_virtual_aggregation_requires_explicit_provenance() -> None:
    topology = named_topology(2, "line", max_neighbors=1)

    try:
        build_temporal_multitask(_data(), topology=topology)
    except ValueError as error:
        assert "provenance" in str(error)
    else:
        raise AssertionError("missing topology provenance should fail")


def test_node_block_masks_only_selected_channel_for_whole_blocks() -> None:
    batch = build_temporal_multitask(
        _data(),
        mask_ratio=0.5,
        mask_mode="node_block",
        block_length=2,
        mask_channels=(0,),
        seed=23,
    )

    assert not batch.reconstruction_mask[..., 1].any()
    assert batch.reconstruction_mask[..., 0].any()
    for start in range(0, len(batch.source_indices), 2):
        block = batch.reconstruction_mask[start : start + 2, :, 0]
        assert np.count_nonzero(block.any(axis=0)) == 1
    assert batch.provenance["mask_channels"] == [0]

    with pytest.raises(ValueError, match="unique"):
        build_temporal_multitask(_data(), mask_channels=(0, 0))
