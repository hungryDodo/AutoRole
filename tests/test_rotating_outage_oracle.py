from __future__ import annotations

import numpy as np

from autorole.data.types import SensorGraphData, SplitInfo
from autorole.train.rotating_outage_oracle import (
    RotatingOutageOracleConfig,
    _incoming,
    _node_means,
    _window,
    run_rotating_outage_oracle,
)


def _fixture() -> SensorGraphData:
    steps, nodes = 96, 6
    time = np.arange(steps, dtype=np.float32)
    x = np.stack([time + 10.0 * node for node in range(nodes)], axis=1)[..., None]
    edges = []
    for node in range(nodes):
        for other in range(nodes):
            if node != other:
                edges.append((node, other))
    return SensorGraphData(
        x=x,
        mask=np.ones_like(x),
        timestamps=np.arange(steps),
        node_ids=[str(node) for node in range(nodes)],
        channel_names=["signal"],
        edge_index=np.asarray(edges, dtype=np.int64).T,
        split=SplitInfo(
            train=np.arange(0, 48, dtype=np.int64),
            val=np.arange(48, 80, dtype=np.int64),
            test=np.arange(80, 96, dtype=np.int64),
        ),
    )


def test_rotating_outage_oracle_is_split_safe_and_budget_matched() -> None:
    cfg = RotatingOutageOracleConfig(
        channel=0,
        horizon=4,
        outage_fraction=0.34,
        reporter_count=2,
        seed=71,
        train_windows=6,
        validation_blocks=2,
        validation_windows_per_block=3,
    )

    result = run_rotating_outage_oracle(_fixture(), cfg)

    assert result["split"] == "val"
    assert result["held_out_test_consulted"] is False
    assert len(result["train_static_priority"]) == 6
    assert result["validation_windows"] == 6
    assert all(len(row["oracle_reporters"]) == 2 for row in result["windows"])
    assert all(len(row["train_static_reporters"]) == 2 for row in result["windows"])
    assert all(
        set(row["oracle_reporters"]).isdisjoint(row["outage_nodes"])
        and set(row["train_static_reporters"]).isdisjoint(row["outage_nodes"])
        for row in result["windows"]
    )
    assert [sum(row["block"] == block for row in result["windows"]) for block in range(2)] == [3, 3]
    assert all(row["source_stop"] <= 80 for row in result["windows"])
    assert result["arms"]["exact_dynamic_oracle"]["rmse"] <= result["arms"]["train_static"]["rmse"]


def test_rotating_outage_oracle_is_deterministic() -> None:
    cfg = RotatingOutageOracleConfig(
        channel=0,
        horizon=4,
        outage_fraction=0.34,
        reporter_count=2,
        seed=71,
        train_windows=4,
        validation_blocks=2,
        validation_windows_per_block=2,
    )

    assert run_rotating_outage_oracle(_fixture(), cfg) == run_rotating_outage_oracle(
        _fixture(), cfg
    )


def test_outage_fallback_uses_only_pre_window_history() -> None:
    data = _fixture()
    cfg = RotatingOutageOracleConfig(
        channel=0,
        horizon=4,
        outage_fraction=0.34,
        reporter_count=2,
        train_windows=2,
        validation_blocks=2,
        validation_windows_per_block=2,
    )
    window = _window(
        data,
        cfg,
        _incoming(data),
        _node_means(data, 0),
        split="val",
        start=52,
        ordinal=0,
        block=0,
    )

    expected = data.x[51, list(window.outage_nodes), 0]
    np.testing.assert_array_equal(window.fallback, np.broadcast_to(expected, window.target.shape))
