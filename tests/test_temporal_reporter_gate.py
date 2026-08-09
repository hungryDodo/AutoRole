from __future__ import annotations

from copy import deepcopy
from itertools import combinations

import numpy as np

from autorole.data.types import SensorGraphData, SplitInfo
from autorole.train.temporal_reporter_gate import (
    TemporalReporterGateConfig,
    describe_temporal_reporter_gate,
    run_temporal_reporter_gate,
)
from autorole.train.temporal_reporter_model import (
    fit_shared_masked_ridge,
    lag_values,
    layout,
)


def _fixture() -> SensorGraphData:
    rng = np.random.default_rng(17)
    values = np.zeros((540, 1, 3), dtype=np.float32)
    values[:8, 0] = rng.normal(size=(8, 3))
    for index in range(8, len(values)):
        lag = 2 if (index // 12) % 2 == 0 else 5
        values[index, 0] = 0.92 * values[index - lag, 0] + rng.normal(
            scale=0.03, size=3
        )
    mask = np.ones_like(values)
    mask[40:44, 0, 1] = 0.0
    mask[364:368, 0, 2] = 0.0
    event = np.zeros((len(values), 1), dtype=np.float32)
    event[300:420] = 1.0
    return SensorGraphData(
        x=values,
        mask=mask,
        timestamps=np.arange(len(values), dtype=np.float64),
        node_ids=["source"],
        channel_names=["a", "b", "c"],
        labels={"event": event},
        metadata={
            "sequence_reset_indices": [0, 100, 200, 500],
            "label_provenance": "uci_dataset_791_published_company_failure_report_intervals",
        },
        split=SplitInfo(
            train=np.arange(0, 200, dtype=np.int64),
            val=np.arange(200, 500, dtype=np.int64),
            test=np.arange(500, 540, dtype=np.int64),
        ),
    )


def _config() -> TemporalReporterGateConfig:
    return TemporalReporterGateConfig(
        local_lag=1,
        reporter_lags=(2, 3, 4, 5),
        reporter_count=2,
        fit_segment_count=1,
        fit_windows=2,
        rank_windows=2,
        validation_windows_per_phase=2,
        selection_window_steps=8,
        ridge=1e-4,
        static_relative_gain_min=0.0,
        oracle_relative_gain_min=0.0,
        oracle_phase_relative_gain_min=0.0,
        oracle_phase_wins_min=1,
        schedule_change_fraction_min=0.0,
    )


def test_temporal_reporter_gate_is_split_safe_budget_matched_and_repeatable() -> None:
    data = _fixture()
    cfg = _config()
    first = run_temporal_reporter_gate(data, cfg)
    repeated = run_temporal_reporter_gate(data, cfg)

    assert first == repeated
    assert first["test_consulted"] is False
    assert first["reporter_count"] == 2
    assert len(first["validation_phases"]) == 4
    assert all(
        len(row["train_static_reporters"]) == 2
        and len(row["target_oracle_reporters"]) == 2
        for row in first["windows"]
    )
    assert all(row["source_stop"] <= 500 for row in first["windows"])


def test_temporal_reporter_gate_never_reads_test_values() -> None:
    original = _fixture()
    changed = deepcopy(original)
    changed.x[changed.split.test] = 1e9
    changed.mask[changed.split.test] = 0.0
    changed.labels["event"][changed.split.test] = np.nan

    assert run_temporal_reporter_gate(original, _config()) == run_temporal_reporter_gate(
        changed, _config()
    )


def test_temporal_reporter_gate_blocks_do_not_cross_declared_resets() -> None:
    description = describe_temporal_reporter_gate(_fixture(), _config())

    assert description["fit_target_count"] == 16
    assert description["rank_target_count"] == 16
    assert description["validation_phase_windows"] == {
        "normal": [[284, 292], [292, 300]],
        "onset": [[300, 308], [308, 316]],
        "interior": [[348, 356], [356, 364]],
        "recovery": [[420, 428], [428, 436]],
    }
    assert description["maximum_lag"] == 5


def test_temporal_reporter_gate_rejects_invalid_budget() -> None:
    bad = TemporalReporterGateConfig(reporter_lags=(2,), reporter_count=2)

    try:
        describe_temporal_reporter_gate(_fixture(), bad)
    except ValueError as error:
        assert "at least two reporter" in str(error)
    else:
        raise AssertionError("invalid reporter/outage budget was accepted")


def test_shared_masked_ridge_matches_explicit_uniform_subset_fit() -> None:
    data = _fixture()
    indices = np.arange(12, 48, dtype=np.int64)
    reporter_lags = (2, 3, 4, 5)
    reporter_count = 2
    ridge = 1e-4
    analytic = fit_shared_masked_ridge(
        data,
        indices,
        local_lag=1,
        reporter_lags=reporter_lags,
        reporter_count=reporter_count,
        ridge=ridge,
    )
    channels = data.x.shape[2]
    local_slice, reporter_slices, active_indices, width = layout(
        channels, len(reporter_lags)
    )
    local = lag_values(data, indices, 1)
    reporters = [lag_values(data, indices, lag) for lag in reporter_lags]
    target = np.asarray(data.x[indices, 0], dtype=np.float64)
    target_valid = np.asarray(data.mask[indices, 0] > 0)
    designs = []
    targets = []
    valid_rows = []
    for selected in combinations(range(len(reporter_lags)), reporter_count):
        design = np.zeros((len(indices), width), dtype=np.float64)
        design[:, 0] = 1.0
        design[:, local_slice] = local
        for reporter in selected:
            design[:, reporter_slices[reporter]] = reporters[reporter]
            design[:, active_indices[reporter]] = 1.0
        designs.append(design)
        targets.append(target)
        valid_rows.append(target_valid)
    design = np.concatenate(designs)
    repeated_target = np.concatenate(targets)
    repeated_valid = np.concatenate(valid_rows)
    explicit = np.zeros_like(analytic)
    penalty = np.eye(width) * ridge
    penalty[0, 0] = 0.0
    subset_count = len(tuple(combinations(range(len(reporter_lags)), reporter_count)))
    for channel in range(channels):
        selected = repeated_valid[:, channel]
        explicit[:, channel] = np.linalg.solve(
            (design[selected].T @ design[selected]) / subset_count + penalty,
            (design[selected].T @ repeated_target[selected, channel]) / subset_count,
        )
    np.testing.assert_allclose(analytic, explicit, rtol=1e-9, atol=1e-9)
