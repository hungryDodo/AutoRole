from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from autorole.data.indoor_spatial_patterns_context_transfer import ContextModel
from autorole.data.indoor_spatial_patterns_reporting import FieldModel
from autorole.data.uk_air_london_pm25_context import (
    build_event_trace,
    build_scheduled_trace,
    decode_trace,
)
from autorole.data.uk_air_london_pm25_context_fit import (
    calibrate_context_cutoff,
    calibrate_fixed_threshold,
    fit_context_model,
    fit_missing_field_model,
)


def _times(rows: int) -> tuple[datetime, ...]:
    start = datetime(2021, 1, 1, tzinfo=timezone.utc)
    return tuple(start + timedelta(hours=step) for step in range(rows))


def _field(nodes: int = 3) -> FieldModel:
    covariance = np.full((nodes, nodes), 0.25, dtype=np.float64)
    np.fill_diagonal(covariance, 1.0)
    return FieldModel(
        np.zeros(nodes),
        np.full(nodes, 0.8),
        covariance.copy(),
        covariance.copy(),
        np.full(nodes, 0.01),
    )


def _always_continue() -> ContextModel:
    return ContextModel(
        "portable_local_state",
        (30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0,) * 6,
        (1.0,) * 6,
        100,
        0.5,
        0.5,
        0.25,
        "a" * 64,
    )


def _correlated(rows: int = 800, nodes: int = 5) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260905)
    common = np.zeros(rows)
    noise = rng.normal(scale=0.7, size=rows)
    for step in range(1, rows):
        common[step] = 0.85 * common[step - 1] + noise[step]
    values = 12 + common[:, None] + rng.normal(scale=0.2, size=(rows, nodes))
    observed = np.ones(values.shape, dtype=np.bool_)
    observed[127:134, 2] = False
    if rows > 511:
        observed[511, 4] = False
    values[~observed] = np.nan
    return values, observed


def test_decoder_reuses_the_shared_field_update() -> None:
    from autorole.data import indoor_spatial_patterns_context_transfer as indoor
    from autorole.data import uk_air_london_pm25_context as uk_air

    assert uk_air._kalman_update is indoor._kalman_update


def test_missing_field_fit_uses_only_observed_consecutive_pairs() -> None:
    values, observed = _correlated()
    model = fit_missing_field_model(values[:500], observed[:500])
    assert model.node_count == 5
    assert np.all((0 <= model.alpha) & (model.alpha < 1))
    assert np.all(np.linalg.eigvalsh(model.process_covariance) > 0)
    poisoned = values[:500].copy()
    poisoned[~observed[:500]] = 1.0e12
    repeated = fit_missing_field_model(poisoned, observed[:500])
    assert np.array_equal(model.mean, repeated.mean)
    assert np.allclose(model.process_covariance, repeated.process_covariance)


def test_event_persistence_starts_only_at_the_next_cut() -> None:
    values = np.zeros((9, 3), dtype=np.float64)
    values[1:, 0] = 10
    observed = np.ones(values.shape, dtype=np.bool_)
    no_burst = build_event_trace(
        values, observed, _times(len(values)), _field(), 1,
        policy="periodic_event_no_burst",
    )
    fixed = build_event_trace(
        values, observed, _times(len(values)), _field(), 1,
        policy="fixed_burst1",
    )
    learned = build_event_trace(
        values, observed, _times(len(values)), _field(), 1,
        policy="portable_local_state", model=_always_continue(), cutoff=0.5,
    )
    assert np.array_equal(no_burst.sensing_requested[:2], fixed.sensing_requested[:2])
    assert np.array_equal(no_burst.sensing_requested[:2], learned.sensing_requested[:2])
    assert fixed.sensing_requested[2, 0] and learned.sensing_requested[2, 0]
    assert not no_burst.sensing_requested[2, 0]


def test_inactive_current_and_future_values_cannot_change_action_prefix() -> None:
    values = np.zeros((12, 3), dtype=np.float64)
    observed = np.ones(values.shape, dtype=np.bool_)
    changed = values.copy()
    changed[1, 1] = 1.0e9
    changed[8:, :] = -1.0e9
    left = build_event_trace(
        values, observed, _times(len(values)), _field(), 1, policy="fixed_burst1"
    )
    right = build_event_trace(
        changed, observed, _times(len(values)), _field(), 1, policy="fixed_burst1"
    )
    assert not left.sensing_requested[1, 1]
    assert np.array_equal(left.reports[:8], right.reports[:8])
    assert np.array_equal(left.sensing_requested[:8], right.sensing_requested[:8])


@pytest.mark.parametrize(
    "policy",
    ["scheduled_periodic1", "scheduled_oldest1", "scheduled_covariance1"],
)
def test_scheduled_controls_are_pre_current_one_node_schedules(policy: str) -> None:
    observed = np.ones((25, 5), dtype=np.bool_)
    trace = build_scheduled_trace(observed, _field(5), policy=policy)
    assert np.all(trace.sensing_requested[1:].sum(axis=1) == 1)
    assert np.array_equal(trace.sensing_requested, trace.reports)
    changed = observed.copy()
    changed[7, 4] = False
    if policy == "scheduled_periodic1":
        other = build_scheduled_trace(changed, _field(5), policy=policy)
        assert np.array_equal(trace.sensing_requested, other.sensing_requested)


def test_full_and_diagonal_decoders_share_actions_and_denominators() -> None:
    values, observed = _correlated(240, 5)
    field = fit_missing_field_model(values[:160], observed[:160])
    trace = build_scheduled_trace(observed[160:], field, policy="scheduled_periodic1")
    full = decode_trace(values[160:], observed[160:], field, trace, decoder="full")
    diagonal = decode_trace(
        values[160:], observed[160:], field, trace, decoder="diagonal"
    )
    assert full.summary["action_sha256"] == diagonal.summary["action_sha256"]
    assert full.summary["reports"] == diagonal.summary["reports"]
    assert full.summary["n"] == diagonal.summary["n"]
    assert full.summary["pre_mse"] != diagonal.summary["pre_mse"]


def test_fit_only_context_and_caps_are_deterministic() -> None:
    values, observed = _correlated()
    timestamps = _times(len(values))
    field = fit_missing_field_model(values[:500], observed[:500])
    threshold, rate = calibrate_fixed_threshold(
        values[:500], observed[:500], timestamps[:500], field, target_report_rate=0.2
    )
    model = fit_context_model(
        values[:500], observed[:500], timestamps[:500], field, threshold,
        group="portable_local_state", ridge=0.05,
    )
    calibration = calibrate_context_cutoff(
        values[:500], observed[:500], timestamps[:500], field, threshold, model,
        overall_cap=0.85, block_cap=0.95, block_steps=168, quantile_count=40,
    )
    assert rate <= 0.2 + 1.0e-9
    assert model.fit_examples >= 100
    assert model.fit_auc >= 0.5
    assert calibration.overall_fit_sensing_ratio <= 0.85
    assert calibration.maximum_block_sensing_ratio <= 0.95
