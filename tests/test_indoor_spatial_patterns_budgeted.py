from __future__ import annotations

import numpy as np
import pytest

from autorole.data.indoor_spatial_patterns_budgeted import (
    build_budgeted_action_trace,
    decode_budgeted_action_trace,
    replay_credit_opportunities,
)
from autorole.data.indoor_spatial_patterns_reporting import fit_field_model


def _field(steps: int = 240) -> np.ndarray:
    time = np.arange(steps, dtype=np.float64)
    return np.stack(
        (
            20 + np.sin(time / 17),
            21 + 0.7 * np.sin(time / 19 + 0.3),
            22 + 0.4 * np.cos(time / 23),
        ),
        axis=1,
    )


def _model(values: np.ndarray):
    return fit_field_model(values[:120])


@pytest.mark.parametrize("capacity", [1, 2, 4])
def test_integer_credit_hard_bounds_every_node_and_prefix(capacity: int) -> None:
    values = _field()
    trace = build_budgeted_action_trace(
        values,
        _model(values),
        "model_innovation",
        threshold=0.0,
        capacity_reports=capacity,
    )
    for prefix in range(1, len(values)):
        reports = trace.trace.actions[1 : prefix + 1].sum(axis=0)
        assert np.all(reports <= prefix // 5)
    assert np.array_equal(
        trace.opportunity,
        replay_credit_opportunities(trace.trace.actions, capacity_reports=capacity),
    )


def test_saved_credit_permits_burst_but_budget_blocked_absence_is_not_silence() -> None:
    values = _field()
    values[30] += np.array((4.0, -4.0, 3.0))
    values[31] += np.array((-4.0, 4.0, -3.0))
    trace = build_budgeted_action_trace(
        values,
        _model(values),
        "model_innovation",
        threshold=5.0,
        capacity_reports=2,
    )
    assert np.all(trace.informative_silence == (trace.opportunity & ~trace.trace.actions))
    assert not np.any(trace.informative_silence & ~trace.opportunity)
    reports = np.flatnonzero(trace.trace.actions[:, 0])
    assert np.any(np.diff(reports) == 1)


def test_masked_censoring_equals_received_only_when_no_silence_is_informative() -> None:
    values = _field()
    model = _model(values)
    budgeted = build_budgeted_action_trace(
        values,
        model,
        "model_innovation",
        threshold=0.0,
        capacity_reports=1,
    )
    assert not np.any(budgeted.informative_silence)
    received = decode_budgeted_action_trace(
        values, model, budgeted, "full_received", block_steps=24
    )
    censored = decode_budgeted_action_trace(
        values, model, budgeted, "full_censored", block_steps=24
    )
    assert censored.summary["full_mse"] == pytest.approx(
        received.summary["full_mse"], abs=1e-15
    )


def test_future_values_cannot_change_budgeted_action_prefix() -> None:
    values = _field()
    model = _model(values)
    left = build_budgeted_action_trace(
        values,
        model,
        "model_innovation_heartbeat",
        threshold=0.8,
        capacity_reports=4,
        maximum_silence_steps=24,
    )
    poisoned = values.copy()
    poisoned[151:] += 1000
    right = build_budgeted_action_trace(
        poisoned,
        model,
        "model_innovation_heartbeat",
        threshold=0.8,
        capacity_reports=4,
        maximum_silence_steps=24,
    )
    assert np.array_equal(left.trace.actions[:151], right.trace.actions[:151])
    assert np.array_equal(left.opportunity[:151], right.opportunity[:151])


def test_credit_replay_rejects_an_unaffordable_report() -> None:
    actions = np.zeros((10, 3), dtype=np.bool_)
    actions[0] = True
    actions[1, 0] = True
    with pytest.raises(ValueError, match="unavailable report credit"):
        replay_credit_opportunities(actions, capacity_reports=1)
