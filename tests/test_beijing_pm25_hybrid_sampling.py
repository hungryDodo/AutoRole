from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from autorole.data.beijing_pm25 import BeijingPM25Trace, STATIONS
from autorole.data.beijing_pm25_access import fit_shared_trigger
from autorole.data.beijing_pm25_active_access import AccessCondition
from autorole.data.beijing_pm25_hybrid_sampling import (
    SensingGraph,
    fit_hybrid_threshold,
    fit_residual_sensing_graph,
    freeze_hybrid_actions,
    run_hybrid_arm,
)
from autorole.data.beijing_pm25_loss import LossSpec
from autorole.data.beijing_pm25_state_space import ForecastModel


def _model() -> ForecastModel:
    weights = np.eye(12) * 0.72 + (np.ones((12, 12)) - np.eye(12)) * 0.018
    return ForecastModel(
        mean=np.ones(12) * 30.0,
        scale=np.ones(12) * 10.0,
        weights=weights,
        bias=np.zeros(12),
        diagonal_weights=np.ones(12) * 0.76,
        diagonal_bias=np.zeros(12),
        leverage=np.sum(weights**2, axis=1),
        process_covariance=np.eye(12) * 0.08 + 0.01,
        measurement_variance=np.ones(12) * 0.01,
        local_residual_variance=np.ones(12) * 0.12,
        fit_pairs=500,
    )


def _trace(hours: int = 180) -> BeijingPM25Trace:
    start = datetime(2020, 1, 1)
    time = np.arange(hours, dtype=float)[:, None]
    node = np.arange(12, dtype=float)[None, :]
    common = np.sin(time * 0.17) + 0.35 * np.cos(time * 0.043)
    groups = 0.18 * np.sin(time * 0.11 + (node % 3) * 0.2)
    values = common + groups + 0.03 * node
    observed = np.ones_like(values, dtype=bool)
    observed[74:77, 7] = False
    values[~observed] = np.nan
    values.setflags(write=False)
    observed.setflags(write=False)
    return BeijingPM25Trace(
        tuple(start + timedelta(hours=offset) for offset in range(hours)),
        STATIONS, values, observed, {"synthetic_fixture": True},
    )


def _trigger(trace: BeijingPM25Trace):
    return fit_shared_trigger(
        trace, trace.timestamps[0], trace.timestamps[45],
        trace.timestamps[45], trace.timestamps[90], ridge=0.01,
    )


def _graph() -> SensingGraph:
    correlations = tuple(
        tuple(1.0 if left == right else 0.5 / (1 + abs(left - right)) for right in range(12))
        for left in range(12)
    )
    neighborhoods = tuple(
        tuple(sorted({node, (node + 1) % 12, (node + 2) % 12, (node + 3) % 12,
                      (node + 4) % 12, (node + 5) % 12}))
        for node in range(12)
    )
    return SensingGraph(neighborhoods, (0, 4, 8), correlations, 100, "fixture-graph")


def test_fit_residual_graph_is_fit_bounded_and_not_a_radio_graph() -> None:
    trace, model = _trace(), _model()
    graph = fit_residual_sensing_graph(
        trace, model, trace.timestamps[0], trace.timestamps[90],
    )
    assert len(graph.neighborhoods) == 12
    assert {len(row) for row in graph.neighborhoods} == {6}
    assert len(graph.sentinels) == 3
    assert set().union(*(set(graph.neighborhoods[node]) for node in graph.sentinels)) == set(range(12))
    values = trace.values.copy()
    values[120:, :] = 1.0e9
    values.setflags(write=False)
    assert fit_residual_sensing_graph(
        replace(trace, values=values), model, trace.timestamps[0], trace.timestamps[90],
    ) == graph


def test_local_burst_current_value_changes_only_the_next_cut_roster() -> None:
    trace, trigger, graph = _trace(), _trigger(_trace()), _graph()
    start, stop = trace.timestamps[90], trace.timestamps[150]
    original = freeze_hybrid_actions(
        trace, trigger, graph, start, stop, policy="local_burst1", threshold_scale=0.4,
    )
    step = original.steps[5]
    inactive = sorted(set(range(12)) - set(step.active))
    assert inactive
    values = trace.values.copy()
    values[step.current_index, inactive] = 1.0e9
    values.setflags(write=False)
    poisoned = freeze_hybrid_actions(
        replace(trace, values=values), trigger, graph, start, stop,
        policy="local_burst1", threshold_scale=0.4,
    )
    assert poisoned.steps[5] == original.steps[5]
    assert poisoned.steps[6].active == original.steps[6].active
    active_node = original.steps[5].active[0]
    values = trace.values.copy()
    values[step.current_index, active_node] = 1.0e6
    values.setflags(write=False)
    changed = freeze_hybrid_actions(
        replace(trace, values=values), trigger, graph, start, stop,
        policy="local_burst1", threshold_scale=0.4,
    )
    assert changed.steps[5].active == original.steps[5].active
    assert active_node in changed.steps[6].active


def test_local_burst_has_periodic_floor_and_no_paid_coordination() -> None:
    trace, trigger = _trace(), _trigger(_trace())
    actions = freeze_hybrid_actions(
        trace, trigger, _graph(), trace.timestamps[90], trace.timestamps[150],
        policy="local_burst1", threshold_scale=0.4,
    )
    for position, step in enumerate(actions.steps[1:], start=1):
        periodic = {node for node in range(12) if (position + node) % 4 == 0}
        assert periodic <= set(step.active)
    assert actions.admission_eligible is True
    assert actions.wake_trigger_count == actions.wake_target_count == 0
    assert actions.wake_control_accounted is True


def test_sentinel_next_cut_and_same_cut_are_explicit_ineligible_ceilings() -> None:
    trace, trigger, graph = _trace(), _trigger(_trace()), _graph()
    args = (trace, trigger, graph, trace.timestamps[90], trace.timestamps[150])
    delayed = freeze_hybrid_actions(
        *args, policy="sentinel3_next1", threshold_scale=0.4,
    )
    same = freeze_hybrid_actions(
        *args, policy="sentinel3_samecut1", threshold_scale=0.4,
    )
    assert delayed.information_timing == "next_cut_unpaid_wake_control"
    assert same.information_timing == "same_cut_unpaid_wake_control"
    assert not delayed.admission_eligible and not same.admission_eligible
    assert delayed.wake_trigger_count > 0 and same.wake_target_count > 0


def test_hybrid_threshold_calibration_is_closed_loop_and_deterministic() -> None:
    trace, trigger, graph = _trace(), _trigger(_trace()), _graph()
    grid = (0.2, 0.4, 0.8)
    fit = fit_hybrid_threshold(
        trace, trigger, graph, trace.timestamps[45], trace.timestamps[90],
        policy="local_burst1", target_measurements=160, grid=grid,
    )
    rows = []
    for scale in grid:
        action = freeze_hybrid_actions(
            trace, trigger, graph, trace.timestamps[45], trace.timestamps[90],
            policy="local_burst1", threshold_scale=scale,
        )
        count = sum(len(step.measurements) for step in action.steps)
        rows.append((abs(count - 160), count > 160, scale, count))
    assert (fit.absolute_slack, fit.achieved_measurements > 160, fit.scale,
            fit.achieved_measurements) == min(rows)


def test_hybrid_run_preserves_transport_boundary_and_eligibility() -> None:
    trace, model, graph = _trace(), _model(), _graph()
    trigger = _trigger(trace)
    legal = freeze_hybrid_actions(
        trace, trigger, graph, trace.timestamps[90], trace.timestamps[150],
        policy="local_burst1", threshold_scale=0.4,
    )
    ceiling = freeze_hybrid_actions(
        trace, trigger, graph, trace.timestamps[90], trace.timestamps[150],
        policy="sentinel3_next1", threshold_scale=0.4,
    )
    condition = AccessCondition("dedicated", LossSpec(0.9, 1))
    legal_row, _ = run_hybrid_arm(
        trace, model, trigger, legal, condition,
        transport_seed=7, outcome_namespace="hybrid-test-v1",
    )
    ceiling_row, _ = run_hybrid_arm(
        trace, model, trigger, ceiling, condition,
        transport_seed=7, outcome_namespace="hybrid-test-v1",
    )
    assert legal_row["admission_eligible"] is True
    assert legal_row["wake_control_accounted"] is True
    assert ceiling_row["admission_eligible"] is False
    assert ceiling_row["wake_control_accounted"] is False
    assert legal_row["aggregate_iid_direct_star"] is True


def test_invalid_graph_and_policy_fail_closed() -> None:
    graph = _graph()
    with pytest.raises(ValueError, match="cover"):
        SensingGraph(graph.neighborhoods, (0, 1, 2), graph.correlations, 10, "bad")
    trace = _trace()
    with pytest.raises(ValueError, match="policy"):
        freeze_hybrid_actions(
            trace, _trigger(trace), graph, trace.timestamps[90], trace.timestamps[150],
            policy="magic", threshold_scale=1.0,
        )
