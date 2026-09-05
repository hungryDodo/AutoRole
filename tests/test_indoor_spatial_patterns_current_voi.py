from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from autorole.data.indoor_spatial_patterns_active_roles import (
    ActiveRoleSpec,
    fit_active_role_model,
)
from autorole.data.indoor_spatial_patterns_current_voi import (
    ACTION_POLICIES,
    build_current_voi_trace,
    compare_current_voi,
    decode_current_voi_trace,
    exact_covariance_nodes,
    fit_causal_age_risk,
)
from autorole.data.indoor_spatial_patterns_reporting import fit_field_model


def _inputs():
    step = np.arange(420, dtype=np.float64)[:, None]
    node = np.arange(13, dtype=np.float64)[None, :]
    common = 0.8 * np.sin(step / 19.0) + 0.25 * np.cos(step / 7.0)
    local = 0.08 * np.sin(step / (5.0 + node / 7.0) + node)
    drift = step * (node - 6.0) * 2.0e-5
    values = 21.0 + node * 0.03 + common + local + drift
    field = fit_field_model(values[:180])
    spec = ActiveRoleSpec(13, 8, 12)
    model = fit_active_role_model(values[:180], field, spec)
    risk = fit_causal_age_risk(values[180:300], field, maximum_age=24)
    return values[300:], model, spec, risk


def test_age_risk_is_fit_only_finite_and_monotone() -> None:
    values, model, _, risk = _inputs()
    assert risk.node_count == 13
    assert risk.maximum_age == 24
    assert np.all(np.diff(risk.expected_squared_error, axis=1) >= 0)
    changed = values.copy()
    changed[:] = 1.0e6
    assert risk.expected_squared_error.max() < 10.0


def test_exact_covariance_selector_matches_exhaustive_objective() -> None:
    _, model, spec, _ = _inputs()
    candidates = np.arange(spec.active_count, dtype=np.int64)
    chosen = exact_covariance_nodes(
        model.field.initial_covariance,
        model.field.measurement_variance,
        candidates,
        3,
    )

    def objective(nodes):
        nodes = np.asarray(nodes, dtype=np.int64)
        covariance = model.field.initial_covariance
        innovation = covariance[np.ix_(nodes, nodes)] + np.diag(
            model.field.measurement_variance[nodes]
        )
        gain = np.linalg.solve(innovation, covariance[nodes, :]).T
        return float(np.trace(covariance - gain @ covariance[nodes, :]))

    best = min(combinations(candidates.tolist(), 3), key=lambda row: (objective(row), row))
    assert tuple(chosen) == best


@pytest.mark.parametrize("policy", ACTION_POLICIES)
def test_every_policy_is_deterministic_and_uses_exact_report_cycle(policy: str) -> None:
    values, model, spec, risk = _inputs()
    kwargs = {"age_risk": risk} if policy == "causal_age_risk" else {}
    first = build_current_voi_trace(values, model, spec, policy=policy, **kwargs)
    second = build_current_voi_trace(values, model, spec, policy=policy, **kwargs)
    np.testing.assert_array_equal(first.actions, second.actions)
    assert first.trace_sha256 == second.trace_sha256
    assert all(
        int(first.actions[step].sum()) == spec.reports_at(step)
        for step in range(1, len(values))
    )
    assert np.all(first.active[1:].sum(axis=1) == spec.active_count)


@pytest.mark.parametrize("policy", ("current_timer4", "lagged_timer4", "shuffled_weight_timer4"))
def test_local_priority_reads_only_active_current_values(policy: str) -> None:
    values, model, spec, _ = _inputs()
    trace = build_current_voi_trace(values, model, spec, policy=policy)
    poisoned = values.copy()
    poisoned[1:][~trace.active[1:]] = np.nan
    repeated = build_current_voi_trace(poisoned, model, spec, policy=policy)
    np.testing.assert_array_equal(repeated.actions, trace.actions)


@pytest.mark.parametrize("policy", ("exact_covariance", "causal_age_risk", "periodic", "oldest"))
def test_scheduled_policies_read_only_selected_current_values(policy: str) -> None:
    values, model, spec, risk = _inputs()
    kwargs = {"age_risk": risk} if policy == "causal_age_risk" else {}
    trace = build_current_voi_trace(values, model, spec, policy=policy, **kwargs)
    poisoned = values.copy()
    poisoned[1:][~trace.actions[1:]] = np.nan
    repeated = build_current_voi_trace(poisoned, model, spec, policy=policy, **kwargs)
    np.testing.assert_array_equal(repeated.actions, trace.actions)


def test_lagged_policy_cannot_use_same_step_current_value() -> None:
    values, model, spec, _ = _inputs()
    trace = build_current_voi_trace(values, model, spec, policy="lagged_timer4")
    step = next(
        row
        for row in range(2, len(values) - 1)
        if np.any(trace.active[row] & ~trace.actions[row])
        and np.array_equal(trace.active[row], trace.active[row + 1])
    )
    changed_next = False
    for node in np.flatnonzero(trace.active[step]):
        changed = values.copy()
        changed[step, node] += 50.0
        repeated = build_current_voi_trace(changed, model, spec, policy="lagged_timer4")
        np.testing.assert_array_equal(
            repeated.actions[: step + 1], trace.actions[: step + 1]
        )
        changed_next |= not np.array_equal(
            repeated.actions[step + 1], trace.actions[step + 1]
        )
    assert changed_next


def test_full_and_diagonal_decoders_share_actions_but_not_updates() -> None:
    values, model, spec, _ = _inputs()
    trace = build_current_voi_trace(values, model, spec, policy="current_timer4")
    full = decode_current_voi_trace(values, model, spec, trace, decoder="full", block_steps=24)
    diagonal = decode_current_voi_trace(
        values, model, spec, trace, decoder="diagonal", block_steps=24
    )
    selected = trace.actions[1:]
    assert np.all(full.post_squared_error[selected] == 0)
    assert np.any(full.pre_squared_error[selected] > 0)
    assert not np.allclose(full.post_squared_error, diagonal.post_squared_error)
    assert full.summary["trace_sha256"] == diagonal.summary["trace_sha256"]


def test_comparison_has_fixed_denominators_and_complete_decomposition() -> None:
    values, model, spec, _ = _inputs()
    current_trace = build_current_voi_trace(values, model, spec, policy="current_timer4")
    lagged_trace = build_current_voi_trace(values, model, spec, policy="lagged_timer4")
    current = decode_current_voi_trace(
        values, model, spec, current_trace, decoder="full", block_steps=12
    )
    lagged = decode_current_voi_trace(
        values, model, spec, lagged_trace, decoder="full", block_steps=12
    )
    result = compare_current_voi(current, lagged, current_trace, lagged_trace)
    assert result["day_blocks"] == 10
    assert result["node_count"] == 13
    assert sum(row["n"] for row in result["decomposition"].values()) == 119 * 13
    assert current.summary["pre_n"] == lagged.summary["pre_n"] == 119 * 13


def test_trace_digest_rejects_action_tampering() -> None:
    values, model, spec, _ = _inputs()
    trace = build_current_voi_trace(values, model, spec, policy="periodic")
    actions = trace.actions.copy()
    actions[1, 0] = ~actions[1, 0]
    with pytest.raises(ValueError, match="trace"):
        replace(trace, actions=actions)
