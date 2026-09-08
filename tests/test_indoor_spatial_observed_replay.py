"""Observed-only, next-step AR2 residual replay checks."""
from __future__ import annotations

import numpy as np

from autorole.data.indoor_spatial_schedule_controls import pair_design_schedule
from autorole.data.indoor_spatial_temporal_state import replay_temporal_state


def _parameters(nodes: int = 13):
    rng = np.random.default_rng(812)
    values = rng.normal(size=(105, nodes))
    coefficients = np.array([.31, -.12])
    factor = rng.normal(size=(nodes, nodes))
    process = factor @ factor.T / (8.0 * nodes) + np.eye(nodes) * .04
    initial = np.eye(3 * nodes) * .35
    measurement = np.linspace(.06, .11, nodes)
    return values, coefficients, process, initial, measurement


def _actions(policy: str) -> np.ndarray:
    trace = pair_design_schedule(105, policy=policy).actions
    return np.array([np.flatnonzero(row) for row in trace[1:]], dtype=int)


def test_pair_balanced_has_no_four_level_support_and_matches_fixed_exactly():
    values, coefficients, process, initial, measurement = _parameters()
    actions = _actions("pair_balanced_13")
    fixed = replay_temporal_state(values, actions, coefficients, process, initial, measurement)
    observed = replay_temporal_state(values, actions, coefficients, process, initial, measurement,
                                     adaptation="observed_residual", retain_q_history=True)
    for key in ("base", "report_mask", "preassim_innovations", "final_state", "final_covariance"):
        np.testing.assert_array_equal(observed[key], fixed[key])
    np.testing.assert_array_equal(observed["q_history"], np.broadcast_to(process, observed["q_history"].shape))
    assert observed["work"]["observed_residual_support_nodes"] == 0
    assert observed["work"]["observed_residual_q_updates"] == 0
    gated = replay_temporal_state(values, actions, coefficients, process, initial, measurement,
                                  adaptation="support_gated_full", retain_q_history=True)
    for key in ("base", "report_mask", "preassim_innovations", "final_state", "final_covariance"):
        np.testing.assert_array_equal(gated[key], fixed[key])
    np.testing.assert_array_equal(gated["q_history"], np.broadcast_to(process, gated["q_history"].shape))
    assert gated["work"]["observed_residual_q_updates"] == 0


def test_burst_reports_supply_support_and_observed_moment_is_the_direct_oracle():
    values, coefficients, process, initial, measurement = _parameters()
    actions = _actions("pair_burst4_13")
    result = replay_temporal_state(values, actions, coefficients, process, initial, measurement,
                                   adaptation="observed_residual", gamma=.3, retain_q_history=True)
    assert result["work"]["observed_residual_support_nodes"] > 0
    assert result["work"]["observed_residual_q_updates"] > 0
    # The first supported burst receipt is at source-time 3.  Its Q uses only
    # the four received levels and the old (initial) Q.
    supported = actions[0]
    residual = (values[3, supported] - (1.0 + coefficients[0]) * values[2, supported]
                + (coefficients[0] - coefficients[1]) * values[1, supported]
                + coefficients[1] * values[0, supported])
    # Independent block-conditioning formula, rather than the implementation
    # helper: the reported residual fixes only the selected coordinates.
    cross = process[:, supported]
    block = process[np.ix_(supported, supported)]
    mean = cross @ np.linalg.solve(block, residual)
    oracle = process - cross @ np.linalg.solve(block, process[supported]) + np.outer(mean, mean)
    np.testing.assert_allclose(result["q_history"][2], .7 * process + .3 * oracle, atol=1e-12, rtol=1e-12)
    direct = replay_temporal_state(values[:4], actions[:3], coefficients, process, initial, measurement,
                                   adaptation="observed_residual", gamma=1., retain_q_history=True)
    np.testing.assert_allclose(direct["q_history"][2], oracle, atol=1e-12, rtol=1e-12)
    assert result["adaptation"]["statistic_scope"] == "observed_only_not_latent_process_noise"
    assert result["work"]["driving_covariance_sandwich_multiplications"] == result["work"]["observed_residual_q_updates"] + 1


def test_hidden_and_future_cells_cannot_change_observed_residual_replay_prefix_or_q():
    values, coefficients, process, initial, measurement = _parameters()
    actions = _actions("pair_burst4_13")
    received = np.zeros_like(values, dtype=bool)
    received[0] = True
    received[np.arange(1, len(values))[:, None], actions] = True
    hidden = values.copy()
    hidden[~received] = np.nan
    changed = hidden.copy()
    changed[12:] = 1000.0
    dense = replay_temporal_state(values, actions, coefficients, process, initial, measurement,
                                  adaptation="observed_residual", gamma=.4, retain_q_history=True)
    first = replay_temporal_state(hidden, actions, coefficients, process, initial, measurement,
                                  adaptation="observed_residual", gamma=.4, retain_q_history=True)
    second = replay_temporal_state(changed, actions, coefficients, process, initial, measurement,
                                   adaptation="observed_residual", gamma=.4, retain_q_history=True)
    np.testing.assert_array_equal(first["base"][:11], second["base"][:11])
    np.testing.assert_array_equal(first["q_history"][:11], second["q_history"][:11])
    np.testing.assert_array_equal(dense["base"], first["base"])
    np.testing.assert_array_equal(dense["q_history"], first["q_history"])


def test_current_receipt_uses_old_q_and_gamma_zero_is_fixed():
    values, coefficients, process, initial, measurement = _parameters()
    actions = _actions("pair_burst4_13")
    fixed_prefix = replay_temporal_state(values[:4], actions[:3], coefficients, process, initial, measurement)
    adaptive_prefix = replay_temporal_state(values[:4], actions[:3], coefficients, process, initial, measurement,
                                            adaptation="observed_residual", gamma=1.)
    np.testing.assert_array_equal(adaptive_prefix["base"], fixed_prefix["base"])
    np.testing.assert_array_equal(adaptive_prefix["final_state"], fixed_prefix["final_state"])
    zero = replay_temporal_state(values, actions, coefficients, process, initial, measurement,
                                 adaptation="observed_residual", gamma=0., retain_q_history=True)
    fixed = replay_temporal_state(values, actions, coefficients, process, initial, measurement)
    np.testing.assert_array_equal(zero["base"], fixed["base"])
    np.testing.assert_array_equal(zero["final_state"], fixed["final_state"])
    np.testing.assert_array_equal(zero["q_history"], np.broadcast_to(process, zero["q_history"].shape))
    assert zero["work"]["observed_residual_q_updates"] == 0


def test_support_gated_full_matches_observed_clock_and_uses_processfree_joint_oracle():
    values, coefficients, process, initial, measurement = _parameters()
    actions = _actions("pair_burst4_13")
    observed = replay_temporal_state(values, actions, coefficients, process, initial, measurement,
                                     adaptation="observed_residual", gamma=.3, retain_q_history=True)
    gated = replay_temporal_state(values, actions, coefficients, process, initial, measurement,
                                  adaptation="support_gated_full", gamma=.3, retain_q_history=True)
    for key in ("observed_residual_support_nodes", "observed_residual_support_steps",
                "observed_residual_conditional_moment_evaluations", "observed_residual_q_updates"):
        assert gated["work"][key] == observed["work"][key]
    assert gated["work"]["observed_residual_q_updates"] > 0
    assert gated["work"]["observed_residual_q_updates"] == gated["work"]["observed_residual_conditional_moment_evaluations"]
    # The first support is source-time 3.  Neither mode has updated Q before
    # it, so all received-filter trajectories through source-time 2 coincide.
    np.testing.assert_array_equal(gated["base"][:2], observed["base"][:2])
    np.testing.assert_array_equal(gated["q_history"][:2], observed["q_history"][:2])

    nodes = len(process)
    eye, zeros = np.eye(nodes), np.zeros((nodes, nodes))
    transition = np.block([[eye, coefficients[0] * eye, coefficients[1] * eye],
                           [zeros, coefficients[0] * eye, coefficients[1] * eye], [zeros, eye, zeros]])
    driving = np.vstack((eye, eye, zeros))
    state, covariance = np.r_[values[0], np.zeros(2 * nodes)], initial.copy()
    for step in range(2):
        state = transition @ state
        covariance = transition @ covariance @ transition.T + driving @ process @ driving.T
        reporters = actions[step]
        innovation = values[step + 1, reporters] - state[reporters]
        gain = np.linalg.solve(covariance[np.ix_(reporters, reporters)] + np.diag(measurement[reporters]),
                               covariance[:, reporters].T).T
        state = state + gain @ innovation
        h = np.zeros((len(reporters), 3 * nodes)); h[np.arange(len(reporters)), reporters] = 1.
        residual_map = np.eye(3 * nodes) - gain @ h
        covariance = residual_map @ covariance @ residual_map.T + gain @ np.diag(measurement[reporters]) @ gain.T
        covariance = (covariance + covariance.T) * .5
    prior = transition @ covariance @ transition.T
    supported = actions[2]
    predicted = transition @ state
    innovation = values[3, supported] - predicted[supported]
    cross = process[:, supported]
    innovation_covariance = (prior[:nodes, :nodes] + process)[np.ix_(supported, supported)] + np.diag(measurement[supported])
    gain = cross @ np.linalg.solve(innovation_covariance, np.eye(len(supported)))
    oracle = process - gain @ cross.T + np.outer(gain @ innovation, gain @ innovation)
    assert np.any(prior[:nodes, :nodes])
    np.testing.assert_allclose(gated["q_history"][2], .7 * process + .3 * oracle, atol=1e-12, rtol=1e-12)
