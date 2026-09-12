from __future__ import annotations

import inspect
import numpy as np
import pytest

from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_gaussian_calibration import kernel
from autorole.data.indoor_spatial_temporal_state import (
    fit_temporal_parameters,
    initial_temporal_covariance,
    replay_temporal_state,
)


def _inputs(nodes: int = 2, steps: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = np.arange((steps + 1) * nodes, dtype=float).reshape(steps + 1, nodes) / 10.0
    actions = np.tile(np.arange(nodes), (steps, 1))
    coefficients = np.array([0.3, -0.1])
    process = np.eye(nodes) * 0.2
    initial = np.eye(3 * nodes) * 0.4
    measurement = np.full(nodes, 0.3)
    return values, actions, coefficients, process, initial, measurement


def test_two_step_received_filter_matches_independent_batch_joint_gaussian_oracle() -> None:
    values, actions, coefficients, process, initial, measurement = _inputs(nodes=2, steps=2)
    actions = np.array([[0], [1]])
    result = replay_temporal_state(values, actions, coefficients, process, initial, measurement)
    state = np.r_[values[0], np.zeros(4)]
    identity, zeros = np.eye(2), np.zeros((2, 2))
    transition = np.block([[identity, coefficients[0] * identity, coefficients[1] * identity],
                           [zeros, coefficients[0] * identity, coefficients[1] * identity],
                           [zeros, identity, zeros]])
    driving = np.vstack((identity, identity, zeros))
    driving_covariance = driving @ process @ driving.T
    h0 = np.zeros((1, 6)); h0[0, 0] = 1.0
    h1 = np.zeros((1, 6)); h1[0, 1] = 1.0
    predicted_one = transition @ state
    covariance_one = transition @ initial @ transition.T + driving_covariance
    predicted_two = transition @ predicted_one
    covariance_two = transition @ covariance_one @ transition.T + driving_covariance
    observations = np.array([values[1, 0], values[2, 1]])
    observation_mean = np.array([(h0 @ predicted_one)[0], (h1 @ predicted_two)[0]])
    cross = np.column_stack((transition @ covariance_one @ h0.T, covariance_two @ h1.T))
    observation_covariance = np.array([
        [(h0 @ covariance_one @ h0.T)[0, 0] + measurement[0], (h0 @ covariance_one @ transition.T @ h1.T)[0, 0]],
        [(h1 @ transition @ covariance_one @ h0.T)[0, 0], (h1 @ covariance_two @ h1.T)[0, 0] + measurement[1]],
    ])
    batch_gain = np.linalg.solve(observation_covariance, cross.T).T
    expected_state = predicted_two + batch_gain @ (observations - observation_mean)
    expected_covariance = covariance_two - batch_gain @ observation_covariance @ batch_gain.T
    np.testing.assert_allclose(result["final_state"], expected_state)
    np.testing.assert_allclose(result["final_covariance"], expected_covariance, atol=1e-12)


def test_scalar_dense_oracle_and_zero_increment_marginal_match_recurrent_random_walk() -> None:
    values = np.array([[1.0], [1.2], [0.8], [1.1]])
    actions = np.ones((3, 1), dtype=int) * 0
    initial = np.diag([0.4, 0.0, 0.0])
    result = replay_temporal_state(values, actions, [0.0, 0.0], [[0.2]], initial, [0.3])
    mean, variance = values[0, 0], 0.4
    for observation in values[1:, 0]:
        predicted_variance = variance + 0.2
        gain = predicted_variance / (predicted_variance + 0.3)
        mean = mean + gain * (observation - mean)
        variance = (1.0 - gain) * predicted_variance
    assert result["final_state"][0] == pytest.approx(mean)
    assert result["final_covariance"][0, 0] == pytest.approx(variance)


def test_hidden_sentinels_and_future_perturbations_do_not_change_received_only_prefix() -> None:
    values, actions, coefficients, process, initial, measurement = _inputs(nodes=2, steps=4)
    actions = np.array([[0], [0], [0], [0]])
    hidden = values.copy()
    hidden[1:, 1] = np.nan
    base = replay_temporal_state(hidden, actions, coefficients, process, initial, measurement)
    dense_values = replay_temporal_state(values, actions, coefficients, process, initial, measurement)
    np.testing.assert_array_equal(base['base'], dense_values['base'])
    np.testing.assert_array_equal(base['final_state'], dense_values['final_state'])
    perturbed = hidden.copy()
    perturbed[3:, 0] += 1000.0
    prefix = replay_temporal_state(perturbed[:3], actions[:2], coefficients, process, initial, measurement)
    original_prefix = replay_temporal_state(hidden[:3], actions[:2], coefficients, process, initial, measurement)
    full_perturbed = replay_temporal_state(perturbed, actions, coefficients, process, initial, measurement)
    np.testing.assert_array_equal(full_perturbed['base'][:2], base['base'][:2])
    assert not np.array_equal(full_perturbed['base'][2:], base['base'][2:])
    np.testing.assert_allclose(prefix["final_state"], original_prefix["final_state"])
    np.testing.assert_allclose(base["base"][:, 0], hidden[1:, 0])


def test_report_output_is_exact_copy_while_unreported_nodes_are_posterior_reconstructions() -> None:
    values, actions, coefficients, process, initial, measurement = _inputs(nodes=2, steps=2)
    actions = np.array([[1], [1]])
    process = np.array([[0.2, 0.1], [0.1, 0.2]])
    result = replay_temporal_state(values, actions, coefficients, process, initial, measurement)
    np.testing.assert_array_equal(result["base"][:, 1], values[1:, 1])
    assert np.all(np.isfinite(result["base"][:, 0]))
    assert np.any(result["base"][:, 0] != 0.0)
    changed_values = values.copy()
    changed_values[1, 1] += 1.0
    changed = replay_temporal_state(changed_values, actions, coefficients, process, initial, measurement)
    assert changed["base"][0, 0] != result["base"][0, 0]
    assert result["final_state"][1] != values[-1, 1]
    assert np.all(result["preassim_innovations"][:, 0] == 0.0)


def test_zero_ar_partial_correlated_replay_matches_existing_fixed_rw_evaluator():
    from autorole.data.indoor_spatial_received_covariance import adaptive_received
    from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
    values = np.array([[1., 2.], [3., np.nan], [np.nan, 2.5], [-1., np.nan], [np.nan, 4.]])
    actions = np.array([[0], [1], [0], [1]])
    mask = np.zeros(values.shape, dtype=bool)
    mask[0] = True
    mask[np.arange(1, len(values)), actions[:, 0]] = True
    process = np.array([[.2, .1], [.1, .3]])
    level_initial = np.array([[.5, .12], [.12, .4]])
    initial = np.zeros((6, 6)); initial[:2, :2] = level_initial
    measurement = np.array([.2, .4])
    augmented = replay_temporal_state(values, actions, [0., 0.], process, initial, measurement)
    model = LinearFieldModel(np.zeros(2), np.eye(2), level_initial, process, measurement, True)
    existing = adaptive_received(values[:, :, None], [model], mask, mode='fixed', reporter_copy='output_only')
    np.testing.assert_allclose(augmented['base'], existing['base'][:, :, 0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(augmented['preassim_innovations'], existing['innovation'][:, :, 0], rtol=1e-12, atol=1e-12)


def test_no_reporter_rows_expose_posterior_predictions_for_every_node() -> None:
    values, _, coefficients, process, initial, measurement = _inputs(nodes=2, steps=3)
    result = replay_temporal_state(values, np.empty((3, 0), dtype=int), coefficients, process, initial, measurement)
    expected = result["transition"] @ np.r_[values[0], np.zeros(4)]
    np.testing.assert_allclose(result["base"][0], expected[:2])
    assert not result["report_mask"].any()


def test_fixed_receive_mask_all_true_preserves_legacy_results_and_only_adds_delivery_accounting() -> None:
    values, actions, coefficients, process, initial, measurement = _inputs(nodes=2, steps=3)
    legacy = replay_temporal_state(values, actions, coefficients, process, initial, measurement)
    masked = replay_temporal_state(
        values, actions, coefficients, process, initial, measurement,
        receive_mask=np.ones(actions.shape, dtype=bool),
    )
    for key in legacy:
        if key == "work":
            continue
        if isinstance(legacy[key], np.ndarray):
            np.testing.assert_array_equal(masked[key], legacy[key])
        else:
            assert masked[key] == legacy[key]
    assert {key: masked["work"][key] for key in legacy["work"]} == legacy["work"]
    assert masked["work"]["scheduled_reporters"] == actions.size
    assert masked["work"]["received_reporters"] == actions.size
    assert masked["work"]["received_reporters_per_step"] == [actions.shape[1]] * len(actions)


def test_fixed_receive_mask_all_false_matches_empty_actions_even_with_hidden_nan_values() -> None:
    values, actions, coefficients, process, initial, measurement = _inputs(nodes=2, steps=3)
    values[1:] = np.nan
    masked = replay_temporal_state(
        values, actions, coefficients, process, initial, measurement,
        receive_mask=np.zeros(actions.shape, dtype=bool),
    )
    empty = replay_temporal_state(
        values, np.empty((len(actions), 0), dtype=int), coefficients, process, initial, measurement,
    )
    for key in ("base", "report_mask", "preassim_innovations", "final_state", "final_covariance"):
        np.testing.assert_array_equal(masked[key], empty[key])
    assert masked["work"]["scheduled_reporters"] == actions.size
    assert masked["work"]["received_reporters"] == 0
    assert masked["work"]["received_reporters_per_step"] == [0, 0, 0]


def test_fixed_receive_mask_filters_before_source_read_and_preserves_prefix_with_variable_delivery() -> None:
    values, actions, coefficients, process, initial, measurement = _inputs(nodes=3, steps=4)
    actions = np.array([[0, 1], [1, 2], [0, 2], [0, 1]])
    receive_mask = np.array([[True, False], [False, True], [False, False], [True, False]], dtype=bool)
    values[1, 1] = np.nan
    values[2, 1] = np.nan
    values[3, :] = np.nan
    values[4, 1] = np.nan
    result = replay_temporal_state(
        values, actions, coefficients, process, initial, measurement, receive_mask=receive_mask,
    )
    expected_reports = np.zeros((4, 3), dtype=bool)
    expected_reports[0, 0] = expected_reports[1, 2] = expected_reports[3, 0] = True
    np.testing.assert_array_equal(result["report_mask"], expected_reports)
    np.testing.assert_array_equal(result["base"][expected_reports], values[1:][expected_reports])
    assert result["work"]["scheduled_reporters_per_step"] == 2
    assert result["work"]["received_reporters_per_step"] == [1, 1, 0, 1]

    changed_future = values.copy()
    changed_future[4, 0] += 1000.0
    full_changed = replay_temporal_state(
        changed_future, actions, coefficients, process, initial, measurement, receive_mask=receive_mask,
    )
    np.testing.assert_array_equal(full_changed["base"][:3], result["base"][:3])


@pytest.mark.parametrize("mask", [
    np.ones((4, 2), dtype=np.int64),
    np.ones((4, 1), dtype=bool),
    [[True, True], [True, True], [True, True], [True, True]],
])
def test_fixed_receive_mask_requires_bool_dtype_and_action_shape(mask) -> None:
    values, actions, coefficients, process, initial, measurement = _inputs()
    with pytest.raises(ValueError, match="receive_mask"):
        replay_temporal_state(values, actions, coefficients, process, initial, measurement, receive_mask=mask)


def test_receive_mask_rejected_for_nonfixed_adaptation() -> None:
    values, actions, coefficients, process, initial, measurement = _inputs()
    with pytest.raises(ValueError, match="fixed adaptation"):
        replay_temporal_state(
            values, actions, coefficients, process, initial, measurement,
            adaptation="full", receive_mask=np.ones(actions.shape, dtype=bool),
        )


def test_arbitrary_node_count_permutation_and_covariance_psd() -> None:
    values, actions, coefficients, process, initial, measurement = _inputs(nodes=3, steps=4)
    actions = np.array([[0], [2], [1], [0]])
    process = np.array([[0.4, 0.03, 0.01], [0.03, 0.2, 0.02], [0.01, 0.02, 0.5]])
    initial = np.diag(np.arange(1, 10, dtype=float) / 10.0)
    result = replay_temporal_state(values, actions, coefficients, process, initial, measurement)
    permutation = np.array([2, 0, 1])
    inverse = np.argsort(permutation)
    state_permutation = np.r_[permutation, permutation + 3, permutation + 6]
    permuted = replay_temporal_state(values[:, permutation], inverse[actions], coefficients,
                                     process[np.ix_(permutation, permutation)], initial[np.ix_(state_permutation, state_permutation)],
                                     measurement[permutation])
    np.testing.assert_allclose(permuted["final_state"], result["final_state"][state_permutation])
    np.testing.assert_allclose(permuted["base"], result["base"][:, permutation])
    assert np.linalg.eigvalsh(result["final_covariance"]).min() >= -1e-10


@pytest.mark.parametrize("mutate", [
    lambda x: x.__setitem__((0, 0), np.nan),
    lambda x: x.__setitem__((1, 0), np.nan),
])
def test_invalid_bootstrap_or_selected_value_rejected(mutate) -> None:
    values, actions, coefficients, process, initial, measurement = _inputs()
    mutate(values)
    with pytest.raises(ValueError):
        replay_temporal_state(values, actions, coefficients, process, initial, measurement)


def test_invalid_action_and_covariance_bounds_rejected() -> None:
    values, actions, coefficients, process, initial, measurement = _inputs()
    with pytest.raises(ValueError):
        replay_temporal_state(values, np.array([[0, 0]] * 4), coefficients, process, initial, measurement)
    with pytest.raises(ValueError):
        replay_temporal_state(values, actions.astype(float), coefficients, process, initial, measurement)
    with pytest.raises(ValueError):
        replay_temporal_state(values, actions, coefficients, [[1.0, 2.0], [2.0, 1.0]], initial, measurement)
    with pytest.raises(ValueError):
        replay_temporal_state(values, actions, coefficients, process, initial, [0.0, 0.3])


def test_stationary_increment_bootstrap_matches_yule_walker_and_lyapunov():
    level = np.array([[.5, .1], [.1, .3]])
    q = np.array([[.2, .04], [.04, .1]])
    a1, a2 = .4, -.2
    initial = initial_temporal_covariance(level, q, [a1, a2])
    variance = q / ((1 + a2) / (1 - a2) * ((1 - a2) ** 2 - a1 ** 2))
    covariance_one_lag = variance * a1 / (1 - a2)
    np.testing.assert_allclose(initial[2:4, 2:4], variance)
    np.testing.assert_allclose(initial[2:4, 4:6], covariance_one_lag)
    transition = np.kron([[a1, a2], [1., 0.]], np.eye(2))
    driving = np.zeros((4, 4)); driving[:2, :2] = q
    np.testing.assert_allclose(transition @ initial[2:, 2:] @ transition.T + driving, initial[2:, 2:])
    np.testing.assert_array_equal(initial[:2, :2], level)
    assert not initial[:2, 2:].any()
    assert np.linalg.eigvalsh(initial).min() >= 0
    with pytest.raises(ValueError, match='stable'):
        initial_temporal_covariance(level, q, [1.2, 0.])


def _temporal_fit_inputs() -> tuple[np.ndarray, np.ndarray, LinearFieldModel]:
    rng = np.random.default_rng(13)
    nodes, rows = 3, 36
    increments = np.empty((rows - 1, nodes))
    increments[:2] = rng.normal(size=(2, nodes))
    for step in range(2, len(increments)):
        increments[step] = .45 * increments[step - 1] - .18 * increments[step - 2] + rng.normal(scale=.15, size=nodes)
    train = np.vstack((np.zeros(nodes), np.cumsum(increments, axis=0)))
    positions = np.array([[0., 0.], [1.5, .2], [.3, 2.]])
    p0 = np.array([[.7, .1, .02], [.1, .5, .04], [.02, .04, .6]])
    q = np.array([[.2, .05, .01], [.05, .3, .03], [.01, .03, .25]])
    model = LinearFieldModel(np.zeros(nodes), np.eye(nodes), p0, q, np.array([.02, .03, .04]), True)
    return train, positions, model


def test_temporal_fit_uses_unrecentered_ar2_residual_moment_and_exact_common_projection() -> None:
    train, positions, model = _temporal_fit_inputs()
    result = fit_temporal_parameters(train, positions, model, [.2, .6, 1.])
    assert result['accepted']
    coefficient = np.asarray(result['coefficients'])
    d = np.diff(train, axis=0)
    residual = d[2:] - coefficient[0] * d[1:-1] - coefficient[1] * d[:-2]
    moment = residual.T @ residual / len(residual)
    np.testing.assert_allclose(result['residual_second_moment'], moment)
    candidates = [
        {'length': 1., 'common': 0., 'nugget': 1.},
        {'length': 1., 'common': 1., 'nugget': .2},
        {'length': 1., 'common': 1., 'nugget': .6},
    ]
    records = []
    for parameters in candidates:
        basis = kernel(positions, **parameters)
        amplitude = max(float(np.sum(moment * basis) / np.sum(basis * basis)), 1e-8)
        score = float(np.sum((moment - amplitude * basis) ** 2) / max(np.sum(moment ** 2), 1e-16))
        records.append((score, parameters, amplitude))
    _, expected_parameters, expected_amplitude = min(records, key=lambda row: (row[0], candidates.index(row[1])))
    fit = result['fit']['common_q_fit']
    assert fit['parameters'] == expected_parameters
    assert fit['amplitude'] == pytest.approx(expected_amplitude)
    np.testing.assert_allclose(result['process_covariances']['ar2_refit_q'], expected_amplitude * kernel(positions, **expected_parameters))
    assert result['audit']['residual_second_moment_recentered'] is False


def test_temporal_fit_preserves_rw_q_p0_r_and_uses_same_bootstrap_for_both_arms() -> None:
    train, positions, model = _temporal_fit_inputs()
    q_before, p0_before, r_before = (model.process_covariance.copy(), model.initial_covariance.copy(), model.measurement_variance.copy())
    result = fit_temporal_parameters(train, positions, model, [.25, 1.])
    assert result['accepted']
    np.testing.assert_array_equal(result['process_covariances']['ar2_same_q'], q_before)
    np.testing.assert_array_equal(result['matrices']['p0'], p0_before)
    np.testing.assert_array_equal(result['matrices']['r'], r_before)
    np.testing.assert_array_equal(model.process_covariance, q_before)
    np.testing.assert_array_equal(model.initial_covariance, p0_before)
    np.testing.assert_array_equal(model.measurement_variance, r_before)
    expected = initial_temporal_covariance(p0_before, q_before, result['coefficients'])
    np.testing.assert_array_equal(result['initial_covariance'], expected)
    assert result['audit']['zero_x_d_prior'] is True
    assert result['audit']['outer_train_caller_boundary'] is True


def test_temporal_fit_is_shared_node_permutation_equivariant() -> None:
    train, positions, model = _temporal_fit_inputs()
    base = fit_temporal_parameters(train, positions, model, [.2, .7, 1.])
    order = np.array([2, 0, 1])
    p_model = LinearFieldModel(model.mean[order], model.transition[np.ix_(order, order)],
                               model.initial_covariance[np.ix_(order, order)],
                               model.process_covariance[np.ix_(order, order)], model.measurement_variance[order], True)
    permuted = fit_temporal_parameters(train[:, order], positions[order], p_model, [.2, .7, 1.])
    assert base['accepted'] and permuted['accepted']
    np.testing.assert_allclose(permuted['coefficients'], base['coefficients'])
    np.testing.assert_allclose(permuted['residual_second_moment'], np.asarray(base['residual_second_moment'])[np.ix_(order, order)])
    for arm in ('ar2_same_q', 'ar2_refit_q'):
        np.testing.assert_allclose(permuted['process_covariances'][arm], np.asarray(base['process_covariances'][arm])[np.ix_(order, order)])


def test_temporal_fit_returns_explicit_rank_and_stability_rejections_without_refitting() -> None:
    _, positions, model = _temporal_fit_inputs()
    rank_deficient = np.column_stack((np.arange(20.), np.arange(20.), np.arange(20.)))
    rank = fit_temporal_parameters(rank_deficient, positions, model, [.5, 1.])
    assert rank['accepted'] is False
    assert rank['reason'] == 'shared_ar2_rank_deficient'
    assert rank['rank'] != 2
    increments = np.empty((19, 3)); increments[:2] = [[1., 2., 3.], [.5, -1., 2.]]
    for step in range(2, len(increments)):
        increments[step] = 1.2 * increments[step - 1] + .1 * increments[step - 2]
    unstable = np.vstack((np.zeros(3), np.cumsum(increments, axis=0)))
    rejected = fit_temporal_parameters(unstable, positions, model, [.5, 1.])
    assert rejected['accepted'] is False
    assert rejected['reason'] == 'shared_ar2_unstable'
    assert rejected['rank'] == 2
    assert rejected['coefficient_roots']['stable'] is False
    assert rejected['audit']['clipping_or_refit'] is False


def test_temporal_fit_has_no_evaluation_input_and_is_repeatable() -> None:
    train, positions, model = _temporal_fit_inputs()
    assert 'evaluation' not in inspect.signature(fit_temporal_parameters).parameters
    first = fit_temporal_parameters(train, positions, model, [.3, .8, 1.])
    second = fit_temporal_parameters(train, positions, model, [.3, .8, 1.])
    assert first == second
