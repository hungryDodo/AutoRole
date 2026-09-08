import copy
from types import SimpleNamespace

import numpy as np
import pytest

from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_received_covariance import adaptive_received, replay_covariance_trajectory
from autorole.data.indoor_spatial_q_trajectory_cross import (
    _assert_parent_channels, _metrics, cross_q_history,
)


def _histories():
    variance = np.empty((4, 3, 3, 1))
    full = np.empty_like(variance)
    for step in range(len(variance)):
        variance[step, :, :, 0] = np.array([[2.0 + step, .2, .1], [.2, 1.5, .05], [.1, .05, 1.]])
        full[step, :, :, 0] = np.array([[1.0, -.3, .15], [-.3, 4.0 + step, .4], [.15, .4, 2.]])
    return variance, full


def test_cross_q_history_is_legal_psd_permutation_equivariant_and_not_an_alias():
    variance, full = _histories()
    variance_before, full_before = variance.copy(), full.copy()
    crossed = cross_q_history(variance, full)
    assert crossed.shape == variance.shape
    assert not crossed.flags.writeable
    assert not np.shares_memory(crossed, variance)
    assert not np.shares_memory(crossed, full)
    np.testing.assert_array_equal(variance, variance_before)
    np.testing.assert_array_equal(full, full_before)
    for step, matrix in enumerate(crossed[..., 0]):
        np.testing.assert_allclose(np.diag(matrix), np.diag(variance[step, :, :, 0]))
        assert np.linalg.eigvalsh(matrix).min() > 0

    permutation = np.array([2, 0, 1])
    inverse = np.argsort(permutation)
    permuted = cross_q_history(variance[:, permutation][:, :, permutation],
                               full[:, permutation][:, :, permutation])
    np.testing.assert_allclose(permuted[:, inverse][:, :, inverse], crossed, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match='histories'):
        cross_q_history(variance[:2], full[:2])


def test_cross_metrics_and_parent_comparator_keep_common_coordinate_scales():
    actions = np.array([[True, True], [True, False], [False, True]])
    loss = np.array([[[0., 0.], [9., 16.]], [[4., 1.], [0., 0.]]])
    actual = _metrics(loss, SimpleNamespace(actions=actions), ['a', 'b'], np.array([2., 3.]), np.zeros((2, 2)), 1)
    # Channel a is in common normalized coordinates and receives its own 2x scale.
    assert actual['channels']['a']['pooled_physical_rmse'] == pytest.approx(np.sqrt(3.25) * 2)
    assert actual['channels']['b']['pooled_physical_rmse'] == pytest.approx(np.sqrt(4.25) * 3)
    maximum = [0.]
    _assert_parent_channels(actual, {'channels': copy.deepcopy(actual['channels'])}, maximum=maximum)
    assert maximum[0] == 0.
    wrong = {'channels': copy.deepcopy(actual['channels'])}
    wrong['channels']['a']['pooled_physical_rmse'] *= 2
    with pytest.raises(AssertionError):
        _assert_parent_channels(actual, wrong, maximum=[0.])


def test_four_crossed_replays_are_received_only_prefix_safe_and_permutation_equivariant():
    rng, steps, nodes = np.random.default_rng(4), 10, 3
    values = rng.normal(size=(steps, nodes, 1))
    actions = np.zeros((steps, nodes), dtype=bool)
    actions[0] = True
    for step in range(1, steps):
        actions[step, [(step - 1) % nodes, step % nodes]] = True
    q = np.array([[.4, .08, .03], [.08, .35, -.02], [.03, -.02, .3]])
    model = LinearFieldModel(np.zeros(nodes), np.eye(nodes), np.eye(nodes) * .6, q,
                             np.full(nodes, .04), True)
    shadows = {mode: adaptive_received(values, [model], actions, mode=mode, gamma=.2)
               for mode in ('variance_only', 'full')}
    histories = {cell: cross_q_history(shadows[diagonal]['q_history'], shadows[correlation]['q_history'])
                 for cell, (diagonal, correlation) in {
                     'vv': ('variance_only', 'variance_only'), 'vf': ('variance_only', 'full'),
                     'fv': ('full', 'variance_only'), 'ff': ('full', 'full')}.items()}
    replayed = {cell: replay_covariance_trajectory(values, [model], actions, history)
                for cell, history in histories.items()}
    np.testing.assert_allclose(replayed['vv'], shadows['variance_only']['base'], atol=1e-12, rtol=1e-11)
    np.testing.assert_allclose(replayed['ff'], shadows['full']['base'], atol=1e-12, rtol=1e-11)
    hidden = values.copy()
    hidden[~actions] = np.nan
    for cell, history in histories.items():
        np.testing.assert_array_equal(replay_covariance_trajectory(hidden, [model], actions, history), replayed[cell])
        np.testing.assert_array_equal(replay_covariance_trajectory(values[:7], [model], actions[:7], history[:7]),
                                      replayed[cell][:6])

    permutation, inverse = np.array([2, 0, 1]), np.array([1, 2, 0])
    permuted_model = LinearFieldModel(
        model.mean[permutation], model.transition[np.ix_(permutation, permutation)],
        model.initial_covariance[np.ix_(permutation, permutation)],
        model.process_covariance[np.ix_(permutation, permutation)],
        model.measurement_variance[permutation], True)
    for cell, history in histories.items():
        permuted = replay_covariance_trajectory(values[:, permutation], [permuted_model], actions[:, permutation],
            history[:, permutation][:, :, permutation])
        np.testing.assert_allclose(permuted[:, inverse], replayed[cell], atol=1e-12, rtol=1e-11)
