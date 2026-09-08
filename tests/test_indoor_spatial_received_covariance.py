import numpy as np
import pytest

from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_received_covariance import (
    adaptive_received,
    conditional_increment_moment,
    cross_covariance,
    exchangeable_covariance,
    replay_covariance_trajectory,
)
from autorole.data.indoor_spatial_shared_residual import received_features


def _model(n=4):
    q = np.eye(n) * .25 + .08
    return LinearFieldModel(np.zeros(n), np.eye(n), np.eye(n) * .7, q,
                            np.full(n, .02), True)


def test_cross_covariance_separates_marginals_from_correlation_without_mutation():
    a = np.array([[4., 1.], [1., 1.]])
    b = np.array([[1., -.6], [-.6, 9.]])
    original = (a.copy(), b.copy())
    crossed = cross_covariance(a, b)
    np.testing.assert_allclose(crossed, [[4., -.4], [-.4, 1.]], atol=1e-14)
    np.testing.assert_allclose(cross_covariance(a, a), a)
    np.testing.assert_allclose(cross_covariance(b, b), b)
    assert np.linalg.eigvalsh(crossed).min() > 0
    np.testing.assert_allclose(cross_covariance(a[::-1, ::-1], b[::-1, ::-1]), crossed[::-1, ::-1])
    np.testing.assert_array_equal(a, original[0])
    np.testing.assert_array_equal(b, original[1])
    with pytest.raises(ValueError, match='positive diagonal'):
        cross_covariance(a, np.zeros((2, 2)))


def test_exchangeable_covariance_is_closed_form_psd_marginal_preserving_and_equivariant():
    correlation = np.array([[1., .4, .1], [.4, 1., .5], [.1, .5, 1.]])
    standard_deviation = np.array([2., 3., 4.])
    source = correlation * np.outer(standard_deviation, standard_deviation)
    original = source.copy()
    actual = exchangeable_covariance(source)
    rho = (.4 + .1 + .5) / 3
    expected = ((1. - rho) * np.eye(3) + rho * np.ones((3, 3))) * np.outer(standard_deviation, standard_deviation)
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)
    np.testing.assert_array_equal(np.diag(actual), np.diag(source))
    assert np.linalg.eigvalsh(actual).min() >= -1e-12
    np.testing.assert_allclose(exchangeable_covariance(actual), actual, atol=1e-14, rtol=1e-14)
    permutation = np.array([2, 0, 1])
    np.testing.assert_allclose(exchangeable_covariance(source[np.ix_(permutation, permutation)]),
                               actual[np.ix_(permutation, permutation)], atol=1e-14, rtol=1e-14)
    np.testing.assert_array_equal(source, original)
    np.testing.assert_allclose(exchangeable_covariance(np.array([[2.]])), [[2.]])
    with pytest.raises(ValueError, match='positive diagonal'):
        exchangeable_covariance(np.diag([1., 0.]))

    negative = np.full((3, 3), -.4)
    np.fill_diagonal(negative, 1.)
    marginal = np.array([.3, .7, 1.1])
    negative *= np.sqrt(np.outer(marginal, marginal))
    np.fill_diagonal(negative, marginal)
    projected = exchangeable_covariance(negative)
    np.testing.assert_array_equal(np.diag(projected), marginal)
    np.testing.assert_allclose(projected, negative, atol=1e-14, rtol=1e-14)


def _stream(seed=12, steps=14, nodes=4, channels=2):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(steps, nodes, channels))
    actions = np.zeros((steps, nodes), dtype=bool)
    actions[0] = True
    for step in range(1, steps):
        actions[step, (step + np.arange(2)) % nodes] = True
    return values, actions


def test_conditional_increment_moment_matches_independent_joint_gaussian_block_conditioning():
    p = np.array([[.9, .2, -.1], [.2, .8, .15], [-.1, .15, .7]])
    q = np.array([[.5, .12, .04], [.12, .4, -.02], [.04, -.02, .3]])
    r = np.array([.03, .05, .04])
    selected = np.array([2, 0])
    innovation = np.array([.8, -.35])
    actual = conditional_increment_moment(p, q, r, selected, innovation)

    # Independently construct [x_prev, x_now, y] where y=x_now[S]+noise.
    n, k = len(r), len(selected)
    cov_x = np.block([[p, p], [p, p + q]])
    selector = np.zeros((k, 2 * n))
    selector[np.arange(k), n + selected] = 1
    cov_y = selector @ cov_x @ selector.T + np.diag(r[selected])
    difference = np.concatenate((-np.eye(n), np.eye(n)), axis=1)
    cov_w = difference @ cov_x @ difference.T
    cross = difference @ cov_x @ selector.T
    mean = np.linalg.solve(cov_y, cross.T).T @ innovation
    expected = cov_w - cross @ np.linalg.solve(cov_y, cross.T) + np.outer(mean, mean)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('mode', ['variance_only', 'full', 'exchangeable'])
def test_prescribed_trajectory_replays_parent_and_uses_only_previous_step_Q(mode):
    x, mask = _stream(channels=1)
    models = [_model()]
    parent = adaptive_received(x, models, mask, mode=mode, gamma=.2)
    q = parent['q_history']
    actual = replay_covariance_trajectory(x, models, mask, q)
    np.testing.assert_allclose(actual, parent['base'], atol=1e-12, rtol=1e-12)
    hidden = x.copy()
    hidden[~mask] = np.nan
    np.testing.assert_array_equal(replay_covariance_trajectory(hidden, models, mask, q), actual)
    np.testing.assert_array_equal(replay_covariance_trajectory(x[:8], models, mask[:8], q[:8]), actual[:7])
    changed_q = q.copy()
    changed_q[5:] *= 10
    changed = replay_covariance_trajectory(x, models, mask, changed_q)
    np.testing.assert_array_equal(changed[:5], actual[:5])
    assert not np.allclose(changed[5:], actual[5:])


@pytest.mark.parametrize('mode', ['full', 'exchangeable'])
def test_adaptive_received_is_received_only_psd_permutation_prefix_and_reset_safe(mode):
    values, actions = _stream()
    models = [_model() for _ in range(values.shape[2])]
    original_values, original_actions = values.copy(), actions.copy()
    original_covariances = [(m.initial_covariance.copy(), m.process_covariance.copy()) for m in models]
    result = adaptive_received(values, models, actions, mode=mode, gamma=.3)
    np.testing.assert_array_equal(values, original_values)
    np.testing.assert_array_equal(actions, original_actions)
    for model, (initial, process) in zip(models, original_covariances):
        np.testing.assert_array_equal(model.initial_covariance, initial)
        np.testing.assert_array_equal(model.process_covariance, process)
    assert result['base'].shape == (len(values) - 1, values.shape[1], values.shape[2])
    assert result['q_history'].shape == (len(values), values.shape[1], values.shape[1], values.shape[2])
    assert not result['base'].flags.writeable
    for matrix in result['q_history'].transpose(0, 3, 1, 2).reshape(-1, values.shape[1], values.shape[1]):
        assert np.linalg.eigvalsh(matrix).min() >= -1e-10

    hidden = values.copy()
    hidden[~actions] += 10000
    other = adaptive_received(hidden, models, actions, mode=mode, gamma=.3)
    for key in ('base', 'q_history', 'innovation', 'mask'):
        np.testing.assert_array_equal(result[key], other[key])
    hidden[~actions] = np.nan
    missing = adaptive_received(hidden, models, actions, mode=mode, gamma=.3)
    for key in ('base', 'q_history', 'innovation', 'mask'):
        np.testing.assert_array_equal(result[key], missing[key])

    perm = np.array([2, 0, 3, 1])
    inverse = np.argsort(perm)
    permuted_models = [LinearFieldModel(m.mean[perm], m.transition[np.ix_(perm, perm)],
        m.initial_covariance[np.ix_(perm, perm)], m.process_covariance[np.ix_(perm, perm)],
        m.measurement_variance[perm], True) for m in models]
    permuted = adaptive_received(values[:, perm], permuted_models, actions[:, perm], mode=mode, gamma=.3)
    np.testing.assert_allclose(permuted['base'][:, inverse], result['base'], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(permuted['q_history'][:, inverse][:, :, inverse], result['q_history'], atol=1e-12, rtol=1e-12)

    prefix = adaptive_received(values[:9], models, actions[:9], mode=mode, gamma=.3)
    for key in ('base', 'q_history', 'innovation', 'mask'):
        np.testing.assert_array_equal(result[key][:len(prefix[key])], prefix[key])
    repeated = adaptive_received(values, models, actions, mode=mode, gamma=.3)
    for key in ('base', 'q_history', 'innovation', 'mask'):
        np.testing.assert_array_equal(result[key], repeated[key])


def test_fixed_and_zero_gamma_replay_received_features_and_adaptation_is_next_step_only():
    values, actions = _stream(channels=1)
    models = [_model()]
    reference = received_features(values, [(models[0],)], actions)['base']
    fixed = adaptive_received(values, models, actions, mode='fixed')
    zero = adaptive_received(values, models, actions, mode='full', gamma=0)
    exchangeable_zero = adaptive_received(values, models, actions, mode='exchangeable', gamma=0)
    np.testing.assert_allclose(fixed['base'], reference, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(zero['base'], reference, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(fixed['q_history'], zero['q_history'])
    np.testing.assert_array_equal(fixed['base'], exchangeable_zero['base'])
    np.testing.assert_array_equal(fixed['q_history'], exchangeable_zero['q_history'])

    q0 = models[0].process_covariance.copy()
    changed = adaptive_received(values, models, actions, mode='full', gamma=1)
    np.testing.assert_array_equal(changed['base'][0], fixed['base'][0])
    assert not np.allclose(changed['q_history'][1], q0)
    assert not np.allclose(changed['base'][1:], fixed['base'][1:])


def test_variance_only_restores_initial_correlation_and_validates_inputs():
    values, actions = _stream(channels=1)
    model = _model()
    result = adaptive_received(values, [model], actions, mode='variance_only', gamma=.5)
    initial = model.process_covariance
    corr0 = initial / np.sqrt(np.outer(np.diag(initial), np.diag(initial)))
    for q in result['q_history'][1:, :, :, 0]:
        corr = q / np.sqrt(np.outer(np.diag(q), np.diag(q)))
        np.testing.assert_allclose(corr, corr0, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError):
        adaptive_received(values, [model], actions.astype(np.int8))
    with pytest.raises(ValueError):
        adaptive_received(values, [model], actions, gamma=1.1)
    with pytest.raises(ValueError):
        adaptive_received(values, [LinearFieldModel(np.zeros(4), np.eye(4) * .9, np.eye(4), np.eye(4), np.ones(4), False)], actions)


def test_exchangeable_arm_has_preprojection_blend_marginals_and_equal_correlations():
    values, actions = _stream(channels=1)
    model = _model()
    result = adaptive_received(values, [model], actions, mode='exchangeable', gamma=.5)
    selected = np.flatnonzero(actions[1])
    prediction = model.predict_mean(values[0, :, 0])
    moment = conditional_increment_moment(model.initial_covariance, model.process_covariance,
                                          model.measurement_variance, selected,
                                          values[1, selected, 0] - prediction[selected])
    expected_diagonal = .5 * np.diag(model.process_covariance) + .5 * np.diag(moment)
    np.testing.assert_allclose(np.diag(result['q_history'][1, :, :, 0]), expected_diagonal,
                               atol=1e-12, rtol=1e-12)
    for q in result['q_history'][1:, :, :, 0]:
        correlation = q / np.sqrt(np.outer(np.diag(q), np.diag(q)))
        off_diagonal = correlation[~np.eye(len(q), dtype=bool)]
        np.testing.assert_allclose(off_diagonal, off_diagonal[0], atol=1e-12, rtol=1e-12)
        assert np.linalg.eigvalsh(q).min() >= -1e-10


def test_output_only_copy_matches_independent_two_node_gaussian_recurrence():
    model = LinearFieldModel(np.zeros(2), np.eye(2), np.eye(2), np.eye(2), np.ones(2), True)
    values = np.array([[[0.], [0.]], [[3.], [99.]], [[99.], [6.]], [[4.], [99.]]])
    actions = np.array([[True, True], [True, False], [False, True], [True, False]])
    result = adaptive_received(values, [model], actions, mode='fixed', reporter_copy='output_only')
    assert result['diagnostics']['reporter_copy'] == 'output_only'
    # At t1 P-=2,R=1: posterior node0=2; t2 node1 P-=3 gives posterior=4.5.
    # Output copies observations, but recurrence must retain these posterior means.
    expected = np.array([[[3.], [0.]], [[2.], [6.]], [[4.], [4.5]]])
    np.testing.assert_allclose(result['base'], expected, atol=1e-14, rtol=0)
    assert result['innovation'][2, 0, 0] == pytest.approx(2.)
    bank = received_features(values, [(model,)], actions, reporter_copy='output_only')
    np.testing.assert_array_equal(bank['base'], result['base'])
    assert bank['node'][1, 0, 0] == 2.
    assert bank['node'][1, 0, 1] == 3.  # last actual receipt remains a separate feature
    corrupted = values.copy()
    corrupted[~actions] += 10000
    other = received_features(corrupted, [(model,)], actions, reporter_copy='output_only')
    for key in bank:
        np.testing.assert_array_equal(bank[key], other[key])
    prefix = received_features(values[:3], [(model,)], actions[:3], reporter_copy='output_only')
    for key in bank:
        np.testing.assert_array_equal(prefix[key], bank[key][:2])
    with pytest.raises(ValueError, match='reporter_copy'):
        received_features(values, [(model,)], actions, reporter_copy='unknown')
    legacy = adaptive_received(values, [model], actions, mode='fixed')
    np.testing.assert_array_equal(legacy['base'][:, :, 0], [[3., 0.], [3., 6.], [4., 6.]])
    for mode in ('variance_only', 'full', 'exchangeable'):
        zero = adaptive_received(values, [model], actions, mode=mode, gamma=0, reporter_copy='output_only')
        np.testing.assert_array_equal(zero['base'], result['base'])


@pytest.mark.parametrize('mode', ['fixed', 'variance_only', 'full', 'exchangeable'])
def test_output_only_copy_retains_received_and_future_boundary(mode):
    values, actions = _stream(channels=1)
    model = _model()
    result = adaptive_received(values, [model], actions, mode=mode, reporter_copy='output_only')
    hidden = values.copy()
    hidden[~actions] = np.nan
    other = adaptive_received(hidden, [model], actions, mode=mode, reporter_copy='output_only')
    np.testing.assert_array_equal(result['base'], other['base'])
    np.testing.assert_array_equal(result['q_history'], other['q_history'])
    np.testing.assert_array_equal(result['base'][actions[1:]], values[1:][actions[1:]])
    prefix = adaptive_received(values[:9], [model], actions[:9], mode=mode, reporter_copy='output_only')
    np.testing.assert_array_equal(prefix['base'], result['base'][:8])
    np.testing.assert_array_equal(prefix['q_history'], result['q_history'][:9])
    with pytest.raises(ValueError, match='reporter_copy'):
        adaptive_received(values, [model], actions, mode=mode, reporter_copy='silent_change')


@pytest.mark.parametrize('mode', ['fixed', 'variance_only', 'full', 'exchangeable'])
def test_optional_innovation_diagnostics_do_not_change_filter_or_hidden_boundary(mode):
    values, actions = _stream(channels=1)
    model = _model()
    baseline = adaptive_received(values, [model], actions, mode=mode, reporter_copy='output_only')
    observed = adaptive_received(values, [model], actions, mode=mode, reporter_copy='output_only',
                                 innovation_diagnostics=True)
    for key in ('base', 'q_history', 'innovation', 'mask'):
        np.testing.assert_array_equal(observed[key], baseline[key])
    assert 'innovation_calibration' not in baseline['diagnostics']
    hidden = values.copy()
    hidden[~actions] = np.nan
    masked = adaptive_received(hidden, [model], actions, mode=mode, reporter_copy='output_only',
                               innovation_diagnostics=True)
    assert masked['diagnostics']['innovation_calibration'] == observed['diagnostics']['innovation_calibration']
    assert observed['diagnostics']['innovation_calibration']['windows']['full']['joint_nis'][0][
        'total_dof'] == int(actions[1:].sum())


def test_optional_innovation_diagnostics_match_closed_form_first_step():
    model = LinearFieldModel(np.zeros(2), np.eye(2), np.eye(2), np.eye(2), np.ones(2), True)
    values = np.array([[[0.], [0.]], [[3.], [0.]], [[0.], [0.]]])
    actions = np.array([[True, True], [True, False], [False, True]])
    result = adaptive_received(values, [model], actions, reporter_copy='output_only', innovation_diagnostics=True)
    stats = result['diagnostics']['innovation_calibration']['windows']['full']
    assert stats['per_node_channel']['second_moment'][0][0] == pytest.approx(3.)
    assert stats['joint_nis'][0]['sum'] == pytest.approx(3.)
    assert stats['joint_nis'][0]['sum_over_total_dof'] == pytest.approx(1.5)
    assert stats['per_node_channel']['mean'][1][0] == 0.
