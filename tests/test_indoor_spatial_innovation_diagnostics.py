import numpy as np
import pytest

from autorole.data.indoor_spatial_innovation_diagnostics import summarize_innovations
from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_received_covariance import adaptive_received


def _inputs():
    values = np.zeros((10, 2, 1))
    mask = np.zeros((10, 2), dtype=bool)
    mask[[0, 4, 9], 0] = True
    mask[[0, 5, 9], 1] = True
    values[:, 0, 0] = np.arange(10)
    values[:, 1, 0] = 20 + np.arange(10)
    return values, mask, np.ones((10, 1))


def test_wall_time_lags_keep_actual_per_node_denominators_and_exclude_day_boundary_pairs():
    values, mask, nis = _inputs()
    result = summarize_innovations(values, mask, nis, lags=(1, 4, 5), day_steps=5)
    full = result['windows']['full']['wall_time_lags']
    assert full['1']['count'] == [[0], [0]]
    assert full['4']['count'] == [[1], [1]]  # node 0: 4-0; node 1: 9-5
    assert full['5']['count'] == [[1], [1]]  # node 0: 9-4; node 1: 5-0
    assert result['windows']['firstday']['wall_time_lags']['4']['count'] == [[1], [0]]
    assert result['windows']['later']['wall_time_lags']['4']['count'] == [[0], [1]]
    assert result['windows']['later']['wall_time_lags']['5']['count'] == [[0], [0]]


def test_node_permutation_only_permutes_physical_node_rows():
    values, mask, nis = _inputs()
    base = summarize_innovations(values, mask, nis, lags=(4, 5), day_steps=5)
    permutation = np.array([1, 0])
    changed = summarize_innovations(values[:, permutation], mask[:, permutation], nis, lags=(4, 5), day_steps=5)
    for window in ('full', 'firstday', 'later'):
        for statistic, rows in base['windows'][window]['per_node_channel'].items():
            assert changed['windows'][window]['per_node_channel'][statistic] == [
                rows[index] for index in permutation]
        for lag in ('4', '5'):
            for statistic, rows in base['windows'][window]['wall_time_lags'][lag].items():
                assert changed['windows'][window]['wall_time_lags'][lag][statistic] == [
                    rows[index] for index in permutation]
        assert changed['windows'][window]['joint_nis'] == base['windows'][window]['joint_nis']


def test_unreported_nan_and_negative_sentinels_are_ignored():
    values, mask, nis = _inputs()
    baseline = summarize_innovations(values, mask, nis, lags=(4,), day_steps=5)
    changed = values.copy()
    changed[~mask] = np.nan
    changed[1, 0, 0] = -1e300
    actual = summarize_innovations(changed, mask, nis, lags=(4,), day_steps=5)
    assert actual == baseline


def test_well_specified_gaussian_reference_has_near_unit_marginal_and_nis_scale():
    rng = np.random.default_rng(123)
    values = rng.normal(size=(4000, 3, 2))
    mask = np.ones((4000, 3), dtype=bool)
    nis = np.square(values).sum(axis=1)
    result = summarize_innovations(values, mask, nis, lags=(1,), day_steps=288)
    full = result['windows']['full']
    assert all(.9 < value < 1.1 for row in full['per_node_channel']['second_moment'] for value in row)
    assert all(.92 < value < .98 for row in full['per_node_channel']['marginal_95_coverage'] for value in row)
    assert all(.9 < row['sum_over_total_dof'] < 1.1 for row in full['joint_nis'])


def test_colored_synthetic_stream_is_detected_at_wall_time_lag_one():
    rng = np.random.default_rng(5)
    values = np.empty((1000, 1, 1))
    values[0] = rng.normal()
    for step in range(1, len(values)):
        values[step] = .8 * values[step - 1] + .6 * rng.normal()
    result = summarize_innovations(values, np.ones((1000, 1), dtype=bool), values[:, 0] ** 2,
                                  lags=(1,), day_steps=288)
    assert result['windows']['full']['wall_time_lags']['1']['correlation'][0][0] > .7


def _gaussian_random_walk_stream(steps=900):
    """Simulate the exact P0/Q/R convention used by received-only replay."""
    rng = np.random.default_rng(2401)
    p0 = np.array([[.70, .10, .04], [.10, .55, .08], [.04, .08, .45]])
    q = np.array([[.12, .025, .01], [.025, .10, .018], [.01, .018, .08]])
    r = np.array([.20, .14, .17])
    latent = np.empty((steps, 3))
    # x[0] supplied to replay is the known mean, while its latent error is P0.
    latent[0] = rng.multivariate_normal(np.zeros(3), p0)
    for step in range(1, steps):
        latent[step] = latent[step - 1] + rng.multivariate_normal(np.zeros(3), q)
    values = np.full((steps, 3, 1), np.nan)
    values[0, :, 0] = 0.0
    mask = np.zeros((steps, 3), dtype=bool)
    mask[0] = True
    for step in range(1, steps):
        # Physical-node, deterministic missingness; every wall time has a receipt.
        mask[step] = ((step % 2 == 0) or (step % 5 != 0) or (step % 15 == 0),
                      step % 3 != 0, step % 4 != 1)
        values[step, :, 0] = latent[step] + rng.normal(scale=np.sqrt(r), size=3)
    return values, mask, p0, q, r


def _fixed_output_only_calibration(values, mask, p0, q, r):
    model = LinearFieldModel(np.zeros(3), np.eye(3), p0, q, r, True)
    return adaptive_received(values, [model], mask, mode='fixed', reporter_copy='output_only',
                             innovation_diagnostics=True)['diagnostics']['innovation_calibration']['windows']['full']


def test_adaptive_received_diagnostics_calibrate_correct_random_walk_and_expose_wrong_scales():
    values, mask, p0, q, r = _gaussian_random_walk_stream()
    correct = _fixed_output_only_calibration(values, mask, p0, q, r)
    correct_nis = correct['joint_nis'][0]['sum_over_total_dof']
    moments = [row[0] for row in correct['per_node_channel']['second_moment']]
    lag_one = [row[0] for row in correct['wall_time_lags']['1']['correlation']]

    assert .9 < correct_nis < 1.1
    assert all(.85 < moment < 1.15 for moment in moments)
    assert all(abs(correlation) < .10 for correlation in lag_one)

    understated_q = _fixed_output_only_calibration(values, mask, p0, q * .12, r)
    understated_r = _fixed_output_only_calibration(values, mask, p0, q, r * .12)
    assert understated_q['joint_nis'][0]['sum_over_total_dof'] > 1.5
    assert understated_r['joint_nis'][0]['sum_over_total_dof'] > 1.5
    assert all(row[0] > 1.5 for row in understated_q['per_node_channel']['second_moment'])
    assert all(abs(row[0]) > .20 for row in understated_q['wall_time_lags']['1']['correlation'])


def test_absent_node_window_is_explicit_and_overflowing_moments_are_rejected():
    values = np.zeros((4, 2, 2))
    mask = np.array([[True, False], [True, False], [True, False], [True, False]])
    result = summarize_innovations(values, mask, np.ones((4, 2)), lags=(1,), day_steps=2)
    node = result['windows']['full']['per_node_channel']
    for statistic in ('mean', 'second_moment', 'centered_variance', 'marginal_95_coverage'):
        assert node[statistic][1] == [None, None]
    assert node['count'][1] == [0, 0]

    huge = np.full((2, 1, 1), 1.0e308)
    with np.errstate(over='ignore'):
        with pytest.raises(ValueError):
            summarize_innovations(huge, np.ones((2, 1), dtype=bool), np.ones((2, 1)), lags=(1,), day_steps=2)


@pytest.mark.parametrize('mutate', [
    lambda values, mask, nis: (values[:-1], mask, nis),
    lambda values, mask, nis: (values, mask.astype(np.int8), nis),
    lambda values, mask, nis: (np.where(mask[:, :, None], np.nan, values), mask, nis),
    lambda values, mask, nis: (values, mask, -nis),
])
def test_invalid_inputs_are_rejected(mutate):
    values, mask, nis = _inputs()
    with pytest.raises(ValueError):
        summarize_innovations(*mutate(values, mask, nis), lags=(1,), day_steps=5)
    with pytest.raises(ValueError):
        summarize_innovations(values, mask, nis, lags=(0,), day_steps=5)
    with pytest.raises(ValueError):
        summarize_innovations(values, np.zeros_like(mask), nis, lags=(1,), day_steps=5)
