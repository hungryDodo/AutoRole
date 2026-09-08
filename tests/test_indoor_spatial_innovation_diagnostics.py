import numpy as np
import pytest

from autorole.data.indoor_spatial_innovation_diagnostics import summarize_innovations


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
        assert changed['windows'][window]['per_node_channel']['count'] == [
            base['windows'][window]['per_node_channel']['count'][index] for index in permutation]
        for lag in ('4', '5'):
            assert changed['windows'][window]['wall_time_lags'][lag]['count'] == [
                base['windows'][window]['wall_time_lags'][lag]['count'][index] for index in permutation]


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
