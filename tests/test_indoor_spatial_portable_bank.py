import json
import numpy as np

from autorole.data.indoor_spatial_portable_bank import fit_portable, instantiate_bank
from autorole.data.indoor_spatial_shared_residual import received_features


GRID = {'length_ratios': [.5, 1., 2.], 'common_weights': [0., .5, .9], 'nuggets': [.05, .2, .5, 1.]}


def test_portable_parameters_are_scalar_and_construct_any_node_count_equivariantly():
    rng = np.random.default_rng(251)
    x, positions = rng.normal(size=(200, 7)), rng.normal(size=(7, 2))
    fit = fit_portable(x, positions, GRID)
    json.dumps(fit, allow_nan=False)
    assert isinstance(fit['mean'], float) and isinstance(fit['scale'], float)
    for n in (5, 9, 13):
        p = rng.normal(size=(n, 2)); perm = rng.permutation(n)
        for family in ('independent', 'common', 'matern'):
            bank, other = instantiate_bank(fit, p, family), instantiate_bank(fit, p[perm], family)
            for a, b in zip(bank, other):
                assert a.node_count == n
                for key in ('initial_covariance', 'process_covariance'):
                    cov = getattr(a, key)
                    assert np.linalg.eigvalsh(cov).min() > 0
                    np.testing.assert_allclose(getattr(b, key), cov[np.ix_(perm, perm)], atol=1e-12)
    perm = rng.permutation(7)
    other = fit_portable(x[:, perm], positions[perm], GRID)
    for family in ('independent', 'common', 'matern'):
        for key in ('initial', 'ar_process', 'rw_process'):
            assert fit['families'][family][key]['parameters'] == other['families'][family][key]['parameters']
            np.testing.assert_allclose(fit['families'][family][key]['amplitude'], other['families'][family][key]['amplitude'])


def test_portable_decoder_uses_only_delivered_values_and_prefix_history():
    rng = np.random.default_rng(252)
    positions = rng.normal(size=(5, 2))
    fits = [fit_portable(rng.normal(size=(150, 5)), positions, GRID) for _ in range(2)]
    banks = [instantiate_bank(f, positions, 'matern') for f in fits]
    x = rng.normal(size=(30, 5, 2)); actions = np.zeros((30, 5), dtype=bool)
    actions[0] = True
    for i in range(1, len(actions)):
        actions[i, (i + np.arange(3)) % 5] = True
    base = received_features(x, banks, actions)
    changed = x.copy(); changed[~actions] += 1000
    other = received_features(changed, banks, actions)
    for key in base:
        np.testing.assert_array_equal(base[key], other[key])
        np.testing.assert_array_equal(base[key][:10], received_features(x[:11], banks, actions[:11])[key])
