import numpy as np
import pytest

from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_covariance_factorial import covariance_swap, covariance_audit
from autorole.data.indoor_spatial_shared_residual import received_features


def test_covariance_factorial_swaps_only_declared_matrices_and_keeps_causal_prefix():
    n = 5
    old = LinearFieldModel(np.arange(n, dtype=float), np.eye(n), np.eye(n),
        np.eye(n) * .1, np.full(n, .01), True)
    portable = LinearFieldModel(np.zeros(n), np.eye(n), np.eye(n) * 2,
        np.eye(n) * .3 + .05, np.full(n, .03), True)
    originals = [m.process_covariance.copy() for m in (old, portable)]
    for bits in ('000', '001', '010', '011', '100', '101', '110', '111'):
        model = covariance_swap(old, portable, bits)
        for i, key in enumerate(('initial_covariance', 'process_covariance', 'measurement_variance')):
            np.testing.assert_array_equal(getattr(model, key), getattr((old, portable)[int(bits[i])], key))
        np.testing.assert_array_equal(model.predict_mean(np.arange(n)), np.arange(n))
        assert np.linalg.eigvalsh(model.process_covariance).min() > 0
    for m, original in zip((old, portable), originals):
        np.testing.assert_array_equal(m.process_covariance, original)
    with pytest.raises(ValueError):
        covariance_swap(old, portable, '120')
    rng = np.random.default_rng(254)
    x = rng.normal(size=(30, n, 1)); mask = np.zeros((30, n), dtype=bool); mask[0] = True
    for t in range(1, 30):
        mask[t, (t + np.arange(3)) % n] = True
    bank = [(covariance_swap(old, portable, '010'),)]
    changed = x.copy(); changed[~mask] += 1000
    a, b = received_features(x, bank, mask), received_features(changed, bank, mask)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a[key][:10], received_features(x[:11], bank, mask[:11])[key])
    audit = covariance_audit(old, 2.)
    np.testing.assert_allclose(audit['physical_process_variance'], .4)
    np.testing.assert_allclose(audit['correlation_eigenvalues'], 1.)
