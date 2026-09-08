import numpy as np
import pytest

from autorole.data.indoor_spatial_calibrated_information import remap_innovations


def test_remapping_preserves_reported_multiset_and_ignores_hidden_values():
    x = np.arange(40, dtype=float).reshape(4, 5, 2)
    mask = np.array([[1, 0, 1, 0, 1]] * 4, dtype=bool)
    original = x.copy()
    expected = remap_innovations(x, mask)
    np.testing.assert_array_equal(expected[:, [0, 2, 4]], x[:, [4, 0, 2]])
    assert np.all(expected[~mask] == 0)
    altered = x.copy()
    altered[~mask] = 1e20
    np.testing.assert_array_equal(expected, remap_innovations(altered, mask))
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(expected[:2], remap_innovations(x[:2], mask[:2]))
    with pytest.raises(ValueError):
        remap_innovations(x, np.ones_like(mask))
