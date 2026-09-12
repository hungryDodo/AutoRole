import numpy as np
import pytest

from autorole.data.local_observer_sequence import observer_snapshots, sample_window_starts


def test_hidden_values_and_future_cannot_enter_features():
    values = np.arange(24., dtype=float).reshape(4, 3, 2)
    sensed = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 0], [1, 0, 1]], dtype=bool)
    received = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 1]], dtype=bool)
    original = observer_snapshots(values, sensed, received, observer=0, max_sources=2)
    visible = received.copy()
    visible[:, 0] |= sensed[:, 0]
    hidden = values.copy()
    hidden[~visible] = np.nan
    replay = observer_snapshots(hidden, sensed, received, observer=0, max_sources=2)
    for left, right in zip(original, replay):
        np.testing.assert_array_equal(left.tokens, right.tokens)
        np.testing.assert_array_equal(left.own_prior_value, right.own_prior_value)
        np.testing.assert_array_equal(left.own_current_value, right.own_current_value)
    hidden[3] = 9999
    changed = observer_snapshots(hidden, sensed, received, observer=0, max_sources=2)
    for left, right in zip(original[:3], changed[:3]):
        np.testing.assert_array_equal(left.tokens, right.tokens)
        np.testing.assert_array_equal(left.own_prior_value, right.own_prior_value)
    assert original[0].count == 0  # Own receipt is not a second peer token.
    assert not original[0].own_prior_known
    assert original[2].own_prior_age == 2 and original[2].count == 0


def test_phase_calls_reset_and_origin_permutation_preserves_tokens():
    values = np.arange(12.).reshape(4, 3, 1)
    sensed = np.ones((4, 3), dtype=bool)
    received = sensed.copy()
    left = observer_snapshots(values, sensed, received, observer=0, max_sources=2)
    order = np.array([2, 0, 1])
    right = observer_snapshots(values[:, order], sensed[:, order], received[:, order], observer=1, max_sources=2)
    for a, b in zip(left, right):
        np.testing.assert_array_equal(a.tokens, b.tokens[::-1])
        np.testing.assert_array_equal(a.own_prior_value, b.own_prior_value)
    fresh = observer_snapshots(values[2:], sensed[2:], received[2:], observer=0, max_sources=2)
    assert not fresh[0].own_prior_known and np.all(fresh[0].tokens[:, -1] == 0)


def test_invalid_delivery_and_window_boundaries():
    with pytest.raises(ValueError, match='unsensed'):
        observer_snapshots(np.zeros((1, 2, 1)), np.zeros((1, 2), dtype=bool),
                           np.ones((1, 2), dtype=bool), observer=0, max_sources=2)
    starts = sample_window_starts(9, burnin=2, loss_steps=3, count=100, seed=17)
    assert starts.min() == 0 and starts.max() == 4
    np.testing.assert_array_equal(starts, sample_window_starts(9, burnin=2, loss_steps=3, count=100, seed=17))
    assert np.all(sample_window_starts(5, burnin=2, loss_steps=3, count=4, seed=17) == 0)
    with pytest.raises(ValueError):
        sample_window_starts(4, burnin=2, loss_steps=3, count=1, seed=17)
