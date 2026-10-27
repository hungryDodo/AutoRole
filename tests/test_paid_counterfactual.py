import itertools

import numpy as np
import pytest

from autorole.data.paid_counterfactual import replay_actions
from autorole.data.paid_timeline import simulate


def test_onehot_age_weights_and_delay_future_guard():
    p = np.array([[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]])
    mask = np.array([[True, False, False], [False, True, False]])
    result = replay_actions(p, mask, [0, 0, 0], [1, 1, 1])
    assert np.allclose(result["readout"][1], [1 / 3, 2 / 3, 0])
    delayed = replay_actions(p, mask, [1, 1, 1], [1, 1, 1])
    assert np.allclose(delayed["readout"][0], [1 / 3] * 3)


def test_pending_cost_and_actions_are_independent_of_delivery_setting():
    p = np.full((3, 3, 3), 1 / 3); mask = np.array([[True, True, False]] * 3)
    zero = replay_actions(p, mask, [0, 0, 0], [1, 1, 1])
    one = replay_actions(p, mask, [1, 1, 1], [1, 1, 1])
    assert zero["cost"]["membershipchanges"] == one["cost"]["membershipchanges"] == 2
    assert one["cost"]["pending_reports"] == 2
    assert zero["cost"]["selected_windows"] == one["cost"]["selected_windows"] == 6


@pytest.mark.parametrize("budget", [1, 2])
@pytest.mark.parametrize("delay", list(itertools.product((0, 1), repeat=3)))
def test_fixed_action_replay_matches_natural_synthetic_trajectory(budget, delay):
    table = np.array([[[.7, .2, .1], [.1, .8, .1], [.1, .2, .7]]] * 4)
    natural = simulate(lambda tick, ids: table[tick, list(ids)], 4, budget, delay, prior=[1, 1, 1])
    fixed = replay_actions(table, natural["action_mask"], delay, [1, 1, 1])
    assert np.array_equal(fixed["predictions"], natural["predictions"])
    assert np.allclose(fixed["readout"], natural["readout"])
    assert np.array_equal(fixed["cache_source_tick"], natural["cache_source_tick"])


def test_invalid_inputs_reject():
    p = np.full((1, 3, 3), 1 / 3); mask = np.array([[True, False, False]])
    with pytest.raises(ValueError): replay_actions(p, mask.astype(int), [0, 0, 0], [1, 1, 1])
    with pytest.raises(ValueError): replay_actions(p, np.zeros((1, 3), bool), [0, 0, 0], [1, 1, 1])
    with pytest.raises(ValueError): replay_actions(np.full((1, 3, 3), np.nan), mask, [0, 0, 0], [1, 1, 1])
