import numpy as np
import pytest

from autorole.data.local_receipt_history import LocalReceiptHistory
from autorole.data.local_action_utility import immediate_action_effects


def setup():
    histories = [LocalReceiptHistory(1, 2) for _ in range(3)]
    for h in histories: h.advance(0, [0.])
    graph = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
    return histories, graph


def decoder(s):
    if s.own_current_known: return s.own_current_value
    if s.received_count: return s.received_tokens[:, :1].mean(0)
    return s.own_prior_value


def test_own_error_reduction_can_harm_team_and_branches_leave_history_unchanged():
    h, g = setup(); values = np.array([[10.], [-10.], [0.]])
    effect = immediate_action_effects(h, 1, values, np.zeros(3, bool), g, decoder)
    np.testing.assert_array_equal(effect[0, :, 0], [100., -300., 0.])
    assert effect[0].mean() < 0  # Clipping at zero would erase the harm label.
    for history in h:
        view = history.decision_view(1)
        assert view.own_age == 1 and view.peer_count == 0
        np.testing.assert_array_equal(view.own_value, [0.])


def test_node_permutation_equivariance_and_unchanged_other_actions():
    h, g = setup(); values = np.array([[3.], [2.], [1.]])
    actions = np.array([False, True, False]); p = np.array([2, 0, 1])
    original = immediate_action_effects(h, 1, values, actions, g, decoder)
    permuted = immediate_action_effects([h[i] for i in p], 1, values[p], actions[p], g[np.ix_(p,p)], decoder)
    np.testing.assert_array_equal(permuted, original[p][:, p])
    assert original[0, 1, 0] == 0  # Receiver already senses: current copy exact.
    assert original[0, 2, 0] == 0  # Outside one hop.


def test_shape_clock_and_nonfinite_guards():
    h, g = setup(); values = np.zeros((3, 1)); actions = np.zeros(3, bool)
    with pytest.raises(ValueError): immediate_action_effects(h, 0, values, actions, g, decoder)
    with pytest.raises(ValueError): immediate_action_effects(h, 1, values + np.nan, actions, g, decoder)
    with pytest.raises(ValueError): immediate_action_effects(h, 1, values, actions.astype(int), g, decoder)
    with pytest.raises(ValueError): immediate_action_effects(h, 1, values, actions, g, lambda _: [np.nan])
