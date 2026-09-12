from __future__ import annotations

import numpy as np
import pytest

from autorole.data.local_receipt_history import LocalReceiptHistory


def test_decision_view_empty_history_reset_and_repeated_peek() -> None:
    history = LocalReceiptHistory(payload_dim=2, max_sources=2)
    first = history.decision_view(0)
    repeated = history.decision_view(0)
    assert first.step == repeated.step == 0
    assert not first.own_known and first.own_age == 0
    np.testing.assert_array_equal(first.own_value, [0.0, 0.0])
    assert first.peer_count == 0
    assert first.peer_tokens.shape == (0, 3)

    history.advance(0, [1.0, 2.0], [("a", [3.0, 4.0])])
    later = history.decision_view(5)
    assert later.own_known and later.own_age == 5
    np.testing.assert_array_equal(later.own_value, [1.0, 2.0])
    np.testing.assert_array_equal(later.peer_tokens, [[3.0, 4.0, 5.0]])


def test_decision_view_is_nonmutating_copied_and_rejects_committed_step() -> None:
    history = LocalReceiptHistory(1, 1)
    history.advance(2, [4.0], [("a", [7.0])])
    view = history.decision_view(3)
    view.own_value[0] = view.peer_tokens[0, 0] = -1.0
    unchanged = history.decision_view(3)
    np.testing.assert_array_equal(unchanged.own_value, [4.0])
    np.testing.assert_array_equal(unchanged.peer_tokens, [[7.0, 1.0]])
    for invalid_step in (-1, True):
        with pytest.raises(ValueError):
            history.decision_view(invalid_step)
    np.testing.assert_array_equal(history.decision_view(3).peer_tokens, [[7.0, 1.0]])
    with pytest.raises(ValueError, match="strictly increasing"):
        history.decision_view(2)
    assert history.advance(3, received=[("a", [8.0])]).tokens[0, 1] == 7.0
    with pytest.raises(ValueError, match="strictly increasing"):
        history.decision_view(3)


def test_decision_view_does_not_advance_the_committed_clock() -> None:
    history = LocalReceiptHistory(1, 1)
    history.advance(0, [4.0], [("a", [7.0])])
    far_future = history.decision_view(100)
    assert far_future.own_age == far_future.peer_tokens[0, 1] == 100
    # The peer age is measured from local delivery time, and peeking did not commit 100.
    frame = history.advance(3, received=[("a", [8.0])])
    assert frame.own_prior_age == 3
    np.testing.assert_array_equal(frame.tokens, [[8.0, 7.0, 3.0, 1.0]])


def test_decision_view_is_insertion_order_equivariant_and_origin_free() -> None:
    left = LocalReceiptHistory(1, 2)
    right = LocalReceiptHistory(1, 2)
    left.advance(0, received=[("x", [1.0]), ("y", [2.0])])
    right.advance(0, received=[("beta", [2.0]), ("alpha", [1.0])])
    np.testing.assert_array_equal(left.decision_view(4).peer_tokens, [[1.0, 4.0], [2.0, 4.0]])
    np.testing.assert_array_equal(
        left.decision_view(4).peer_tokens, right.decision_view(4).peer_tokens[::-1]
    )


def test_decision_view_has_no_current_or_future_input_channel() -> None:
    left = LocalReceiptHistory(1, 1)
    right = LocalReceiptHistory(1, 1)
    left.advance(0, [1.0], [("a", [2.0])])
    right.advance(0, [1.0], [("renamed", [2.0])])

    # Different observations planned for step 5 cannot affect the pre-observation view.
    np.testing.assert_array_equal(left.decision_view(5).own_value, right.decision_view(5).own_value)
    np.testing.assert_array_equal(left.decision_view(5).peer_tokens, right.decision_view(5).peer_tokens)
    left.advance(5, [10.0], [("a", [20.0])])
    right.advance(5, [11.0], [("renamed", [21.0])])
    assert left.decision_view(6).own_value[0] != right.decision_view(6).own_value[0]
    assert left.decision_view(6).peer_tokens[0, 0] != right.decision_view(6).peer_tokens[0, 0]


def test_empty_history_and_analytical_ages_are_causal() -> None:
    history = LocalReceiptHistory(payload_dim=2, max_sources=2)
    first = history.advance(0)
    assert not first.own_prior_known and first.own_prior_age == 0
    assert not first.own_current_known
    np.testing.assert_array_equal(first.own_prior_value, [0.0, 0.0])
    assert first.received_tokens.shape == (0, 6)

    second = history.advance(3, [1.0, 2.0], [("a", [5.0, 6.0])])
    assert not second.own_prior_known
    np.testing.assert_array_equal(second.received_tokens[0], [5, 6, 0, 0, 0, 0])
    third = history.advance(8, None, [("a", [7.0, 9.0])])
    assert third.own_prior_known and third.own_prior_age == 5
    np.testing.assert_array_equal(third.own_prior_value, [1.0, 2.0])
    np.testing.assert_array_equal(third.received_tokens[0], [7, 9, 5, 6, 5, 1])


def test_duplicate_invalid_and_invalid_step_leave_state_unchanged() -> None:
    history = LocalReceiptHistory(1, 2)
    history.advance(2, [4.0], [("a", [1.0])])
    invalid_calls = (
        lambda: history.advance(3, received=[("a", [2.0]), ("a", [3.0])]),
        lambda: history.advance(3, received=[("b", [np.nan])]),
        lambda: history.advance(3, received=[("b", [1.0, 2.0])]),
        lambda: history.advance(3, received=[(None, [2.0])]),
        lambda: history.advance(2, received=[]),
    )
    for call in invalid_calls:
        with pytest.raises(ValueError):
            call()
    later = history.advance(5, received=[("a", [8.0])])
    assert later.own_prior_known and later.own_prior_age == 3
    np.testing.assert_array_equal(later.received_tokens, [[8, 1, 3, 1]])


def test_tokens_are_permutation_equivariant_and_origin_relabel_invariant() -> None:
    left = LocalReceiptHistory(1, 3)
    right = LocalReceiptHistory(1, 3)
    left.advance(0, received=[("x", [1.0]), ("y", [2.0])])
    right.advance(0, received=[("alpha", [1.0]), ("beta", [2.0])])
    left_frame = left.advance(4, received=[("y", [20.0]), ("x", [10.0])])
    right_frame = right.advance(4, received=[("alpha", [10.0]), ("beta", [20.0])])
    np.testing.assert_array_equal(left_frame.tokens, right_frame.tokens[::-1])
    np.testing.assert_array_equal(left_frame.tokens, [[20, 2, 4, 1], [10, 1, 4, 1]])


def test_prefix_equivalence_no_privileged_bootstrap_and_capacity_guard() -> None:
    prefix = [(0, [1.0], [("a", [3.0])]), (2, None, []), (7, [8.0], [("a", [4.0])])]
    whole = LocalReceiptHistory(1, 1)
    frames = [whole.advance(*row) for row in prefix]
    replay = LocalReceiptHistory(1, 1)
    for row in prefix[:-1]:
        replay.advance(*row)
    final = replay.advance(*prefix[-1])
    np.testing.assert_array_equal(frames[-1].tokens, final.tokens)
    assert frames[-1].own_prior_age == final.own_prior_age == 7

    empty = LocalReceiptHistory(1, 1).advance(10)
    assert not empty.own_prior_known and empty.received_count == 0
    limited = LocalReceiptHistory(1, 1)
    limited.advance(0, received=[("a", [1.0])])
    with pytest.raises(ValueError, match="max_sources"):
        limited.advance(1, received=[("b", [2.0])])
    assert limited.advance(2, received=[("a", [3.0])]).tokens[0, 1] == 1.0


def test_values_and_outputs_do_not_alias_caller_or_history_state() -> None:
    own = np.asarray([1.0])
    payload = np.asarray([2.0])
    history = LocalReceiptHistory(1, 1)
    frame = history.advance(0, own, [("a", payload)])
    own[0] = payload[0] = 99.0
    frame.own_current_value[0] = frame.tokens[0, 0] = -1.0
    later = history.advance(1, received=[("a", [3.0])])
    np.testing.assert_array_equal(later.own_prior_value, [1.0])
    np.testing.assert_array_equal(later.tokens, [[3.0, 2.0, 1.0, 1.0]])


def test_complex_payload_is_rejected_without_silently_dropping_information() -> None:
    history = LocalReceiptHistory(1, 1)
    with pytest.raises(ValueError):
        history.advance(0, received=[('a', np.array([1 + 2j]))])
    assert not history.advance(0).own_prior_known


def test_observed_zero_differs_from_never_observed_placeholder() -> None:
    history = LocalReceiptHistory(1, 1)
    seen = history.advance(0, [0.], [('a', [0.])])
    assert seen.own_current_known and not seen.own_prior_known
    later = history.advance(2, received=[('a', [0.])])
    assert later.own_prior_known and later.own_prior_age == 2
    np.testing.assert_array_equal(later.tokens, [[0., 0., 2., 1.]])
