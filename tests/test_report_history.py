"""Synthetic contract tests for fixed-schedule paid-report history."""
from __future__ import annotations

import numpy as np
import pytest

from autorole.models.report_history import report_history_features


def _inputs():
    hard = np.zeros((180, 3), dtype=np.int64)
    mask = np.tile([True, True, False], (180, 1))
    return hard, mask


def test_phase_order_has_current_delay_zero_and_previous_delay_one():
    hard, mask = _inputs()
    hard[:2] = [[1, 2, 0], [2, 1, 0]]
    out = report_history_features(hard, mask, np.array([0, 1, 0]))
    assert out["latest_source_tick"][:2].tolist() == [[0, -1, -1], [1, 0, -1]]
    assert out["features"][0, :3].tolist() == [0.0, 1.0, 0.0]
    assert out["features"][1, 10:13].tolist() == [0.0, 0.0, 1.0]


def test_new_arrivals_shift_cache_but_stable_cache_does_not_repeat():
    hard, mask = _inputs()
    mask[1:, 0] = False; mask[1:, 2] = True
    hard[0, 0] = 1
    out = report_history_features(hard, mask, np.array([0, 0, 0]))
    assert out["assimilations"][:3, 0].tolist() == [True, False, False]
    assert out["previous_source_tick"][:3, 0].tolist() == [-1, -1, -1]
    mask[1, 0] = True; mask[1, 2] = False; hard[1, 0] = 1
    again = report_history_features(hard, mask, np.array([0, 0, 0]))
    assert again["previous_source_tick"][1, 0] == 0


def test_terminal_delayed_packet_remains_pending():
    hard, mask = _inputs()
    out = report_history_features(hard, mask, np.array([0, 1, 0]))
    assert out["counts"] == {"selected": 360, "delivered": 359, "pending": 1}


def test_unselected_and_future_hard_values_do_not_change_available_features():
    hard, mask = _inputs()
    base = report_history_features(hard, mask, np.array([0, 0, 0]))
    poisoned = hard.copy(); poisoned[:, 2] = 2; poisoned[2:, :2] = 1
    changed = report_history_features(poisoned, mask, np.array([0, 0, 0]))
    assert np.array_equal(base["features"][:2], changed["features"][:2])


def test_value_cut_zeros_only_previous_onehots():
    hard, mask = _inputs()
    hard[0, :2] = [1, 2]
    full = report_history_features(hard, mask, np.array([0, 0, 0]))
    cut = report_history_features(hard, mask, np.array([0, 0, 0]), value_history=False)
    previous = np.array([3, 4, 5, 13, 14, 15, 23, 24, 25])
    kept = np.ones(30, dtype=bool); kept[previous] = False
    assert np.array_equal(full["features"][:, kept], cut["features"][:, kept])
    assert not cut["features"][:, previous].any()
    assert np.array_equal(full["latest_source_tick"], cut["latest_source_tick"])


def test_node_permutation_reorders_only_feature_blocks_and_node_traces():
    hard = (np.arange(540).reshape(180, 3) % 3).astype(np.int64)
    mask = np.tile([True, False, True], (180, 1)); delays = np.array([1, 0, 0])
    perm = np.array([2, 0, 1])
    original = report_history_features(hard, mask, delays)
    shuffled = report_history_features(hard[:, perm], mask[:, perm], delays[perm])
    assert np.array_equal(shuffled["features"].reshape(180, 3, 10), original["features"].reshape(180, 3, 10)[:, perm])
    for key in ("latest_source_tick", "previous_source_tick", "assimilations"):
        assert np.array_equal(shuffled[key], original[key][:, perm])


def test_calls_reset_history_and_do_not_mutate_inputs():
    hard, mask = _inputs(); delays = np.array([0, 1, 0])
    before = (hard.copy(), mask.copy(), delays.copy())
    first = report_history_features(hard, mask, delays)
    second = report_history_features(hard, mask, delays)
    assert np.array_equal(first["features"], second["features"])
    assert all(np.array_equal(a, b) for a, b in zip((hard, mask, delays), before))


@pytest.mark.parametrize("hard,mask,delays", [
    (np.zeros((179, 3), int), np.ones((179, 3), bool), np.zeros(3, int)),
    (np.zeros((180, 3), float), np.tile([True, True, False], (180, 1)), np.zeros(3, int)),
    (np.zeros((180, 3), int), np.ones((180, 3), int), np.zeros(3, int)),
    (np.zeros((180, 3), int), np.tile([True, False, False], (180, 1)), np.zeros(3, int)),
    (np.zeros((180, 3), int), np.tile([True, True, False], (180, 1)), np.array([0, 2, 0])),
])
def test_invalid_inputs_are_rejected(hard, mask, delays):
    with pytest.raises(ValueError):
        report_history_features(hard, mask, delays)
