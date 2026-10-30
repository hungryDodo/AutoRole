"""Sourcefree semantic checks for the paid chronological-bin instrument."""
import pytest

from autorole.data.wear_logical import CausalAccelFrontend
from autorole.data.wear_temporal_bins import features_from_snapshot

FAMILIES = ('SUMMARY_PADDED', 'TEMPORAL', 'SORTED')


def snapshot(sequence, mask=None, next_tick=None):
    mask = [True] * len(sequence) if mask is None else mask
    next_tick = len(sequence) if next_tick is None else next_tick
    raw = bytearray(402)
    raw[:2] = next_tick.to_bytes(2, 'little')
    for index, (triple, observed) in enumerate(zip(sequence, mask)):
        slot = (next_tick - len(sequence) + index) % 100
        if observed:
            raw[2 + 3 * slot:5 + 3 * slot] = bytes(v & 255 for v in triple)
            raw[302 + slot] = 1
    return bytes(raw)


def test_real_frontend_reversal_adds_information_beyond_unchanged_summary():
    sequence = [(i - 50, i % 7 - 3, 50 - i) for i in range(100)]
    original, reversal = snapshot(sequence), snapshot(sequence[::-1])
    q18 = []
    for values in (sequence, sequence[::-1]):
        frontend = CausalAccelFrontend()
        for tick, triple in enumerate(values):
            frontend.step(tick, triple)
        q18.append(frontend.features())
    assert q18[0] == q18[1]
    assert sorted(sequence) == sorted(sequence[::-1])
    for family in FAMILIES:
        a, _ = features_from_snapshot(original, family)
        b, _ = features_from_snapshot(reversal, family)
        assert a[:18] == b[:18] == q18[0]
        assert (a == b) == (family != 'TEMPORAL')


def test_unobserved_zero_is_distinct_from_measured_zero():
    zeros = [(0, 0, 0)] * 100
    absent = snapshot(zeros, [False] * 100)
    measured = snapshot(zeros)
    for family in FAMILIES:
        a, _ = features_from_snapshot(absent, family)
        b, _ = features_from_snapshot(measured, family)
        assert a[:18] == [0] * 15 + [0, 127, 0]
        assert b[:18] == [0] * 15 + [127, 0, 127]
        assert a[18:] == [0] * 16
        assert b[18:] == ([0] * 16 if family == 'SUMMARY_PADDED' else [0, 0, 0, 127] * 4)


def test_signed_half_ties_and_empty_bins_without_imputation():
    sequence = [(1, -1, 127), (0, 0, 127)] + [(0, 0, 0)] * 98
    q, _ = features_from_snapshot(snapshot(sequence, [True, True] + [False] * 98), 'TEMPORAL')
    assert q[18:] == [1, -1, 127, 10] + [0] * 12


def test_ring_translation_does_not_expose_absolute_tick():
    values = [(i - 50, 50 - i, i % 9) for i in range(100)]
    mask = [i % 10 == 9 for i in range(100)]
    for family in FAMILIES:
        a, ca = features_from_snapshot(snapshot(values, mask, 100), family)
        b, cb = features_from_snapshot(snapshot(values, mask, 9999), family)
        assert a == b and ca == cb


def test_warmup_is_right_aligned_in_relative_window():
    q, _ = features_from_snapshot(snapshot([(127, -127, 0)]), 'TEMPORAL')
    assert q[:3] == [127, -127, 0]
    assert q[18:] == [0] * 12 + [127, -127, 0, 5]


def test_terminal_snapshot_count65535_is_valid_but_next_step_is_not():
    frontend = CausalAccelFrontend()
    for tick in range(65535):
        frontend.step(tick, (7, -8, 9))
    state = frontend.snapshot()
    assert int.from_bytes(state[:2], 'little') == 65535
    for family in FAMILIES:
        q, _ = features_from_snapshot(state, family)
        assert q[:18] == frontend.features()
    with pytest.raises(ValueError):
        frontend.step(65535, (7, -8, 9))
    assert frontend.snapshot() == state


def test_new_transform_costs_have_explicit_scope():
    state = snapshot([(7, -7, 0)] * 100)
    common = dict(feature_stores=16, serialized_state_bytes=402)
    expected = {
        'SUMMARY_PADDED': dict(slot_visits=0, axis_sum_additions=0, valid_count_additions=0, integer_divisions=0,
                              tuple_comparisons=0, axis_comparisons=0, tuple_copies=0, scratch_payload_bytes=0),
        'TEMPORAL': dict(slot_visits=100, axis_sum_additions=300, valid_count_additions=100, integer_divisions=16,
                         tuple_comparisons=0, axis_comparisons=0, tuple_copies=0, scratch_payload_bytes=112),
        'SORTED': dict(slot_visits=200, axis_sum_additions=300, valid_count_additions=100, integer_divisions=16,
                       tuple_comparisons=99, axis_comparisons=297, tuple_copies=298, scratch_payload_bytes=415),
    }
    for family in FAMILIES:
        original = bytes(state)
        _, cost = features_from_snapshot(state, family)
        assert cost == dict(expected[family], **common)
        assert state == original


def test_noncanonical_snapshots_are_rejected():
    good = bytearray(snapshot([(1, 2, 3)] * 100))
    cases = [bytes(good[:-1]), bytes(good) + b'\0']
    for offset, value in ((2, 128), (302, 2)):
        mutated = good.copy()
        mutated[offset] = value
        cases.append(bytes(mutated))
    invalid_payload = good.copy()
    invalid_payload[302] = 0
    cases.append(bytes(invalid_payload))
    unfilled = bytearray(snapshot([(1, 2, 3)]))
    unfilled[302 + 5] = 1
    cases.append(bytes(unfilled))
    for state in cases:
        with pytest.raises((ValueError, TypeError)):
            features_from_snapshot(state, 'TEMPORAL')
    with pytest.raises((ValueError, TypeError)):
        features_from_snapshot(bytes(good), 'UNKNOWN')
