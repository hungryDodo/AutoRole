"""Semantic and independent-C parity coverage for waveform snapshot packing."""
from __future__ import annotations

import struct
import subprocess

import numpy as np
import pytest

from autorole.data.wear_waveform import COST_FIELDS, views_from_snapshot


def snapshot(values, observed=None, next_tick=None):
    observed = [True] * len(values) if observed is None else observed
    next_tick = len(values) if next_tick is None else next_tick
    raw = bytearray(402); raw[:2] = next_tick.to_bytes(2, "little")
    for index, (triple, present) in enumerate(zip(values, observed)):
        if present:
            slot = (next_tick - len(values) + index) % 100
            raw[2 + 3 * slot:5 + 3 * slot] = bytes(value & 255 for value in triple)
            raw[302 + slot] = 1
    return bytes(raw)


def test_empty_gaps_and_observed_zero_are_distinct():
    absent, measured = snapshot([(0, 0, 0)] * 100, [False] * 100), snapshot([(0, 0, 0)] * 100)
    for state, mask in ((absent, 0), (measured, 127)):
        chrono, sorted_values, costs = views_from_snapshot(state)
        assert chrono.dtype == sorted_values.dtype == np.int8
        assert chrono.shape == sorted_values.shape == (100, 4)
        assert np.all(chrono[:, :3] == 0) and np.all(sorted_values[:, :3] == 0)
        assert np.all(chrono[:, 3] == mask) and np.all(sorted_values[:, 3] == mask)
        assert costs["view_byte_stores"] == 800 + (300 if mask else 0)


def test_right_alignment_sort_stability_and_signed_order():
    values = [(1, 2, 3), (-1, 5, 0), (-1, 5, 0), (-1, 4, 127), (1, -2, 0)]
    chrono, sorted_values, costs = views_from_snapshot(snapshot(values, [True, False, True, True, True]))
    assert chrono[:95].tolist() == [[0, 0, 0, 0]] * 95
    assert chrono[95:].tolist() == [[1, 2, 3, 127], [0, 0, 0, 0], [-1, 5, 0, 127], [-1, 4, 127, 127], [1, -2, 0, 127]]
    assert sorted_values[95:].tolist() == [[-1, 4, 127, 127], [0, 0, 0, 0], [-1, 5, 0, 127], [1, -2, 0, 127], [1, 2, 3, 127]]
    assert costs["tuple_copies"] == 4 * 4 - 2 + 4
    assert costs["valid_count_additions"] == 4


def test_reversal_changes_chronological_not_sorted_and_wrap_reset_snapshots_match():
    values = [(index - 50, 50 - index, index % 3 - 1) for index in range(100)]
    forward = views_from_snapshot(snapshot(values))
    backward = views_from_snapshot(snapshot(values[::-1]))
    assert not np.array_equal(forward[0], backward[0])
    assert np.array_equal(forward[1], backward[1])
    assert all(np.array_equal(left, right) for left, right in zip(views_from_snapshot(snapshot(values, next_tick=100)), views_from_snapshot(snapshot(values, next_tick=65535))) if not isinstance(left, dict))
    assert views_from_snapshot(snapshot(values, next_tick=100))[2] == views_from_snapshot(snapshot(values, next_tick=65535))[2]
    # A reset serializes a new, short episode: retained samples remain right-aligned.
    reset_chrono, reset_sorted, reset_cost = views_from_snapshot(snapshot([(7, -8, 9)], next_tick=1))
    assert reset_chrono[-1].tolist() == reset_sorted[-1].tolist() == [7, -8, 9, 127]
    assert not reset_chrono[:-1].any() and reset_cost["valid_count_additions"] == 1


@pytest.mark.parametrize("change", [lambda raw: raw[:-1], lambda raw: raw + b"x", lambda raw: raw[:2] + bytes([128]) + raw[3:], lambda raw: raw[:302] + bytes([2]) + raw[303:]])
def test_malformed_snapshots_are_rejected(change):
    with pytest.raises(ValueError):
        views_from_snapshot(change(snapshot([(1, 2, 3)])))


def test_c_packer_matches_python_records(tmp_path):
    source = "src/autorole/models/wear_waveform_pack.c"; binary = tmp_path / "packer"
    subprocess.run(["cc", "-std=c99", "-O2", source, "-o", str(binary)], check=True)
    states = [snapshot([]), snapshot([(0, 0, 0)]), snapshot([(-1, 0, 1), (-1, 0, 1), (127, -127, 0)], [True, False, True], 65535)]
    incoming, outgoing = tmp_path / "in", tmp_path / "out"; incoming.write_bytes(b"".join(states))
    subprocess.run([str(binary), str(incoming), str(outgoing)], check=True)
    wire = outgoing.read_bytes(); assert len(wire) == 864 * len(states)
    for index, state in enumerate(states):
        chrono, sorted_values, costs = views_from_snapshot(state); record = wire[864 * index:864 * (index + 1)]
        assert record[:400] == chrono.tobytes() and record[400:800] == sorted_values.tobytes()
        assert struct.unpack("<8Q", record[800:]) == tuple(costs[field] for field in COST_FIELDS)


def test_c_packer_rejects_truncated_stream(tmp_path):
    binary = tmp_path / "packer"; source = "src/autorole/models/wear_waveform_pack.c"
    subprocess.run(["cc", "-std=c99", "-O2", source, "-o", str(binary)], check=True)
    incoming, outgoing = tmp_path / "in", tmp_path / "out"
    incoming.write_bytes(snapshot([]) + b"x")
    assert subprocess.run([str(binary), str(incoming), str(outgoing)]).returncode != 0
