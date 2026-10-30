import numpy as np
import pytest
import struct
import subprocess

from autorole.data.wear_lag import COST_FIELDS, FAMILIES, LAGS, features_from_snapshot, pack_from_snapshot
from autorole.data.wear_logical import CausalAccelFrontend


def snapshot(rows, *, start=0):
    frontend = CausalAccelFrontend()
    for tick, value in enumerate(rows):
        frontend.step(tick, (0, 0, 0) if value is None else value, observed=value is not None,
                      reset=tick == 0 and start == 0)
    return frontend.snapshot()


def test_joint_schema_family_isolation_and_declared_costs():
    state = snapshot([(i - 50, 0, 0) if i % 3 else None for i in range(100)])
    joint, cost = pack_from_snapshot(state)
    assert joint.dtype == np.int8 and joint.shape == (30,)
    assert tuple(cost) == COST_FIELDS and cost["input_byte_reads"] == 402
    chrono, chrono_cost = features_from_snapshot(state, "CHRONOLOGICAL")
    ordered, ordered_cost = features_from_snapshot(state, "SORTED_VALUES")
    base, base_cost = features_from_snapshot(state, "BASE_PADDED")
    assert np.array_equal(chrono, np.r_[joint[:15], joint[15:20], joint[25:]])
    assert np.array_equal(ordered, np.r_[joint[:15], joint[20:25], joint[25:]])
    assert np.array_equal(base, np.r_[joint[:15], np.zeros(5, dtype=np.int8), joint[25:]])
    assert chrono_cost["selected_byte_stores"] == ordered_cost["selected_byte_stores"] == base_cost["selected_byte_stores"] == 25
    assert base_cost["base_zero_stores"] == 5


def test_rms_uses_logical_lag_and_rounding_boundary():
    # Alternating endpoints at lag 10: each valid pair has squared norm 4,
    # yielding sqrt(4/12) then the exact half-up threshold increment to one.
    state = snapshot([(0, 0, 0) if i % 20 < 10 else (2, 0, 0) for i in range(100)])
    joint, _ = pack_from_snapshot(state)
    assert joint[15] == 1
    gapped = snapshot([(0, 0, 0) if i in (0, 10) else None for i in range(100)])
    gap_joint, _ = pack_from_snapshot(gapped)
    assert gap_joint[15] == 0 and gap_joint[25] == 1


def test_one_observed_zero_has_frozen_common_counter_equations():
    joint, cost = pack_from_snapshot(snapshot([(0, 0, 0)]))
    assert joint.shape == (30,)
    assert cost["common_reads"] == 103
    assert cost["common_accumulations"] == 10
    assert cost["common_multiplications"] == 9
    assert cost["common_quotients"] == 15
    assert cost["common_range_comparisons"] == 6
    assert cost["joint_byte_stores"] == 30


def test_invalid_snapshot_and_family_rejected_without_partial_result():
    with pytest.raises(ValueError):
        pack_from_snapshot(b"\0" * 401)
    valid = snapshot([None] * 3)
    with pytest.raises(ValueError):
        features_from_snapshot(valid, "wrong")
    assert LAGS == (10, 20, 30, 40, 50)
    assert FAMILIES == ("CHRONOLOGICAL", "SORTED_VALUES", "BASE_PADDED")


def test_strict_c_cli_all_payloads_and_paid_counters(tmp_path):
    binary = tmp_path / "lag_pack"
    subprocess.run(["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                    "src/autorole/models/wear_lag_pack.c", "-o", str(binary)], check=True)
    states = [snapshot([]), snapshot([(0, 0, 0)]),
              snapshot([(-127, 127, 0)] * 50 + [(127, -127, 0)] * 50)]
    incoming = tmp_path / "input"
    incoming.write_bytes(b"".join(states))
    for family in (None, *FAMILIES):
        outgoing = tmp_path / (family or "JOINT")
        command = [str(binary), str(incoming), str(outgoing)] + ([family] if family else [])
        subprocess.run(command, check=True)
        payload = 25 if family else 30
        width = payload + 8 * len(COST_FIELDS)
        wire = outgoing.read_bytes()
        assert len(wire) == width * len(states)
        for i, state in enumerate(states):
            expected, cost = features_from_snapshot(state, family) if family else pack_from_snapshot(state)
            record = wire[i * width:(i + 1) * width]
            assert record[:payload] == expected.tobytes()
            assert struct.unpack("<" + "Q" * len(COST_FIELDS), record[payload:]) == tuple(cost[k] for k in COST_FIELDS)
