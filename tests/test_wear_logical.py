"""Frozen SOURCEFREE qualification of the causal WEAR integer frontend."""
from __future__ import annotations

import math
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from autorole.data.wear_logical import (CausalAccelFrontend, WEAR_DECLARED_HEADER,
                                        quantize_raw_g, round_div_half_away,
                                        select_node_axes, validate_wear_header)

ROOT = Path(__file__).resolve().parents[1]
C_SOURCE = ROOT / "src/autorole/models/wear_frontend.c"
NODES = ("right_arm", "right_leg", "left_leg", "left_arm")


def _evidence_path(tmp_path, name):
    """Use the owner-provided fresh evidence directory, exclusively, when set."""
    target = Path(os.environ.get("AUTOROLE_WEAR_TEST_EVIDENCE_DIR", tmp_path))
    target.mkdir(parents=True, exist_ok=True)
    return target / name


def _write_exclusive(path, data):
    with path.open("xb") as handle:
        handle.write(data)


def _rdiv(numerator, denominator):
    assert denominator > 0
    result = (abs(numerator) * 2 + denominator) // (2 * denominator)
    return result if numerator >= 0 else -result


def _oracle(rows):
    """Direct formula oracle over only the final 100 logical rows."""
    rows = rows[-100:]
    observed = [(tick, code) for tick, code in rows if code is not None]
    n = len(observed)
    if not n:
        return [0] * 15 + [0, 127, 0]
    output = []
    for kind in range(5):
        for axis in range(3):
            values = [code[axis] for _, code in observed]
            if kind == 0: output.append(_rdiv(sum(values), n))
            elif kind == 1: output.append(_rdiv(sum(map(abs, values)), n))
            elif kind == 2: output.append(_rdiv(sum(value * value for value in values), 127 * n))
            elif kind == 3: output.append(_rdiv(max(values) - min(values), 2))
            else:
                output.append(_rdiv(sum(abs(b - a) for a, b in zip(values, values[1:])), 2 * (n - 1)) if n > 1 else 0)
    first, last = observed[0][0], observed[-1][0]
    return output + [_rdiv(127 * n, 100), _rdiv(127 * (rows[-1][0] - last), 99),
                     _rdiv(127 * (last - first), 99) if n > 1 else 0]


def _event(node, global_tick):
    return (global_tick if global_tick < 1000 else global_tick - 1000,
            tuple(((37 * global_tick + 19 * axis + 23 * node + 11) % 255) - 127 for axis in range(3)),
            global_tick % 31 < 17 or global_tick % 10 == 0, global_tick in (0, 1000))


def _record(frontend):
    return bytes(value & 255 for value in frontend.features()) + frontend.snapshot() + struct.pack("<6Q", *frontend.costs)


def test_declared_header_and_node_axis_selection_excludes_metadata_and_label():
    assert WEAR_DECLARED_HEADER == ("sbj_id", "right_arm_acc_x", "right_arm_acc_y", "right_arm_acc_z",
                                    "right_leg_acc_x", "right_leg_acc_y", "right_leg_acc_z",
                                    "left_leg_acc_x", "left_leg_acc_y", "left_leg_acc_z",
                                    "left_arm_acc_x", "left_arm_acc_y", "left_arm_acc_z", "label")
    validate_wear_header(WEAR_DECLARED_HEADER)
    poison = ["metadata", 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, "label"]
    for node, expected in zip(NODES, ((1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12))):
        assert select_node_axes(WEAR_DECLARED_HEADER, poison, node) == expected
    for bad in (WEAR_DECLARED_HEADER[:-1], tuple(reversed(WEAR_DECLARED_HEADER)),
                WEAR_DECLARED_HEADER[:1] + ("sbj_id",) + WEAR_DECLARED_HEADER[2:]):
        with pytest.raises(ValueError): validate_wear_header(bad)
    with pytest.raises(ValueError): select_node_axes(WEAR_DECLARED_HEADER, poison, "sbj_id")


def test_quantizer_and_signed_divider_have_finite_tie_and_saturation_oracles():
    assert [round_div_half_away(value, 2) for value in (-5, -3, -1, 1, 3, 5)] == [-3, -2, -1, 1, 2, 3]
    assert [quantize_raw_g(value) for value in (-1e300, -16., -8., 8., 16., 1e300, 4 / 127, -4 / 127, 3 / 127, -3 / 127)] == [-127, -127, -127, 127, 127, 127, 1, -1, 0, 0]
    for bad in (math.nan, math.inf, -math.inf, "bad"):
        with pytest.raises(ValueError): quantize_raw_g(bad)


def test_empty_constant_masked_poison_eviction_prefix_reset_and_invalid_guards():
    frontend = CausalAccelFrontend()
    assert frontend.features() == [0] * 15 + [0, 127, 0] and len(frontend.snapshot()) == 402
    assert frontend.costs == (0, 0, 402, 0, 0, 0)
    frontend.step(0, ("poison", -999, 999), observed=False, reset=True)
    assert frontend.features() == [0] * 15 + [0, 127, 0]
    frontend.step(1, (0, 0, 0)); frontend.step(2, (7, -7, 7))
    assert frontend.features() == _oracle([(0, None), (1, (0, 0, 0)), (2, (7, -7, 7))])
    before_snapshot = frontend.snapshot()
    before_costs = frontend.costs
    for tick, codes in ((4, (1, 2, 3)), (3, (128, 0, 0)), (3, (-128, 0, 0)), (3, (1, 2)), (3, (1.5, 0, 0))):
        with pytest.raises(ValueError): frontend.step(tick, codes)
        assert frontend.snapshot() == before_snapshot and frontend.costs == before_costs
    for tick, codes in ((1, (1, 2, 3)), (0, (128, 0, 0))):
        with pytest.raises(ValueError): frontend.step(tick, codes, reset=True)
        assert frontend.snapshot() == before_snapshot and frontend.costs == before_costs
    frontend.step(0, (9, 9, 9), reset=True)
    assert frontend.features() == _oracle([(0, (9, 9, 9))])
    assert frontend.costs == (3, 16, 1206, 5, 9, 3)
    evict, rows = CausalAccelFrontend(), []
    for tick in range(101):
        code = (tick - 50, 0, 50 - tick); evict.step(tick, code, reset=(tick == 0)); rows.append((tick, code))
    assert evict.features() == _oracle(rows)
    prefix, extended = CausalAccelFrontend(), CausalAccelFrontend()
    for tick in range(100):
        event = _event(0, tick)
        prefix.step(*event[:2], observed=event[2], reset=event[3])
        extended.step(*event[:2], observed=event[2], reset=event[3])
    frozen = (prefix.features(), prefix.snapshot())
    for tick in range(100, 240):
        event = _event(0, tick); extended.step(*event[:2], observed=event[2], reset=event[3])
    assert (prefix.features(), prefix.snapshot()) == frozen
    isolated = CausalAccelFrontend()
    isolated.step(0, (1, 2, 3), reset=True); isolated.step(1, (4, 5, 6))
    isolated.step(0, (7, 8, 9), reset=True)
    fresh = CausalAccelFrontend(); fresh.step(0, (7, 8, 9), reset=True)
    assert (isolated.features(), isolated.snapshot()) == (fresh.features(), fresh.snapshot())


def test_frozen_four_node_1200_fixture_feature_snapshot_and_cost_oracles():
    for node in range(4):
        frontend, rows = CausalAccelFrontend(), []
        expected_squares = expected_pairs = 0
        for global_tick in range(1200):
            tick, code, observed, reset = _event(node, global_tick)
            if reset: rows = []
            frontend.step(tick, code, observed=observed, reset=reset)
            rows.append((tick, code if observed else None))
            assert frontend.features() == _oracle(rows)
            n = sum(value is not None for _, value in rows[-100:])
            expected_squares += 3 * n
            expected_pairs += 3 * max(n - 1, 0)
            assert len(frontend.snapshot()) == 402
        observed_total = sum(_event(node, tick)[2] for tick in range(1200))
        expected_scans = sum(min((tick if tick < 1000 else tick - 1000) + 1, 100) for tick in range(1200))
        assert frontend.costs[:4] == (observed_total, 4800, 1206, expected_scans)
        assert frontend.costs[4:] == (expected_squares, expected_pairs)


def test_c_cli_every_record_exact_and_malformed_inputs_rejected(tmp_path):
    binary = tmp_path / "wear_frontend"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(C_SOURCE), "-o", str(binary)], check=True, timeout=10)
    packed = b""
    for node in range(4):
        events = [_event(node, tick) for tick in range(1200)]
        packed = b"".join(bytes([int(observed) | (int(reset) << 1)]) + struct.pack("bbb", *codes)
                          for _, codes, observed, reset in events)
        input_path = _evidence_path(tmp_path, f"wear_fixture_node{node}_events.bin")
        output_path = _evidence_path(tmp_path, f"wear_fixture_node{node}_c_trace.bin")
        _write_exclusive(input_path, packed)
        subprocess.run([str(binary), str(input_path), str(output_path)], check=True, timeout=10)
        c_trace = output_path.read_bytes(); assert len(c_trace) == 468 * len(events)
        frontend = CausalAccelFrontend(); python_trace = bytearray()
        for index, event in enumerate(events):
            frontend.step(*event[:2], observed=event[2], reset=event[3]); expected = _record(frontend); python_trace += expected
            assert c_trace[index * 468:(index + 1) * 468] == expected
        _write_exclusive(_evidence_path(tmp_path, f"wear_fixture_node{node}_python_trace.bin"), bytes(python_trace))
    for name, payload in (("truncated", packed[:-1]), ("badflags", bytes([4, 0, 0, 0])), ("reserved", bytes([1, 128, 0, 0]))):
        source, destination = _evidence_path(tmp_path, "wear_invalid_" + name + ".bin"), tmp_path / (name + ".out")
        _write_exclusive(source, payload)
        result = subprocess.run([str(binary), str(source), str(destination)], capture_output=True, timeout=10)
        _write_exclusive(_evidence_path(tmp_path, "wear_invalid_" + name + ".result.txt"),
                         (f"returncode={result.returncode}\n".encode() + result.stderr))
        assert result.returncode != 0
    prefix_source = _evidence_path(tmp_path, "wear_invalid_valid_prefix_then_bad_suffix.bin")
    prefix_output = _evidence_path(tmp_path, "wear_invalid_valid_prefix_then_bad_suffix.out")
    prefix = packed[:4]
    _write_exclusive(prefix_source, prefix + bytes([4, 0, 0, 0]))
    prefix_result = subprocess.run([str(binary), str(prefix_source), str(prefix_output)], capture_output=True, timeout=10)
    _write_exclusive(_evidence_path(tmp_path, "wear_invalid_valid_prefix_then_bad_suffix.result.txt"),
                     (f"returncode={prefix_result.returncode}\n".encode() + prefix_result.stderr))
    reference = CausalAccelFrontend(); event = events[0]
    reference.step(*event[:2], observed=event[2], reset=event[3])
    assert prefix_result.returncode != 0 and prefix_output.read_bytes() == _record(reference)
    common = events[:8]
    suffix_a = [events[8], events[9]]
    suffix_b = [(events[8][0], (127, -127, 0), True, False), (events[9][0], (0, 0, 0), False, False)]
    def encode(stream):
        return b"".join(bytes([int(observed) | (int(reset) << 1)]) + struct.pack("bbb", *codes)
                        for _, codes, observed, reset in stream)
    c_prefixes = []
    python_prefixes = []
    for name, stream in (("a", common + suffix_a), ("b", common + suffix_b)):
        source, destination = tmp_path / ("prefix_" + name + ".in"), tmp_path / ("prefix_" + name + ".out")
        source.write_bytes(encode(stream)); subprocess.run([str(binary), str(source), str(destination)], check=True, timeout=10)
        c_prefixes.append(destination.read_bytes()[:468 * len(common)])
        local = CausalAccelFrontend(); trace = bytearray()
        for event in common:
            local.step(*event[:2], observed=event[2], reset=event[3]); trace += _record(local)
        python_prefixes.append(bytes(trace))
    assert c_prefixes[0] == c_prefixes[1] == python_prefixes[0] == python_prefixes[1]
    assert subprocess.run([str(binary), str(input_path), str(output_path)], timeout=10).returncode != 0


def test_shared_synthetic_head_int32_python_c_parity_for_all_nodes(tmp_path):
    from autorole.models.int8_linear import accumulate, quantize_head, write_c_header
    theta = np.array([[((i + 3) * (c + 5)) % 17 - 8 for c in range(3)] for i in range(19)], dtype=float) / 16
    model = quantize_head(theta); header = _evidence_path(tmp_path, "model.h")
    write_c_header(model, header)
    metadata = ("synthetic theta[i,c]=(((i+3)*(c+5))%17-8)/16; shape=19x3; no fit\n").encode()
    _write_exclusive(_evidence_path(tmp_path, "wear_synthetic_head_metadata.txt"), metadata)
    binary = tmp_path / "head"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(header.parent), str(ROOT / "src/autorole/models/int8_head.c"), "-o", str(binary)], check=True, timeout=10)
    features = []
    for node in range(4):
        frontend = CausalAccelFrontend()
        for tick in range(120):
            event = _event(node, tick); frontend.step(*event[:2], observed=event[2], reset=event[3])
        features.append(frontend.features())
    qx = np.asarray(features, dtype=np.int8); source, destination = _evidence_path(tmp_path, "wear_synthetic_head_features.bin"), _evidence_path(tmp_path, "wear_synthetic_head_c_accumulators.bin")
    _write_exclusive(source, qx.tobytes()); subprocess.run([str(binary), str(source), str(destination)], check=True, timeout=10)
    expected = accumulate(model, qx); _write_exclusive(_evidence_path(tmp_path, "wear_synthetic_head_python_accumulators.bin"), expected.astype("<i4").tobytes())
    actual = np.asarray(struct.unpack("<12i", destination.read_bytes()), dtype=np.int32).reshape(4, 3)
    assert np.array_equal(actual, expected)


def test_python_u16_terminal_tick_rejects_next_and_reset_recovers():
    frontend = CausalAccelFrontend()
    for tick in range(65535):
        frontend.step(tick, (0, 0, 0), observed=False, reset=(tick == 0))
    assert frontend.snapshot()[:2] == b"\xff\xff"
    before = (frontend.snapshot(), frontend.costs)
    with pytest.raises(ValueError):
        frontend.step(65535, (0, 0, 0), observed=False)
    assert (frontend.snapshot(), frontend.costs) == before
    frontend.step(0, (1, 2, 3), reset=True)
    assert frontend.snapshot()[:2] == b"\x01\x00" and frontend.features() == _oracle([(0, (1, 2, 3))])


def test_c_u16_terminal_boundary_rejects_valid_next_and_accepts_reset(tmp_path):
    binary = tmp_path / "wear_frontend"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(C_SOURCE), "-o", str(binary)], check=True, timeout=10)
    prefix = bytes([2, 0, 0, 0]) + bytes(4 * 65534)
    expected_prefix_size = 65535 * 468
    overflow_input = _evidence_path(tmp_path, "wear_tick_u16_overflow_input.bin")
    _write_exclusive(overflow_input, prefix + bytes([0, 0, 0, 0]))
    overflow_output = tmp_path / "wear_tick_u16_overflow.out"
    overflow = subprocess.run([str(binary), str(overflow_input), str(overflow_output)], capture_output=True, timeout=25)
    with overflow_output.open("rb") as handle:
        handle.seek(expected_prefix_size - 468); overflow_terminal = handle.read(20)
    reset_input = _evidence_path(tmp_path, "wear_tick_u16_reset_input.bin")
    _write_exclusive(reset_input, prefix + bytes([2, 0, 0, 0]))
    reset_output = tmp_path / "wear_tick_u16_reset.out"
    reset = subprocess.run([str(binary), str(reset_input), str(reset_output)], capture_output=True, timeout=25)
    with reset_output.open("rb") as handle:
        handle.seek(expected_prefix_size); reset_terminal = handle.read(20)
    metadata = (f"overflow_returncode={overflow.returncode}\noverflow_size={overflow_output.stat().st_size}\n"
                f"overflow_terminal_feature_and_tick={overflow_terminal.hex()}\n"
                f"reset_returncode={reset.returncode}\nreset_size={reset_output.stat().st_size}\n"
                f"reset_terminal_feature_and_tick={reset_terminal.hex()}\n").encode() + overflow.stderr + reset.stderr
    _write_exclusive(_evidence_path(tmp_path, "wear_tick_u16_boundary_outcome.txt"), metadata)
    assert overflow.returncode != 0 and overflow_output.stat().st_size == expected_prefix_size
    assert overflow_terminal[18:20] == b"\xff\xff"
    assert reset.returncode == 0 and reset_output.stat().st_size == expected_prefix_size + 468
    assert reset_terminal[18:20] == b"\x01\x00"
