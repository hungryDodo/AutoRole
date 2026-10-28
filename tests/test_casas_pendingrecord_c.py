"""Focused C-kernel checks; the pending-record runner owns corpus qualification."""
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'src/autorole/data/casas_pendingrecord.c'
NODES, WINDOW = 31, 30


def build(tmp_path, rule, offset=43):
    tmp_path.mkdir(parents=True, exist_ok=True)
    exe = tmp_path / ('pending_%d' % rule)
    subprocess.run(['gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-DPENDING_RULE=%d' % rule,
                    '-DSOURCE_TICK_OFFSET=%du' % offset, str(SOURCE), '-o', str(exe)], check=True, timeout=10)
    return exe


def input_bytes(rows):
    return b''.join(int(value).to_bytes(2, 'little') for row in rows for pair in row for value in pair)


def decode_raw(blob):
    value = int.from_bytes(blob, 'little'); escape = (value >> 37) & 1
    on = (value >> 38) & (65535 if escape else 31)
    off = (value >> (54 if escape else 43)) & (65535 if escape else 31)
    return value & 31, (value >> 5) & 0xffffffff, on, off


def records(data):
    cursor, jobs, expiry, final = 0, [], [], None
    while cursor < len(data):
        kind = data[cursor]; cursor += 1
        if kind == 0:
            node = data[cursor]; tick = int.from_bytes(data[cursor + 1:cursor + 5], 'little')
            size = data[cursor + 23]; cursor += 24
            packet = data[cursor:cursor + size]; cursor += size
            counters = tuple(data[cursor:cursor + 3]); cursor += 3
            jobs.append((node, tick, packet, counters))
        elif kind == 1:
            expiry.append((data[cursor], int.from_bytes(data[cursor + 1:cursor + 5], 'little'),
                           int.from_bytes(data[cursor + 5:cursor + 7], 'little'),
                           int.from_bytes(data[cursor + 7:cursor + 9], 'little'),
                           int.from_bytes(data[cursor + 9:cursor + 13], 'little')))
            cursor += 13
        elif kind == 2:
            assert final is None and len(data) - cursor == NODES * 139 + 4
            final = data[cursor:cursor + NODES * 139]
            next_tick = int.from_bytes(data[cursor + NODES * 139:cursor + NODES * 139 + 4], 'little')
            cursor = len(data)
        else:
            raise AssertionError('unknown record type')
    return jobs, expiry, final, next_tick


def rows(ticks=33):
    return [[(0, 0) for _ in range(NODES)] for _ in range(ticks)]


def run(tmp_path, rule, values, offset=43):
    result = subprocess.run([str(build(tmp_path, rule, offset))], input=input_bytes(values), capture_output=True, timeout=10)
    return result, records(result.stdout) if result.returncode == 0 else None


def at(jobs, node, tick):
    return next(job for job in jobs if job[0] == node and job[1] == tick)


def test_rules_choose_newest_preferred_record_and_preserve_escape_wire(tmp_path):
    values = rows(); values[4][0] = (1, 0); values[11][0] = (65535, 0); values[12][0] = (0, 9)
    for rule, expected, counters in ((0, (0, 55, 0, 9), (8, 0, 0)),
                                     (1, (0, 54, 65535, 0), (9, 2, 1)),
                                     (2, (0, 55, 0, 9), (8, 1, 1))):
        result, parsed = run(tmp_path / str(rule), rule, values)
        assert result.returncode == 0
        job = at(parsed[0], 0, 62)
        assert decode_raw(job[2]) == expected and len(job[2]) == (9 if expected[2] == 65535 else 6)
        assert job[3] == counters


def test_content_fallback_both_eligible_empty_and_expiry_final_layout(tmp_path):
    values = rows(52); values[4][0] = (0, 3); values[12][0] = (0, 9)
    values[21][3] = (4, 5); values[35][3] = (7, 0)
    result, parsed = run(tmp_path, 1, values)
    assert result.returncode == 0
    jobs, expiry, final, next_tick = parsed
    fallback = at(jobs, 0, 62)
    assert decode_raw(fallback[2]) == (0, 55, 0, 9) and fallback[3] == (30, 2, 0)
    empty = at(jobs, 4, 48)
    assert empty[2] == b'' and empty[3] == (0, 0, 0)
    assert (3, 64, 4, 5, 94) in expiry
    assert len(final) == NODES * 139 and next_tick == 95
    layout = subprocess.run([str(build(tmp_path / 'layout', 2)), '--layout'], capture_output=True, check=True, timeout=10)
    assert json.loads(layout.stdout) == {'node_payload_bytes': 139, 'charged_payload_bytes': 143,
                                         'node_host_bytes': 140, 'charged_host_bytes': 144, 'limit_bytes': 247}


def test_both_on_off_is_preferred_and_input_and_clock_guards_hold(tmp_path):
    values = rows(); values[11][0] = (5, 6)
    result, parsed = run(tmp_path, 2, values)
    assert result.returncode == 0
    job = at(parsed[0], 0, 62)
    assert decode_raw(job[2]) == (0, 54, 5, 6) and job[3] == (9, 1, 1)
    exe = build(tmp_path / 'truncated', 0)
    assert subprocess.run([str(exe)], input=b'\0', capture_output=True, timeout=10).returncode == 4
    wrap = build(tmp_path / 'wrap', 0, 0xffffffff - 1)
    assert subprocess.run([str(wrap)], input=input_bytes(rows(2)), capture_output=True, timeout=10).returncode == 5
