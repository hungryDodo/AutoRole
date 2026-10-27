"""Unexecuted host-C fixtures for the bounded CASAS queue wire contract."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from autorole.data.casas_wire import decode_raw

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/autorole/data/casas_queue.c"


def _compile(tmp_path, lifo=False, offset=43):
    exe = tmp_path / "queue"
    subprocess.run(["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", f"-DQUEUE_LIFO={int(lifo)}", f"-DSOURCE_TICK_OFFSET={offset}u", str(SOURCE), "-o", str(exe)], check=True, timeout=10)
    return exe


def _frame(rows):
    return b"".join(value.to_bytes(2, "little") for row in rows for pair in row for value in pair)


def _rows(ticks):
    return [[(0, 0)] * 31 for _ in range(ticks)]


def _records(blob):
    pos = 0; out = []
    while blob[pos] != 2:
        kind = blob[pos]
        if kind == 1:
            out.append((1, blob[pos + 1], int.from_bytes(blob[pos + 2:pos + 6], "little"), blob[pos + 6:pos + 10], int.from_bytes(blob[pos + 10:pos + 14], "little"))); pos += 14
        else:
            size = blob[pos + 24]
            out.append((0, blob[pos + 1], int.from_bytes(blob[pos + 2:pos + 6], "little"), blob[pos + 24], blob[pos + 25:pos + 25 + size])); pos += 25 + size
    return out


def test_layout_stays_under_247_bytes_for_fifo_and_lifo(tmp_path):
    for lifo in (False, True):
        layout = json.loads(subprocess.run([_compile(tmp_path, lifo), "--layout"], stdout=subprocess.PIPE, check=True, timeout=10).stdout)
        assert layout["charged_payload_bytes"] == 143 <= 247
        assert layout["charged_host_bytes"] <= 247 and layout["node_host_bytes"] >= 139


def test_offset_escape_and_empty_grants_are_typed(tmp_path):
    rows = _rows(1); rows[0][24] = (65535, 65535)
    out = subprocess.run([_compile(tmp_path, offset=43)], input=_frame(rows), stdout=subprocess.PIPE, check=True, timeout=10).stdout
    assert out[0] == 0 and out[1] == 24 and int.from_bytes(out[2:6], "little") == 43
    assert out[24] == 9 and out[25] & 31 == 24


def test_maximum_offset_rejects_a_frame_before_next_clock_wraps(tmp_path):
    run = subprocess.run([_compile(tmp_path, offset=4294967295)], input=_frame(_rows(1)), stdout=subprocess.PIPE, timeout=10)
    assert run.returncode == 5 and run.stdout == b""


def test_fifo_lifo_source_selection_expiry_empty_and_partial_input(tmp_path):
    rows = _rows(35)
    for tick in range(1, 35): rows[tick][0] = (65535, 65535)
    fifo = _records(subprocess.run([_compile(tmp_path)], input=_frame(rows), stdout=subprocess.PIPE, check=True, timeout=10).stdout)
    lifo = _records(subprocess.run([_compile(tmp_path, True)], input=_frame(rows), stdout=subprocess.PIPE, check=True, timeout=10).stdout)
    fifo_packet = next(record[4] for record in fifo if record[:3] == (0, 0, 46))
    lifo_packet = next(record[4] for record in lifo if record[:3] == (0, 0, 46))
    assert decode_raw(fifo_packet)[2:] == (65535, 65535)
    assert decode_raw(lifo_packet)[2:] == (65535, 65535)
    assert decode_raw(fifo_packet)[1] < decode_raw(lifo_packet)[1]  # FIFO oldest, LIFO newest
    assert any(record[0] == 1 and record[1] == 0 for record in lifo)  # pending-ring overwrite expires hidden work
    assert any(record[0] == 0 and record[3] == 0 for record in fifo)  # every empty grant is emitted
    assert subprocess.run([_compile(tmp_path)], input=b"\0", stdout=subprocess.PIPE, timeout=10).returncode == 4
