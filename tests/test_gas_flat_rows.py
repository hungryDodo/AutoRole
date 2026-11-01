"""Focused generated-row contracts for the flat source admission boundary."""
from __future__ import annotations

import hashlib
import io
import zlib

import pytest

from autorole.data.gas_flat_rows import ValidatedFlatGasBins
from autorole.data.gas_records import transform_lines


def _row(time_ms, *, bad=None):
    fields = [b"0"] * 92
    fields[0] = str(time_ms).encode("ascii")
    for node in range(9):
        fields[11 + 9 * node] = b"1"
        fields[12 + 9 * node:20 + 9 * node] = [b"100"] * 8
    if bad is not None:
        fields[bad] = b"NaN"
    return b" ".join(fields) + b"\n"


def _rows(bins, *, tail=()):
    result = []
    for second in range(bins):
        for sample in range(90):
            offset = sample * 11 if sample < 89 else 980
            result.append(_row(1000 * second + offset))
    return result + list(tail)


def _identity(rows):
    payload = b"".join(rows)
    return {"byte_length": len(payload), "crc32": zlib.crc32(payload),
            "sha256": hashlib.sha256(payload).hexdigest()}


class _Guarded:
    def __init__(self, rows, limit=None):
        self.rows, self.limit, self.index = rows, len(rows) if limit is None else limit, 0
    def __iter__(self): return self
    def __next__(self):
        if self.index >= len(self.rows): raise StopIteration
        if self.index >= self.limit: raise AssertionError("flat source read beyond allowed boundary")
        row = self.rows[self.index]; self.index += 1
        return row


def _stream(rows):
    return ValidatedFlatGasBins(_Guarded(rows), expected_width=92, expected_identity=_identity(rows))


def test_retains_only_one_validated_next_bin_row_and_never_reparses_it():
    rows = _rows(22)
    source = _Guarded(rows, 20 * 90 + 1)
    stream = ValidatedFlatGasBins(source, expected_width=92, expected_identity=_identity(rows))
    for _ in range(20): next(stream)
    first = stream.record()
    assert source.index == first["source_next_calls"] == 1801
    assert first["pending_boundary"]["second"] == 20
    assert first["resistance_values_converted"] == 1801 * 72
    source.limit = 21 * 90 + 1
    next(stream)
    second = stream.record()
    assert second["source_next_calls"] == 1891
    assert second["promoted_boundary_rows"] == 20
    assert second["resistance_values_converted"] == 1891 * 72


def test_rejects_invalid_unused_current_or_boundary_channel_before_bin_yield():
    current = _rows(1); current[0] = _row(0, bad=12 + 9 * 8 + 7)
    with pytest.raises(ValueError): next(_stream(current))
    boundary = _rows(2); boundary[90] = _row(1000, bad=12 + 9 * 8 + 7)
    with pytest.raises(ValueError): next(_stream(boundary))


def test_late_tail_poison_blocks_completion_after_causal_bins():
    rows = _rows(80, tail=(_row(80000), _row(80010, bad=12 + 9 * 8 + 7)))
    stream = _stream(rows)
    for _ in range(80): next(stream)
    assert stream.record()["pending_boundary"]["second"] == 80
    with pytest.raises(ValueError): stream.finish_member_admission()
    assert stream.record()["native_admission"] is False


def test_eof_without_tail_completes_generated_identity_and_all72_arithmetic():
    rows = _rows(80)
    payload = b"".join(rows);framed = list(io.BytesIO(payload))
    assert framed == rows
    stream = ValidatedFlatGasBins(io.BytesIO(payload),expected_width=92,expected_identity=_identity(rows))
    record = stream.finish_member_admission()
    batch = transform_lines(framed, expected_width=92)
    assert record["eof_observed"] is True
    assert record["row_and_fixture_identity_admitted"] is True
    assert record["resistance_values_converted"] == 80 * 90 * 72
    assert record["quantized_bins"] == 80 and len(record["source_code_bins_sha256"]) == 64
    assert batch["layout_width"] == 92 and batch["samples_per_bin"] == [90] * 80
    assert record["native_admission"] is False and record["new_deployment_costs_admitted"] is False


def test_duplicate_timestamp_and_cross_80ms_gap_reject():
    duplicate = [_row(0), _row(0)]
    with pytest.raises(ValueError): next(_stream(duplicate))
    rows = _rows(80, tail=(_row(80001),))
    rows[80 * 90 - 1] = _row(79980)
    stream = _stream(rows)
    with pytest.raises(ValueError): stream.finish_member_admission()


@pytest.mark.parametrize("count", [89, 111])
def test_density_bounds_reject(count):
    rows = [_row(index * 1000 // count) for index in range(count)] + [_row(1000)]
    with pytest.raises(ValueError,match='samples'): next(_stream(rows))


@pytest.mark.parametrize("field", ["byte_length", "crc32", "sha256"])
def test_complete_identity_requires_size_crc_and_sha256(field):
    rows = _rows(80); identity = _identity(rows)
    identity[field] = identity[field] + 1 if field != "sha256" else "0" * 64
    stream = ValidatedFlatGasBins(_Guarded(rows), expected_width=92, expected_identity=identity)
    with pytest.raises(ValueError, match="identity"): stream.finish_member_admission()


@pytest.mark.parametrize('kind',['unterminated_middle','embedded_newline'])
def test_rows_must_retain_physical_byte_line_framing(kind):
    rows=_rows(2)
    if kind=='unterminated_middle':rows[0]=rows[0].rstrip(b'\n')
    else:rows[0]=rows[0].replace(b' ',b'\n',1)
    with pytest.raises(ValueError,match='framing'):next(_stream(rows))


@pytest.mark.parametrize('value,reason',[(b'1e-100','baseline'),(b'10000000000','baseline'),(b'100000000','S\\*N')])
def test_source_admission_checks_unused_baseline_and_ratio_arithmetic(value,reason):
    rows=_rows(21)
    for index in range(20*90):
        fields=rows[index].split();fields[91]=value;rows[index]=b' '.join(fields)+b'\n'
    stream=_stream(rows)
    with pytest.raises(OverflowError,match=reason):
        for _ in range(20):next(stream)


@pytest.mark.parametrize('kind', ['marker', 'width', 'time', 'ascii', 'early_eof', 'gap', 'bin_sum'])
def test_source_failures_reject_and_leave_terminal_state(kind):
    rows=_rows(2)
    fields=rows[0].split()
    if kind=='marker':fields[83]=b'2'
    elif kind=='width':fields.pop()
    elif kind=='time':fields[0]=b'NaN'
    elif kind=='ascii':fields[1]=b'\xff'
    elif kind=='early_eof':rows=rows[:80]
    elif kind=='gap':rows[1]=_row(30)
    elif kind=='bin_sum':
        for index in range(90):
            values=rows[index].split();values[91]=b'1000000000000';rows[index]=b' '.join(values)+b'\n'
    if kind in ('marker','width','time','ascii'):rows[0]=b' '.join(fields)+b'\n'
    stream=_stream(rows)
    with pytest.raises((ValueError,OverflowError)):next(stream)
    assert stream.record()['error'] is not None
    assert not stream.record()['row_and_fixture_identity_admitted']
    with pytest.raises(ValueError,match='terminal'):stream.finish_member_admission()
