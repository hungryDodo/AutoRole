import numpy as np
import pytest

from autorole.data.gas_byte_stream import GasByteReadoutStream


def _row(value=b"100"):
    fields = [b"0"] * 92
    for node in range(9):
        fields[11 + 9 * node] = b"1"
        fields[12 + 9 * node:20 + 9 * node] = [value] * 8
    return b" ".join(fields)


def _bins(count=80):
    return [(second, [_row() for _ in range(90)]) for second in range(count)]


class _NoFuture:
    def __init__(self, bins, limit): self.bins, self.limit, self.index = bins, limit, 0
    def __iter__(self): return self
    def __next__(self):
        if self.index >= self.limit: raise AssertionError("future byte bin consumed")
        item = self.bins[self.index]; self.index += 1
        return item


def test_byte_stream_is_causal_and_binds_compact_parser_evidence():
    source = _NoFuture(_bins(), 21)
    stream = GasByteReadoutStream(source, mode="CONTEXT_ONLY", expected_width=92)
    row = next(stream)
    assert row.shape == (9, 32) and row.dtype == np.int8 and source.index == 21
    record = stream.record()
    assert record["source_snapshot"]["row_count"] == 21 * 90
    histogram = record["per_bin_parser_histograms"][0]["histogram"]
    assert len(histogram) == 72 and all(item["count"] == 90 for item in histogram)
    assert all("parser_record" in item for item in histogram)
    assert not record["complete_deployment_cost"] and not record["native_member_admission"]


def test_static_and_prestimulus_horizons_do_not_consume_future_bins():
    static = _NoFuture(_bins(), 80)
    assert len(list(GasByteReadoutStream(static, mode="BEST_STATIC", static_node=2, expected_width=92))) == 60
    assert static.index == 80
    pre = _NoFuture(_bins(), 20)
    stream = GasByteReadoutStream(pre, mode="PRESTIMULUS_FULL", expected_width=92)
    assert next(stream).shape == (9, 32)
    with pytest.raises(StopIteration): next(stream)
    assert pre.index == 20


def test_bin_contract_and_timeline_boundaries_are_explicit():
    with pytest.raises(ValueError, match="90 through 110"):
        next(GasByteReadoutStream([(0, [_row()] * 89)], mode="CHEAP", expected_width=92))
    events = []
    stream = GasByteReadoutStream(_NoFuture(_bins(), 21), mode="CONTEXT_ONLY", expected_width=92,
                                  phase_observer=events.append)
    next(stream)
    assert [event["boundary"] for event in events].count("bin_begin") == 21
    assert [v['boundary']for v in events[-3:]]==['actor_row','actor_row_transfer','bin_end']
