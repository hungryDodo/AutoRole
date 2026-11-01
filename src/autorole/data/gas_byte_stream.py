"""Causal byte-row frontend for pre-binned gas-member fixtures.

This module projects already supplied ASCII member rows through the bounded
member adapter. It neither admits a native source nor makes a complete-cost
claim.
"""
from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
import struct
import weakref

import numpy as np

from .gas_member_byte_adapter import adapt_member_row
from .gas_streaming import GasStreamingFrontend

_MODES = frozenset((
    "FULL", "CHEAP", "BEST_STATIC", "LOCAL_EXIT", "DIRECT_CONTEXT_H1",
    "HELD_CONTEXT_H8", "CONTEXT_ONLY", "CONTEXT_ONLY_FULL", "LOCAL_CACHE",
    "PRESTIMULUS_FULL",
))


def _selected_nodes(mode: str, static_node: int | None) -> tuple[int, ...]:
    if type(mode) is not str or mode not in _MODES:
        raise ValueError("unknown gas policy mode")
    if mode == "BEST_STATIC":
        if type(static_node) is not int or not 0 <= static_node < 9:
            raise ValueError("BEST_STATIC requires static_node in [0, 8]")
        return (static_node,)
    if static_node is not None:
        raise ValueError("static_node is valid only for BEST_STATIC")
    return tuple(range(9))


class GasByteReadoutStream:
    """Yield causal ``[9,32]`` int8 actor rows from explicit byte-row bins.

    ``bins`` supplies exactly ``(second_index, iterable_of_original_ascii_rows)``.
    It is only advanced by actor requests; it is not source admission.
    """

    def __init__(self, bins: Iterable[object], *, mode: str, expected_width: int,
                 static_node: int | None = None, phase_observer=None):
        if type(expected_width) is not int or expected_width not in (91, 92):
            raise ValueError("expected_width must be the explicit 91 or 92 row layout")
        if phase_observer is not None and not callable(phase_observer):
            raise ValueError("phase_observer must be callable or None")
        self._bins = iter(bins)
        self.mode, self.expected_width = mode, expected_width
        self.selected = _selected_nodes(mode, static_node)
        self._prestimulus = mode == "PRESTIMULUS_FULL"
        self.frontends = {node: GasStreamingFrontend(emit_prestimulus=self._prestimulus)
                          for node in self.selected}
        self._phase_observer = phase_observer
        self._next_second = self._readouts = 0
        self._sample_counts = {node: [] for node in self.selected}
        self._source_digest = hashlib.sha256()
        self._binding_digest = hashlib.sha256()
        self._feature_digest = hashlib.sha256()
        self._bin_evidence: list[dict[str, object]] = []
        self._readout_events: list[dict[str, object]] = []
        self._adapter_traffic={}

    def __iter__(self):
        return self

    def __next__(self) -> np.ndarray:
        if self._readouts >= (1 if self._prestimulus else 60):
            raise StopIteration
        target = 19 if self._prestimulus else 20 + self._readouts
        features = None
        while self._next_second <= target:
            features = self._consume_bin(self._next_second) or features
            self._next_second += 1
        if features is None:
            raise RuntimeError("byte frontend failed to produce the requested feature")
        row = np.zeros((9, 32), dtype=np.int8)
        tick = 20 if self._prestimulus else target + 1
        self._observe("actor_row", tick=tick, array=row)
        for node in self.selected:
            feature = features.pop(node)
            row[node] = feature
            del feature
        if features:
            raise RuntimeError("byte frontend retained an unselected feature")
        del features
        self._feature_digest.update(row.tobytes())
        self._readout_events.append(dict(tick=tick, actor_row_bytes=288,
                                         selected_feature_bytes=32 * len(self.selected)))
        self._observe("actor_row_transfer", tick=tick)
        self._observe("bin_end", second=target)
        self._readouts += 1
        return row

    def _consume_bin(self, expected_second: int):
        try:
            item = next(self._bins)
        except StopIteration as exc:
            raise ValueError("byte bin stream ended before required policy readout") from exc
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("each byte bin must be (second_index, original_ascii_rows)")
        second, rows = item
        if type(second) is not int or second != expected_second or not 0 <= second < 80:
            raise ValueError("byte bins must be ordered explicit second indices 0 through 79")
        try:
            iterator = iter(rows)
        except TypeError as exc:
            raise ValueError("byte bin rows must be iterable") from exc
        histogram: dict[str, dict[str, object]] = {}
        count = 0
        self._observe("bin_begin", second=second)
        for line in iterator:
            count += 1
            if count > 110:
                raise ValueError("byte bins must contain 90 through 110 rows")
            self._observe("row_begin", second=second, sample=count - 1, row_bytes=line,
                          selected_nodes=self.selected)
            values, adapter = adapt_member_row(
                line, expected_width=self.expected_width, selected_nodes=self.selected,
                retain_parser_records=True,
                capture_parser_work=True,
            )
            for name,value in adapter['traffic'].items():
                if type(value)is int:self._adapter_traffic[name]=self._adapter_traffic.get(name,0)+value
            output_ref = weakref.ref(values)
            self._source_digest.update(struct.pack("<I", len(line)))
            self._source_digest.update(line)
            for index, node in enumerate(self.selected):
                view = values[index]
                self.frontends[node].consume_parsed_member_array(view)
                del view
            for entry in adapter["selected"]:
                self._bind_selected_entry(line, entry, histogram)
            del adapter, values
            if output_ref() is not None:
                raise RuntimeError("adapter output remained live after frontend consumption")
            self._observe("row_end", second=second, sample=count - 1)
        if count < 90:
            raise ValueError("byte bins must contain 90 through 110 rows")
        for node in self.selected:
            self._sample_counts[node].append(count)
        self._bin_evidence.append(dict(second_index=second, row_count=count,
                                       histogram=[histogram[key] for key in sorted(histogram)]))
        outcomes = {}
        for node, frontend in self.frontends.items():
            outcome = frontend.finish_second()
            readout = second == 19 if self._prestimulus else second >= 20
            if readout:
                key, tick = (("prestimulus_tick", 20) if self._prestimulus
                             else ("readout_tick", second + 1))
                if outcome is None or outcome.get(key) != tick:
                    raise RuntimeError("frontend failed to emit current causal byte readout")
                outcomes[node] = outcome["q32"]
                self._observe("frontend_feature", second=second, node=node, array=outcomes[node])
        if not outcomes:
            self._observe("bin_end", second=second)
            return None
        return outcomes

    def _bind_selected_entry(self, line: bytes, entry: dict[str, object],
                             histogram: dict[str, dict[str, object]]) -> None:
        node, channel = int(entry["node"]), int(entry["channel"])
        lo, hi = (int(value) for value in entry["span"])
        token, result, parser = line[lo:hi], int(entry["result"]), entry["parser"]
        signature = dict(token_hex=token.hex(), node=node, channel=channel,
                         parser_value_i64=result, parser_work_counts=entry['parser_work']['counts'])
        key = (node,channel,token)
        saved = histogram.get(key)
        if saved is None:
            histogram[key] = dict(**signature, count=1, parser_record=parser, work_record=entry['parser_work'])
        else:
            if saved['parser_value_i64']!=result or saved['parser_work_counts']!=signature['parser_work_counts']:
                raise RuntimeError('identical byte token produced inconsistent work or value')
            saved["count"] = int(saved["count"]) + 1
        self._binding_digest.update(struct.pack("<BBHHq", node, channel, lo, hi, result))
        self._binding_digest.update(bytes.fromhex(entry["token_sha256"]))

    def _observe(self, boundary: str, **context) -> None:
        if self._phase_observer is not None:
            self._phase_observer(dict(boundary=boundary, stream="GasByteReadoutStream", **context))

    def record(self) -> dict[str, object]:
        """Fixture-bound evidence; intentionally not a frontend-execution record."""
        return dict(
            schema="autorole.gas-byte-readout-stream.v1", mode=self.mode,
            expected_width=self.expected_width, selected_nodes=list(self.selected),
            consumed_bins=self._next_second, generated_readout_rows=self._readouts,
            readout_horizon=1 if self._prestimulus else 60,
            sample_rows_per_selected_node={str(node): self._sample_counts[node] for node in self.selected},
            original_ascii_rows_sha256=self._source_digest.hexdigest(),
            selected_token_span_result_i64_sha256=self._binding_digest.hexdigest(),
            features_sha256=self._feature_digest.hexdigest(),
            per_bin_parser_histograms=self._bin_evidence, actor_row_events=self._readout_events,
            adapter_traffic=dict(self._adapter_traffic),
            per_node_frontend_counters={str(n):f.counters for n,f in self.frontends.items()},
            parsed_array_inputs={str(n):f.parsed_member_array_input_record for n,f in self.frontends.items()},
            source_snapshot=dict(kind="caller_supplied_prebinned_ascii_rows",
                                 row_count=sum(self._sample_counts[self.selected[0]]),
                                 readout_clock="only bins consumed by actor requests"),
            complete_deployment_cost=False, native_member_admission=False,
            source_admission="separate_required",
            scope=("actual consumed caller-supplied ASCII rows, selected adapter values, and causal frontend features; "
                   "parser representatives are one per histogram signature, not an all-row audit log"),
        )


__all__ = ["GasByteReadoutStream"]
