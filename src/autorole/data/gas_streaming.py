"""Per-node causal gas frontend; it never charges unread future seconds."""
from __future__ import annotations

import numpy as np

from .gas_frontend import CHANNELS, I64_MAX, provider_kohm_to_microkohm, quantize_ratio
from autorole.models.gas_initialization import append_group, event, record


_COUNTERS = (
    "samples", "channel_parses", "decimal_parse_calls", "decimal_digits",
    "decimal_scale_nonnegative_branches", "decimal_scale_tiny_branches", "decimal_scale_fractional_branches",
    "bin_sum_adds", "bin_count_adds", "baseline_sum_adds", "baseline_count_adds", "finished_seconds",
    "ratio_calls", "integer_divisions", "ratio_rounding_half_checks", "buffer_reads_bytes",
    "ratio_nearest_even_branches", "ratio_multiplications", "ratio_subtracts", "ratio_clamps",
    "ratio_source_reads_bytes", "history_reads_bytes", "feature_output_writes_bytes",
    "buffer_writes_bytes", "logical_state_bytes", "raw_tail_reserved_bytes", "raw_tail_occupied_bytes",
    "rounding_complement_subtracts", "rounding_parity_checks", "rounding_increment_adds",
    "rounding_sign_comparisons", "rounding_negates", "control_scalar_reads_bytes", "control_scalar_writes_bytes",
)


def _fresh_counts():
    return {name: 0 for name in _COUNTERS}


class GasStreamingFrontend:
    """Causal one-node 8-channel frontend with explicit second boundaries.

    Call :meth:`consume_sample` exactly for the samples intentionally sensed in
    the current second, then :meth:`finish_second`.  It emits a 32-code
    prestimulus feature after bin19 and readout features 21..80 after bins20..79.
    Stopping calls is the only supported way to model an off/one-shot node.
    """
    def __init__(self, *, emit_prestimulus=True, raw_observer=None):
        if not isinstance(emit_prestimulus, bool):
            raise ValueError("emit_prestimulus must be boolean")
        self._emit_prestimulus = emit_prestimulus
        self._raw_observer = raw_observer
        self._counter = _fresh_counts()
        self._second = 0
        self._current_sum = [0] * CHANNELS
        self._current_count = 0
        self._baseline_sum = [0] * CHANNELS
        self._baseline_count = 0
        self._raw_tail = []
        self._codes = []
        self._baseline_ready = False
        self._parsed_member_values = 0
        self._parsed_member_array_values = 0
        self._initialization_groups = []
        append_group(self._initialization_groups, "GasStreamingFrontend", "constructor", 0, (
            event("src/autorole/data/gas_streaming.py", "GasStreamingFrontend.__init__", "current_sums_i64", "write", dtype="<i8", shape=(CHANNELS,), value=self._current_sum),
            event("src/autorole/data/gas_streaming.py", "GasStreamingFrontend.__init__", "current_count_u16", "write", dtype="<u2", shape=(), value=self._current_count),
            event("src/autorole/data/gas_streaming.py", "GasStreamingFrontend.__init__", "baseline_sums_i64", "write", dtype="<i8", shape=(CHANNELS,), value=self._baseline_sum),
            event("src/autorole/data/gas_streaming.py", "GasStreamingFrontend.__init__", "baseline_count_u16", "write", dtype="<u2", shape=(), value=self._baseline_count),
            event("src/autorole/data/gas_streaming.py", "GasStreamingFrontend.__init__", "raw_tail_four_bins", "capacity", dtype="<i8/u2", shape=(4,), byte_count=264),
            event("src/autorole/data/gas_streaming.py", "GasStreamingFrontend.__init__", "feature_history_i8", "capacity", dtype="<i1", shape=(4, CHANNELS), byte_count=32),
            event("src/autorole/data/gas_streaming.py", "GasStreamingFrontend.__init__", "second_u8", "write", dtype="<u1", shape=(), value=self._second),
            event("src/autorole/data/gas_streaming.py", "GasStreamingFrontend.__init__", "baseline_ready_u8", "write", dtype="<u1", shape=(), value=self._baseline_ready),
            event("src/autorole/data/gas_streaming.py", "GasStreamingFrontend.__init__", "emit_prestimulus_u8", "write", dtype="<u1", shape=(), value=self._emit_prestimulus),
        ))
        accounting = self.state_accounting()
        self._counter["logical_state_bytes"] = accounting["peak_declared_array_bytes"]
        self._counter["raw_tail_reserved_bytes"] = accounting["fixed_ring_capacity_bytes"]

    @staticmethod
    def state_accounting():
        """Logical arrays only; no Python-object or physical-RAM assertion."""
        components = {"current_sums_i64_and_count_u16": 8 * 8 + 2,
                      "baseline_sums_i64": 8 * 8, "baseline_count_u16": 2,
                      "raw_tail_four_bins": 4 * (8 * 8 + 2), "feature_history_i8": 4 * 8,
                      "second_u8": 1, "baseline_ready_u8": 1, "emit_prestimulus_u8": 1}
        peak = sum(components.values())
        return {"components": components, "array_bytes": peak, "peak_declared_array_bytes": peak,
                "fixed_ring_capacity_bytes": components["raw_tail_four_bins"],
                "live_after_raw_tail_release_bytes": peak - components["raw_tail_four_bins"],
                "total_declared_bytes": peak,
                "excludes": "Python/Decimal interpreter, validation internals, allocator overhead, and physical RAM"}

    @property
    def counters(self):
        return dict(self._counter)

    @property
    def second(self):
        return self._second

    def initialization_record(self):
        return record("GasStreamingFrontend", self._initialization_groups)

    def consume_sample(self, resistance_tokens):
        self._counter["control_scalar_reads_bytes"] += 1
        if self._second >= 80:
            raise ValueError("readout horizon ends after bin79")
        if not isinstance(resistance_tokens, (tuple, list)) or len(resistance_tokens) != CHANNELS:
            raise ValueError("one sample must have exactly eight resistance tokens")
        if self._raw_observer is None:
            values = [provider_kohm_to_microkohm(token, counters=self._counter) for token in resistance_tokens]
        else:
            values = [provider_kohm_to_microkohm(token, counters=self._counter,
                                                  payload_observer=self._raw_observer)
                      for token in resistance_tokens]
        value_count=len(values)
        self._accumulate_values(values)
        del values
        if self._raw_observer is not None and self._raw_observer.sample_active:
            self._raw_observer.consume_values(value_count)
        self._finish_sample_accounting()

    def consume_parsed_member_sample(self, values):
        """Consume eight checked parser outputs in the versioned member path.

        This does not fabricate Decimal calls or old raw-observer records.
        Parser evidence and any source-adapter allocations belong to the caller.
        """
        if self._raw_observer is not None:
            raise ValueError('parsed member input requires separate parser evidence')
        self._counter['control_scalar_reads_bytes'] += 1
        if self._second >= 80: raise ValueError('readout horizon ends after bin79')
        if (not isinstance(values,(tuple,list)) or len(values)!=CHANNELS
                or any(type(value)is not int or not 0<=value<=I64_MAX for value in values)):
            raise ValueError('parsed member values must be eight nonnegative int64 integers')
        self._parsed_member_values += CHANNELS
        self._accumulate_values(values)
        self._finish_sample_accounting()

    @property
    def parsed_member_input_record(self):
        return dict(schema='autorole.gas-parsed-member-input.v1',consumed_i64_values=self._parsed_member_values,
                    logical_input_read_bytes=8*self._parsed_member_values,
                    scope='borrowed checked parser outputs; parser/source adapter costs separate',
                    fabricated_Decimal_calls=False,complete_deployment_cost=False)

    def consume_parsed_member_array(self, values):
        """Borrow the adapter's exact i64 channel view without a values copy.

        The range guard and consumption each read eight source values. These
        reads are separate from the existing current-sum traffic counters.
        """
        if self._raw_observer is not None:
            raise ValueError('parsed member input requires separate parser evidence')
        if (type(values) is not np.ndarray or values.shape != (CHANNELS,)
                or values.dtype != np.dtype('<i8') or not values.flags.c_contiguous):
            raise ValueError('member array must be contiguous eight-channel <i8')
        if any(int(value) < 0 for value in values):
            raise ValueError('member array values must be nonnegative')
        if self._second >= 80:
            raise ValueError('readout horizon ends after bin79')
        self._counter['control_scalar_reads_bytes'] += 1
        self._accumulate_values(int(value) for value in values)
        self._parsed_member_values += CHANNELS
        self._parsed_member_array_values += CHANNELS
        self._finish_sample_accounting()

    @property
    def parsed_member_array_input_record(self):
        return dict(schema='autorole.gas-parsed-member-array-input.v1',
                    consumed_i64_values=self._parsed_member_array_values,
                    validation_source_read_bytes=8*self._parsed_member_array_values,
                    consumption_source_read_bytes=8*self._parsed_member_array_values,
                    consumption_is_subset_of_parsed_member_input_record=True,
                    copied_destination_bytes=0, scope='borrowed contiguous i64 adapter output; scalar guard then accumulation',
                    complete_deployment_cost=False)

    def _accumulate_values(self, values):
        for channel, value in enumerate(values):
            if self._current_sum[channel] > I64_MAX - value:
                raise OverflowError("one-second resistance sum exceeds signed int64")
            self._current_sum[channel] += value
        del value

    def _finish_sample_accounting(self):
        self._current_count += 1
        self._counter["samples"] += 1; self._counter["channel_parses"] += CHANNELS
        self._counter["bin_sum_adds"] += CHANNELS; self._counter["bin_count_adds"] += 1
        self._counter["buffer_reads_bytes"] += CHANNELS * 8 + 2
        self._counter["buffer_writes_bytes"] += CHANNELS * 8 + 2

    def _append_code_bin(self, sums, count):
        self._counter["ratio_source_reads_bytes"] += CHANNELS * (8 + 2 + 8 + 2)
        self._counter["buffer_reads_bytes"] += CHANNELS * (8 + 2 + 8 + 2)
        code = [quantize_ratio(sums[channel], count, self._baseline_sum[channel], self._baseline_count,
                               counters=self._counter) for channel in range(CHANNELS)]
        self._codes.append(tuple(code))
        if len(self._codes) > 4: self._codes.pop(0)
        self._counter["buffer_writes_bytes"] += CHANNELS

    def _feature(self):
        if len(self._codes) != 4:
            raise RuntimeError("four causal code bins are required")
        self._counter["buffer_reads_bytes"] += 4 * CHANNELS
        self._counter["history_reads_bytes"] += 4 * CHANNELS
        self._counter["buffer_writes_bytes"] += 4 * CHANNELS
        self._counter["feature_output_writes_bytes"] += 4 * CHANNELS
        return np.asarray([value for row in self._codes for value in row], dtype=np.int8)

    def finish_second(self):
        """Close one 90..110-sample bin and emit any now-causal feature."""
        if not 90 <= self._current_count <= 110:
            raise ValueError("finished second must contain 90 through 110 samples")
        sums, count, second = tuple(self._current_sum), self._current_count, self._second
        self._counter["control_scalar_reads_bytes"] += 1
        self._counter["control_scalar_writes_bytes"] += 1
        self._counter["finished_seconds"] += 1
        self._counter["buffer_reads_bytes"] += CHANNELS * 8 + 2
        self._current_sum, self._current_count = [0] * CHANNELS, 0
        self._counter["buffer_writes_bytes"] += CHANNELS * 8 + 2
        self._second += 1
        if second < 20:
            for channel, value in enumerate(sums):
                if self._baseline_sum[channel] > I64_MAX - value:
                    raise OverflowError("baseline resistance sum exceeds signed int64")
                self._baseline_sum[channel] += value
            self._baseline_count += count
            self._counter["baseline_sum_adds"] += CHANNELS; self._counter["baseline_count_adds"] += 1
            self._counter["buffer_reads_bytes"] += CHANNELS * 8 + 2
            self._counter["buffer_writes_bytes"] += CHANNELS * 8 + 2
            if second >= (16 if self._emit_prestimulus else 17):
                self._raw_tail.append((sums, count))
                self._counter["raw_tail_occupied_bytes"] += CHANNELS * 8 + 2
                self._counter["buffer_writes_bytes"] += CHANNELS * 8 + 2
            if second != 19:
                return None
            if self._baseline_count <= 0 or any(value <= 0 for value in self._baseline_sum):
                raise ValueError("baseline must be positive")
            self._baseline_ready = True
            self._counter["control_scalar_writes_bytes"] += 1
            for old_sums, old_count in self._raw_tail:
                self._counter["buffer_reads_bytes"] += CHANNELS * 8 + 2
                self._append_code_bin(old_sums, old_count)
            result = {"prestimulus_tick": 20, "q32": self._feature()} if self._emit_prestimulus else None
            self._raw_tail.clear()
            self._counter["raw_tail_reserved_bytes"] = self._counter["raw_tail_occupied_bytes"] = 0
            return result
        self._counter["control_scalar_reads_bytes"] += 1
        if not self._baseline_ready:
            raise RuntimeError("baseline is not available")
        self._append_code_bin(sums, count)
        return {"readout_tick": second + 1, "q32": self._feature()}

    @staticmethod
    def accounting_scope():
        return {"samples": "One own-node8channel sample row; channel_parses counts individual resistance values",
                "traffic": "Logical fixed-capacity i64/u16/i8 array and scalar model; counters describe kernel accesses, not CPU memory transactions",
                "rounding": "Ratio clamps/roundings are compound events; branch, division and complement arithmetic separately counted",
                "parser": "Decimal calls, digits and scale branches; Decimal/string/bigint internals excluded",
                "scheduler": "Caller owns validated timestamps/bin membership and explicit policy stopping; emit_prestimulus=False skips unused t20 readout/bin16 quantization",
                "complete_deployment_cost": False}


__all__ = ["GasStreamingFrontend"]
