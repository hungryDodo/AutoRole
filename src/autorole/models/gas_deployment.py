"""Lazy native-bin binding for the frozen gas policy actor.

The wrapper owns source consumption and frontend evidence.  The actor remains
the sole owner of policy, wire, and model semantics.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping

import numpy as np

from autorole.data.gas_streaming import GasStreamingFrontend

from .gas_policy import _rollout_policy_rows


def _selected_nodes(mode: str, static_node: int | None) -> tuple[int, ...]:
    if mode == "BEST_STATIC":
        if isinstance(static_node, bool) or not isinstance(static_node, int) or not 0 <= static_node < 9:
            raise ValueError("BEST_STATIC requires static_node in [0, 8]")
        return (static_node,)
    if static_node is not None:
        raise ValueError("static_node is valid only for BEST_STATIC")
    return tuple(range(9))


class _ReadoutStream:
    """Generate one current [9,32] feature row only when the actor asks."""
    def __init__(self, bins: Iterable[object], *, mode: str, static_node: int | None):
        self._bins = iter(bins)
        self._mode = mode
        self.selected = _selected_nodes(mode, static_node)
        self.frontends = {node: GasStreamingFrontend(emit_prestimulus=False) for node in self.selected}
        self._next_second = 0
        self._readouts = 0
        self._samples_per_bin = {node: [] for node in self.selected}
        self._input_digest = hashlib.sha256()
        self._q_digest = hashlib.sha256()

    def __iter__(self):
        return self

    def __next__(self) -> np.ndarray:
        if self._readouts >= 60:
            raise StopIteration
        target_second = 20 + self._readouts
        while self._next_second <= target_second:
            self._consume_bin(self._next_second)
            self._next_second += 1
        row = np.zeros((9, 32), dtype=np.int8)
        for node, frontend in self.frontends.items():
            # ``finish_second`` produces a readout for every bin after bin19.
            # The latest row is retained by _consume_bin for this exact second.
            row[node] = self._last_q[node]
        self._q_digest.update(row.tobytes())
        self._readouts += 1
        return row

    def _consume_bin(self, expected_second: int) -> None:
        try:
            item = next(self._bins)
        except StopIteration as exc:
            raise ValueError("native bin stream ended before required policy readout") from exc
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("each native bin must be (second_index, node_samples)")
        second, node_samples = item
        if isinstance(second, bool) or not isinstance(second, int) or second != expected_second or not 0 <= second < 80:
            raise ValueError("native bins must be ordered explicit second indices 0 through 79")
        if not isinstance(node_samples, Mapping):
            raise ValueError("native bin node_samples must be a mapping")
        last: dict[int, np.ndarray] = {}
        counts: dict[int, int] = {}
        for node, frontend in self.frontends.items():
            try:
                samples = node_samples[node]
            except KeyError as exc:
                raise ValueError(f"native bin lacks selected node {node}") from exc
            try:
                iterator = iter(samples)
            except TypeError as exc:
                raise ValueError("selected node samples must be iterable") from exc
            count = 0
            for sample in iterator:
                count += 1
                if count > 110:
                    raise ValueError("native bin must contain 90 through 110 samples")
                if not isinstance(sample, (tuple, list)) or len(sample) != 8:
                    raise ValueError("one native sample must contain eight decimal tokens")
                normalized = [str(token) for token in sample]
                self._input_digest.update(json.dumps([second, node, normalized], separators=(",", ":")).encode() + b"\n")
                frontend.consume_sample(sample)
            outcome = frontend.finish_second()
            counts[node] = count
            if second >= 20:
                if outcome is None or outcome.get("readout_tick") != second + 1:
                    raise RuntimeError("frontend failed to emit current causal readout")
                last[node] = outcome["q32"]
        if len(set(counts.values())) != 1:
            raise ValueError("selected nodes must provide equal sample rows in each current bin")
        for node, count in counts.items():
            self._samples_per_bin[node].append(count)
        if expected_second >= 20:
            self._last_q = last

    def record(self, *, mode: str, static_node: int | None) -> dict[str, object]:
        counters = {str(node): frontend.counters for node, frontend in self.frontends.items()}
        per_node = {str(node): {"counters": counters[str(node)], "samples_per_bin": self._samples_per_bin[node]}
                    for node in self.selected}
        aggregate: dict[str, int] = {}
        for values in counters.values():
            for name, value in values.items():
                aggregate[name] = aggregate.get(name, 0) + value
        raw_horizon = max((frontend.second for frontend in self.frontends.values()), default=0)
        return {"schema": "autorole.gas-frontend-execution.v1", "mode": mode,
                "static_node": static_node, "selected_nodes": list(self.selected),
                "selected_node_ids": list(self.selected), "horizon_seconds": raw_horizon,
                "readout_horizon": 60, "readout_ticks": list(range(21, 21 + self._readouts)), "generated_readout_rows": self._readouts,
                "consumed_bins_per_selected_node": {str(node): frontend.second for node, frontend in self.frontends.items()},
                "per_node": per_node, "per_node_counters": counters, "totals": aggregate, "aggregate_counters": aggregate,
                "per_node_samples_per_bin": {str(node): self._samples_per_bin[node] for node in self.selected},
                "declared_state": GasStreamingFrontend.state_accounting(),
                "scope": GasStreamingFrontend.accounting_scope(),
                "host_trace_retention": "returned actor trace is host evidence, not deployment storage",
                "units": {"bin_index": "seconds_0_through_79", "samples": "eight_channel_sample_rows",
                          "channel_parses": "individual_decimal_resistance_values",
                          "q": "int8_codes_9x32", "digests": "sha256_hex"},
                "consumed_input_sha256": self._input_digest.hexdigest(),
                "normalized_consumed_input_sha256": self._input_digest.hexdigest(),
                "features_sha256": self._q_digest.hexdigest(), "generated_q_sha256": self._q_digest.hexdigest(),
                "generated_q_digest_scope": "only feature rows actually consumed by the actor; one-shot binds t21 only",
                "source_authentication": "not_claimed"}


def rollout_streamed_policy(bins: Iterable[object], cheap_model: Mapping[str, object], full_model: Mapping[str, object], *,
                            mode: str, gate_model: Mapping[str, object] | None = None, threshold: int | None = None,
                            local_gate_model: Mapping[str, object] | None = None, local_threshold: int | None = None,
                            static_node: int | None = None, cache_threshold: int | None = None) -> dict[str, object]:
    """Run one policy from lazily consumed selected-node native bins.

    No instrumentation argument is accepted: the reported frontend scalars are
    derived exclusively from the instantiated streaming frontend counters.
    """
    stream = _ReadoutStream(bins, mode=mode, static_node=static_node)
    trace = _rollout_policy_rows(stream, cheap_model, full_model, mode=mode, gate_model=gate_model,
                                 threshold=threshold, local_gate_model=local_gate_model,
                                 local_threshold=local_threshold, static_node=static_node,
                                 cache_threshold=cache_threshold,
                                 instrumentation={"sensing_samples": 0, "decimal_parse_frontend_work": 0,
                                                  "buffer_reads_bytes": 0, "buffer_writes_bytes": 0})
    record = stream.record(mode=mode, static_node=static_node)
    aggregate = record["aggregate_counters"]
    assert isinstance(aggregate, Mapping)
    trace["costs"]["frontend_instrumentation"] = {
        "sensing_samples": int(aggregate["channel_parses"]),
        "sensing_sample_rows": int(aggregate["samples"]),
        "decimal_parse_frontend_work": int(aggregate["decimal_parse_calls"]),
        "buffer_reads_bytes": int(aggregate["buffer_reads_bytes"]),
        "buffer_writes_bytes": int(aggregate["buffer_writes_bytes"]),
    }
    trace["frontend_record"] = record
    if trace["input_feature_sha256"] != record["features_sha256"]:
        raise AssertionError("actor and frontend feature digests disagree")
    return trace


__all__ = ["rollout_streamed_policy"]
