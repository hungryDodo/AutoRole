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
from autorole.data.gas_raw_payloads import RawPayloadObserver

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
    def __init__(self, bins: Iterable[object], *, mode: str, static_node: int | None, observe_raw_payloads: bool = False):
        if type(observe_raw_payloads) is not bool:
            raise ValueError("observe_raw_payloads must be boolean")
        self.raw_observer = RawPayloadObserver() if observe_raw_payloads else None
        self._bins = iter(bins)
        self._mode = mode
        self._prestimulus = mode == "PRESTIMULUS_FULL"
        self.selected = _selected_nodes(mode, static_node)
        raw_options = {"raw_observer": self.raw_observer} if self.raw_observer is not None else {}
        self.frontends = {node: GasStreamingFrontend(emit_prestimulus=self._prestimulus, **raw_options) for node in self.selected}
        self._next_second = 0
        self._readouts = 0
        self._samples_per_bin = {node: [] for node in self.selected}
        self._input_digest = hashlib.sha256()
        self._q_digest = hashlib.sha256()
        self._wrapper_readouts: list[dict[str, object]] = []

    def __iter__(self):
        return self

    def __next__(self) -> np.ndarray:
        if self._readouts >= (1 if self._prestimulus else 60):
            raise StopIteration
        target_second = 19 if self._prestimulus else 20 + self._readouts
        features = None
        produce_events = None
        while self._next_second <= target_second:
            produced = self._consume_bin(self._next_second)
            if produced is not None:
                features, produce_events = produced
            self._next_second += 1
        if features is None or produce_events is None:
            raise RuntimeError("frontend failed to retain the requested current feature")
        row = np.zeros((9, 32), dtype=np.int8)
        tick = 20 if self._prestimulus else target_second + 1
        events: list[dict[str, object]] = produce_events + [
            {"event": "allocate_actor_row", "bytes": 288},
        ]
        for node in self.selected:
            feature = features.pop(node)
            row[node] = feature
            events.append({"event": "copy_node_feature", "node_id": node, "bytes": 32})
            del feature
            events.append({"event": "release_node_feature", "node_id": node, "bytes": 32})
        if features:
            raise RuntimeError("frontend retained an unselected feature")
        events.append({"event": "return_actor_row", "bytes": 288})
        selected_bytes = 32 * len(self.selected)
        self._wrapper_readouts.append({
            "tick": tick,
            "events": events,
            "peak_payload_bytes": selected_bytes + 288,
            "end_wrapper_owned_bytes": 0,
            "transferred_actor_bytes": 288,
            "copy_read_bytes": selected_bytes,
            "copy_write_bytes": 288 + selected_bytes,
        })
        self._q_digest.update(row.tobytes())
        self._readouts += 1
        return row

    def _consume_bin(self, expected_second: int) -> tuple[dict[int, np.ndarray], list[dict[str, object]]] | None:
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
        produce_events: list[dict[str, object]] = []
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
                if self.raw_observer is not None:
                    self.raw_observer.begin_sample(second, node, count-1)
                normalized = [str(token) for token in sample]
                if self.raw_observer is None:
                    self._input_digest.update(json.dumps([second, node, normalized], separators=(",", ":")).encode() + b"\n")
                else:
                    # The original tokens enter Decimal; normalization serves
                    # only the existing source digest. Unicode storage remains
                    # unknown rather than imposing a new ASCII input grammar.
                    ascii_source = sum(str.__len__(s) for s in normalized if str.isascii(s))
                    owned_ascii = sum(str.__len__(s) for s, token in zip(normalized, sample) if s is not token and str.isascii(s))
                    nonascii = sum(not str.isascii(s) for s in normalized)
                    text = json.dumps([second, node, normalized], separators=(",", ":"))
                    encoded = text.encode(); json_bytes = len(encoded)
                    del text
                    framed = encoded + b"\n"; frame_bytes = len(framed)
                    del encoded
                    self._input_digest.update(framed)
                    del framed, normalized
                    self.raw_observer.normalization(ascii_source, owned_ascii, nonascii, json_bytes, frame_bytes)
                if self.raw_observer is None:
                    frontend.consume_sample(sample)
                else:
                    try:
                        frontend.consume_sample(sample)
                    finally:
                        self.raw_observer.end_sample()
            outcome = frontend.finish_second()
            counts[node] = count
            is_readout = second == 19 if self._prestimulus else second >= 20
            if is_readout:
                outcome_key = "prestimulus_tick" if self._prestimulus else "readout_tick"
                expected_tick = 20 if self._prestimulus else second + 1
                if outcome is None or outcome.get(outcome_key) != expected_tick:
                    raise RuntimeError("frontend failed to emit current causal readout")
                last[node] = outcome["q32"]
                produce_events.append({"event": "produce_node_feature", "node_id": node, "bytes": 32})
                # This array is frontend-produced; its production write is
                # already counted by GasStreamingFrontend, not again here.
        if len(set(counts.values())) != 1:
            raise ValueError("selected nodes must provide equal sample rows in each current bin")
        for node, count in counts.items():
            self._samples_per_bin[node].append(count)
        if (self._prestimulus and expected_second == 19) or (not self._prestimulus and expected_second >= 20):
            return last, produce_events
        return None

    def _wrapper_payload_record(self) -> dict[str, object]:
        selected_bytes = 32 * len(self.selected)
        copy_read = sum(int(row["copy_read_bytes"]) for row in self._wrapper_readouts)
        copy_write = sum(int(row["copy_write_bytes"]) for row in self._wrapper_readouts)
        transferred = sum(int(row["transferred_actor_bytes"]) for row in self._wrapper_readouts)
        return {
            "schema": "autorole.gas-wrapper-payloads.v1",
            "mode": self._mode,
            "selected_nodes": list(self.selected),
            "features_sha256": self._q_digest.hexdigest(),
            "per_readout": self._wrapper_readouts,
            "totals": {
                "copy_read_bytes": copy_read,
                "copy_write_bytes": copy_write,
                "transferred_actor_bytes": transferred,
                "logical_highwater_bytes": selected_bytes + 288 if self._wrapper_readouts else 0,
            },
            "units": {"bytes": "logical_payload_bytes", "tick": "readout_tick"},
            "scope": {
                "payload": "current selected frontend q32 arrays until copied into one actor row",
                "raw_source": "caller owns the native-bin iterable; token/normalization/digest/parser storage remains outside this subset",
                "excludes": "sample/token/normalization/parser buffers, NumPy/Python internals, frontend persistent state, actor row after return, and audit-record storage",
                "physical_memory_claim": False,
            },
        }

    def record(self, *, mode: str, static_node: int | None) -> dict[str, object]:
        counters = {str(node): frontend.counters for node, frontend in self.frontends.items()}
        per_node = {str(node): {"counters": counters[str(node)], "samples_per_bin": self._samples_per_bin[node]}
                    for node in self.selected}
        aggregate: dict[str, int] = {}
        for values in counters.values():
            for name, value in values.items():
                aggregate[name] = aggregate.get(name, 0) + value
        raw_horizon = max((frontend.second for frontend in self.frontends.values()), default=0)
        readout_ticks = [int(row["tick"]) for row in self._wrapper_readouts]
        return {"schema": "autorole.gas-frontend-execution.v1", "mode": mode,
                "static_node": static_node, "selected_nodes": list(self.selected),
                "selected_node_ids": list(self.selected), "horizon_seconds": raw_horizon,
                "readout_horizon": 1 if self._prestimulus else 60, "readout_ticks": readout_ticks, "generated_readout_rows": self._readouts,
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
                "generated_q_digest_scope": ("only t20 prestimulus feature consumed by the dedicated full branch"
                                             if self._prestimulus else "only feature rows actually consumed by the actor; one-shot binds t21 only"),
                "wrapper_payload_record": self._wrapper_payload_record(),
                "source_authentication": "not_claimed"}


def rollout_streamed_policy(bins: Iterable[object], cheap_model: Mapping[str, object], full_model: Mapping[str, object], *,
                            mode: str, gate_model: Mapping[str, object] | None = None, threshold: int | None = None,
                            local_gate_model: Mapping[str, object] | None = None, local_threshold: int | None = None,
                            static_node: int | None = None, cache_threshold: int | None = None,
                            kernel_library=None, observe_raw_payloads: bool = False,
                            observe_ownership: bool = False, observe_finite_payloads: bool = False) -> dict[str, object]:
    """Run one policy from lazily consumed selected-node native bins.

    No instrumentation argument is accepted: the reported frontend scalars are
    derived exclusively from the instantiated streaming frontend counters.
    """
    zero_instrumentation = {"sensing_samples": 0, "decimal_parse_frontend_work": 0,
                            "buffer_reads_bytes": 0, "buffer_writes_bytes": 0}
    from .gas_kernel_execution import validate_kernel_library
    validate_kernel_library(kernel_library)
    backend = {"kernel_library": kernel_library} if kernel_library is not None else {}
    if type(observe_ownership) is not bool or (observe_ownership and kernel_library is None):
        raise ValueError('observe_ownership requires a boolean and concrete kernels')
    if observe_ownership:
        from .gas_caller_ownership import validate_ownership_backend
        validate_ownership_backend(kernel_library, mode)
        backend['observe_ownership'] = True
    if type(observe_finite_payloads) is not bool or observe_finite_payloads and not observe_ownership:
        raise ValueError('finite payload observation requires ownership observation')
    if observe_finite_payloads: backend['observe_finite_payloads'] = True
    if mode == "PRESTIMULUS_FULL":
        from .gas_prestimulus import rollout_prestimulus_full, validate_prestimulus_model
        validate_prestimulus_model(full_model)
    stream = _ReadoutStream(bins, mode=mode, static_node=static_node, observe_raw_payloads=observe_raw_payloads)
    if mode == "PRESTIMULUS_FULL":
        trace = rollout_prestimulus_full(next(stream), full_model, instrumentation=zero_instrumentation, **backend)
    else:
        trace = _rollout_policy_rows(stream, cheap_model, full_model, mode=mode, gate_model=gate_model,
                                     threshold=threshold, local_gate_model=local_gate_model,
                                     local_threshold=local_threshold, static_node=static_node,
                                     cache_threshold=cache_threshold, instrumentation=zero_instrumentation, **backend)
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
    if observe_ownership:
        trace['ownership_execution_record']['frontends'] = [
            {'node': node, 'initialization': frontend.initialization_record()}
            for node, frontend in stream.frontends.items()]
    if stream.raw_observer is not None:
        trace["raw_payload_execution_record"] = stream.raw_observer.record(mode=mode,
            input_sha256=record["consumed_input_sha256"], features_sha256=record["features_sha256"])
    if trace["input_feature_sha256"] != record["features_sha256"]:
        raise AssertionError("actor and frontend feature digests disagree")
    return trace


__all__ = ["rollout_streamed_policy"]
