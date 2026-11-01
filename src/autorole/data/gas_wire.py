"""Canonical gas-pilot packets plus stateful causal delivery guards."""
from __future__ import annotations

import struct
from copy import deepcopy
from collections.abc import Mapping
import numpy as np

from autorole.models.gas_gate import initial_probability_codes, quantize_probabilities
from autorole.models.gas_initialization import append_group, event, record
from .gas_nullable_clock import NullableClockOwner
from autorole.data.gas_receiver_buffers import ReceiverBufferObserver

NODES, CLASSES = 9, 10
CHEAP, FULL, FEEDBACK_TYPE = 0, 1, 2
SCORE_FORMAT, FEEDBACK_FORMAT = "<IBB10i", "<IB10B"
SCORE_BYTES, FEEDBACK_BYTES = struct.calcsize(SCORE_FORMAT), struct.calcsize(FEEDBACK_FORMAT)

# The first four fields predate the primitive accounting extension and remain
# unchanged for consumers that already bind them.  The remaining fields count
# only accepted CausalBeliefState operations; rejected schema/timestamp calls
# leave this mapping untouched.
BELIEF_COUNTER_FIELDS = (
    "feedback_rx_packets", "feedback_rx_bytes", "feedback_decode_fields",
    "belief_state_writes", "belief_receive_calls", "belief_before_decision_calls",
    "belief_timestamp_comparisons", "belief_valid_checks", "belief_age_subtracts",
    "belief_age_clamps", "belief_codes_copied_bytes",
    "belief_declared_state_read_bytes", "belief_declared_state_write_bytes",
    "belief_caller_copy_bytes", "belief_last_decision_clock_updates",
)


def empty_belief_counters():
    """Return the normalized accepted-call counter schema for one node.

    Declared state is codes[10] plus generation/valid/last-decision control
    fields (4/1/4 bytes).  Reads count only fields inspected or copied by a
    successful transition; ``caller_copy`` separately counts the returned
    codes[10] copy.  Parsing, type/range checks, dict construction, Python/
    NumPy machinery, temporary decoded rows, and rejected calls are excluded.
    """
    return {field: 0 for field in BELIEF_COUNTER_FIELDS}


def record_belief_receive(counters, *, had_last_decision, had_valid):
    """Append work for one already-validated feedback delivery.

    ``had_last_decision`` and ``had_valid`` describe the pre-transition state.
    The generation-current comparison is always executed; rewind and
    duplicate-generation comparisons execute only when their guards exist.
    """
    counters["feedback_rx_packets"] += 1
    counters["feedback_rx_bytes"] += FEEDBACK_BYTES
    counters["feedback_decode_fields"] += 12
    counters["belief_state_writes"] += CLASSES + 5
    counters["belief_receive_calls"] += 1
    counters["belief_timestamp_comparisons"] += 1 + int(had_last_decision) + int(had_valid)
    counters["belief_valid_checks"] += 1
    counters["belief_codes_copied_bytes"] += CLASSES
    counters["belief_declared_state_read_bytes"] += 1 + 4 * int(had_last_decision) + 4 * int(had_valid)
    counters["belief_declared_state_write_bytes"] += CLASSES + 4 + 1 + 4
    counters["belief_last_decision_clock_updates"] += 1


def record_belief_before_decision(counters, *, had_last_decision, valid):
    """Append work for one already-validated context read.

    A valid context executes the generation visibility comparison and one age
    subtraction/clamp.  Every returned context copies codes[10] once from
    declared state and once into its caller-owned result.
    """
    counters["belief_before_decision_calls"] += 1
    counters["belief_timestamp_comparisons"] += int(had_last_decision) + int(valid)
    counters["belief_valid_checks"] += 1
    counters["belief_age_subtracts"] += int(valid)
    counters["belief_age_clamps"] += int(valid)
    counters["belief_codes_copied_bytes"] += CLASSES
    counters["belief_declared_state_read_bytes"] += CLASSES + 1 + 4 * int(had_last_decision) + 4 * int(valid)
    counters["belief_declared_state_write_bytes"] += 4
    counters["belief_caller_copy_bytes"] += CLASSES
    counters["belief_last_decision_clock_updates"] += 1


def _integer(value, name, lo, hi):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if not lo <= value <= hi:
        raise ValueError(f"{name} is outside range")
    return value


def _score_vector(values):
    values = np.asarray(values)
    if values.dtype != np.int32 or values.shape != (CLASSES,):
        raise ValueError("acc must be int32[10]")
    return values


def _codes(values):
    values = np.asarray(values)
    if values.dtype != np.uint8 or values.shape != (CLASSES,):
        raise ValueError("codes must be uint8[10]")
    return values


def encode_score(tick, node_id, branch, acc, *, buffer_observer=None):
    """Encode one canonical 46-byte source score packet."""
    tick = _integer(tick, "tick", 0, 0xffffffff)
    node_id = _integer(node_id, "node_id", 0, NODES - 1)
    branch = _integer(branch, "branch", CHEAP, FULL)
    acc = _score_vector(acc)
    if buffer_observer is not None:
        with buffer_observer.operation("encode_score", tick=tick, node_id=node_id, branch=branch) as observe:
            observe("read", "score_acc_i32_borrowed", acc, digest=True)
            packet = struct.pack(SCORE_FORMAT, tick, node_id, branch, *(int(value) for value in acc))
            observe.bind_packet(packet)
            observe("allocate", "score_packet_u8", SCORE_BYTES)
            observe("write", "score_packet_u8", packet, digest=True)
            observe("transfer", "score_packet_u8", SCORE_BYTES)
    else:
        packet = struct.pack(SCORE_FORMAT, tick, node_id, branch, *(int(value) for value in acc))
    return packet


def decode_score(packet, *, buffer_observer=None):
    if not isinstance(packet, bytes) or len(packet) != SCORE_BYTES:
        raise ValueError("score packet must be exactly 46 bytes")
    if buffer_observer is not None:
        with buffer_observer.operation("decode_score", packet=packet) as observe:
            observe("read", "score_packet_u8_borrowed", packet, digest=True)
            tick, node_id, branch, *acc = struct.unpack(SCORE_FORMAT, packet)
            node_id, branch = _integer(node_id, "node_id", 0, NODES - 1), _integer(branch, "branch", CHEAP, FULL)
            observe.bind_metadata(tick=tick, node_id=node_id, branch=branch)
            decoded = np.asarray(acc, dtype=np.int32)
            observe("allocate", "score_acc_i32", decoded, digest=True)
            observe.track_decoded(decoded, "score_acc_i32")
            observe("write", "score_acc_i32", decoded)
            observe("transfer", "score_acc_i32", decoded)
    else:
        tick, node_id, branch, *acc = struct.unpack(SCORE_FORMAT, packet)
        node_id, branch = _integer(node_id, "node_id", 0, NODES - 1), _integer(branch, "branch", CHEAP, FULL)
        decoded = np.asarray(acc, dtype=np.int32)
    return {"tick": tick, "node_id": node_id, "branch": branch, "acc": decoded}


def encode_feedback(generation_tick, codes, *, buffer_observer=None):
    generation_tick = _integer(generation_tick, "generation_tick", 0, 0xffffffff)
    codes = _codes(codes)
    if buffer_observer is not None:
        with buffer_observer.operation("encode_feedback", tick=generation_tick) as observe:
            observe("read", "feedback_codes_u8_borrowed", codes, digest=True)
            packet = struct.pack(FEEDBACK_FORMAT, generation_tick, FEEDBACK_TYPE, *(int(value) for value in codes))
            observe.bind_packet(packet)
            observe("allocate", "feedback_packet_u8", FEEDBACK_BYTES)
            observe("write", "feedback_packet_u8", packet, digest=True)
            observe("transfer", "feedback_packet_u8", FEEDBACK_BYTES)
    else:
        packet = struct.pack(FEEDBACK_FORMAT, generation_tick, FEEDBACK_TYPE, *(int(value) for value in codes))
    return packet


def decode_feedback(packet, *, buffer_observer=None):
    if not isinstance(packet, bytes) or len(packet) != FEEDBACK_BYTES:
        raise ValueError("feedback packet must be exactly 15 bytes")
    if buffer_observer is not None:
        with buffer_observer.operation("decode_feedback", packet=packet) as observe:
            observe("read", "feedback_packet_u8_borrowed", packet, digest=True)
            generation_tick, packet_type, *codes = struct.unpack(FEEDBACK_FORMAT, packet)
            if packet_type != FEEDBACK_TYPE:
                raise ValueError("feedback packet type must be 2")
            observe.bind_metadata(tick=generation_tick)
            decoded = np.asarray(codes, dtype=np.uint8)
            observe("allocate", "feedback_codes_u8", decoded, digest=True)
            observe.track_decoded(decoded, "feedback_codes_u8")
            observe("write", "feedback_codes_u8", decoded)
            observe("transfer", "feedback_codes_u8", decoded)
    else:
        generation_tick, packet_type, *codes = struct.unpack(FEEDBACK_FORMAT, packet)
        if packet_type != FEEDBACK_TYPE:
            raise ValueError("feedback packet type must be 2")
        decoded = np.asarray(codes, dtype=np.uint8)
    return {"generation_tick": generation_tick, "codes": decoded}


def _scale_vector(scales):
    if isinstance(scales, Mapping):
        if set(scales) != {CHEAP, FULL}:
            raise ValueError("branch-scale mapping must have cheap and full keys")
        scales = [scales[CHEAP], scales[FULL]]
    from autorole.models.gas_validation_payloads import validation_scope
    with validation_scope('receiver_scale_validation') as v:
        scales = v.asarray('scales', scales, dtype=np.float64)
        if (scales.shape != (2,) or not v.call('finite_all','all',v.call('finite','isfinite',scales))
                or v.call('nonpositive_any','any',v.call('nonpositive','less_equal',scales,0))):
            raise ValueError("scales must be two positive finite values")
    return scales


class CausalBeliefState(NullableClockOwner):
    """One node's paid past feedback; no packet is visible at its source tick."""
    def __init__(self, *, buffer_observer=None, node_id=None, typed_clock=False):
        self._initialize_decision_clock(typed_clock)
        self._buffer_observer = buffer_observer
        self._node_id = None if node_id is None else _integer(node_id, "node_id", 0, NODES - 1)
        self._initialization_groups = []
        self._reset("constructor")

    def reset(self):
        self._reset("reset")

    def _reset(self, origin):
        from autorole.models.gas_constructor_lifetimes import observe_constructor_array
        initial_codes = observe_constructor_array('belief_initial_codes', 'initial_codes', initial_probability_codes())
        self._codes = initial_codes.copy()
        self._generation, self._valid, self._last_decision_tick = 0, False, None
        self._counts = empty_belief_counters()
        append_group(self._initialization_groups, "CausalBeliefState", origin,
                     len(self._initialization_groups), (
            event("src/autorole/models/gas_gate.py", "initial_probability_codes", "initial_probability_codes_u8", "write", dtype="<u1", shape=(CLASSES,), value=initial_codes),
            event("src/autorole/data/gas_wire.py", "CausalBeliefState.reset", "initial_probability_codes_u8", "read", dtype="<u1", shape=(CLASSES,), value=initial_codes),
            event("src/autorole/data/gas_wire.py", "CausalBeliefState.reset", "codes_uint8", "write", dtype="<u1", shape=(CLASSES,), value=self._codes),
            event("src/autorole/data/gas_wire.py", "CausalBeliefState.reset", "generation_tick_u32", "write", dtype="<u4", shape=(), value=self._generation),
            event("src/autorole/data/gas_wire.py", "CausalBeliefState.reset", "valid_u8", "write", dtype="<u1", shape=(), value=self._valid),
            event("src/autorole/data/gas_wire.py", "CausalBeliefState.reset", "last_decision_tick", "unresolved"),
        ))

    def initialization_record(self):
        return record("CausalBeliefState", self._initialization_groups)


    def receive(self, packet, decision_tick):
        row = decode_feedback(packet, buffer_observer=self._buffer_observer)
        decision_tick = _integer(decision_tick, "decision_tick", 0, 0xffffffff)
        if self._last_decision_tick is not None and decision_tick < self._last_decision_tick:
            raise ValueError("decision tick rewinds")
        if row["generation_tick"] >= decision_tick:
            raise ValueError("feedback is current or future at this decision")
        if self._valid and row["generation_tick"] <= self._generation:
            raise ValueError("feedback generation is duplicate or rewinds")
        record_belief_receive(
            self._counts,
            had_last_decision=self._last_decision_tick is not None,
            had_valid=self._valid,
        )
        if self._buffer_observer is not None:
            with self._buffer_observer.operation(
                    "belief_receive", tick=decision_tick, node_id=self._node_id,
                    packet=packet) as observe:
                observe("read", "decoded_feedback_codes_u8", row["codes"], digest=True)
                self._codes = row["codes"].copy()
        else:
            self._codes = row["codes"].copy()
        self._generation, self._valid = row["generation_tick"], True
        self._last_decision_tick = decision_tick

    def before_decision(self, tick):
        tick = _integer(tick, "tick", 0, 0xffffffff)
        if self._last_decision_tick is not None and tick < self._last_decision_tick:
            raise ValueError("decision tick rewinds")
        if not self._valid:
            record_belief_before_decision(
                self._counts, had_last_decision=self._last_decision_tick is not None,
                valid=False,
            )
            self._last_decision_tick = tick
            return {"probability_codes": self._codes.copy(), "age": 8, "generation_tick": None}
        if tick <= self._generation:
            raise ValueError("feedback cannot be exposed at generation tick")
        record_belief_before_decision(
            self._counts, had_last_decision=self._last_decision_tick is not None,
            valid=True,
        )
        self._last_decision_tick = tick
        return {"probability_codes": self._codes.copy(), "age": min(8, tick - self._generation),
                "generation_tick": self._generation}

    def logical_counts(self): return dict(self._counts)

    @staticmethod
    def accounting_scope():
        return {
            "accepted_input": (
                "Only receive/before_decision calls that pass packet, range, "
                "causal-order and generation guards update primitive counters"
            ),
            "state_traffic": (
                "Declared codes[10], generation_u32, valid_u8 and "
                "last-decision_u32 reads/writes; returned codes are caller copies"
            ),
            "timestamp_comparisons": (
                "Only integer comparisons whose optional guards are present "
                "on the accepted transition"
            ),
            "excludes": (
                "Rejected calls, packet parsing/type/range/schema checks, dict "
                "construction, Python/NumPy internals, allocation and temporaries"
            ),
            "complete_deployment_cost": False,
        }

    @staticmethod
    def state_accounting():
        return {"array_bytes": 10, "control_guard_bytes": 9, "total_declared_bytes": 19,
                "components": {"codes_uint8": 10, "generation_tick_u32": 4, "valid_u8": 1,
                               "last_decision_tick_u32": 4},
                "clock_initialization": "logical last-decision tick0 is equivalent to None for nonnegative legal ticks",
                "excludes": "Python object/dict/ndarray-header/allocator/interpreter overhead"}


class ReceiverCache(NullableClockOwner):
    """Paid score cache.  It accepts packets but never invokes a model itself."""
    def __init__(self, branch_scales, *, observe_buffers=False, buffer_observer=None, typed_clock=False):
        self._initialize_decision_clock(typed_clock)
        if not isinstance(observe_buffers, (bool, np.bool_)):
            raise ValueError("observe_buffers must be boolean")
        scale_source = _scale_vector(branch_scales)
        self._scales = scale_source.copy()
        self._observe_buffers = bool(observe_buffers)
        self._buffer_observer = buffer_observer
        self._buffer_fusions: list[dict[str, object]] = []
        self._initialization_groups = []
        self._constructor_scale_events = (
            event("src/autorole/data/gas_wire.py", "ReceiverCache.__init__", "validated_branch_scales_f64", "read", dtype="<f8", shape=(2,), value=scale_source),
            event("src/autorole/data/gas_wire.py", "ReceiverCache.__init__", "branch_scales_float64", "write", dtype="<f8", shape=(2,), value=self._scales),
            event("src/autorole/data/gas_wire.py", "ReceiverCache.__init__._scale_vector", "scale_validation_intermediates", "unresolved"),
        )
        del scale_source
        if self._buffer_observer is not None:
            self._buffer_observer.bind_receiver_scales(self._scales)
        self._reset("constructor")

    def reset(self):
        self._reset("reset")

    def _reset(self, origin):
        self._acc = np.zeros((NODES, CLASSES), dtype=np.int32)
        self._branch = np.zeros(NODES, dtype=np.uint8)
        self._tick = np.zeros(NODES, dtype=np.uint32)
        self._valid = np.zeros(NODES, dtype=np.uint8)
        self._last_decision_tick = None
        self._buffer_fusions.clear()
        self._counts = {"score_rx_packets": 0, "score_rx_bytes": 0, "score_decode_fields": 0,
                        "cache_state_writes": 0, "fusion_values": 0, "branch_scale_multiplies": 0,
                        "fusion_adds": 0, "softmax_exp": 0, "softmax_divisions": 0,
                        "feedback_tx_packets": 0, "feedback_tx_bytes": 0,
                        "fusion_calls": 0, "mean_divisions": 0,
                        "softmax_max_comparisons": 0, "softmax_shift_subtracts": 0,
                        "softmax_sum_adds": 0, "probability_code_multiplies": 0,
                        "probability_code_rounds": 0, "state_read_bytes": 0,
                        "state_write_bytes": 0, "branch_scale_metadata_read_bytes": 0,
                        "causal_guard_comparisons": 0}
        zero_events = (
            event("src/autorole/data/gas_wire.py", "ReceiverCache.reset", "acc_int32", "write", dtype="<i4", shape=(NODES, CLASSES), value=self._acc),
            event("src/autorole/data/gas_wire.py", "ReceiverCache.reset", "branch_uint8", "write", dtype="<u1", shape=(NODES,), value=self._branch),
            event("src/autorole/data/gas_wire.py", "ReceiverCache.reset", "tick_uint32", "write", dtype="<u4", shape=(NODES,), value=self._tick),
            event("src/autorole/data/gas_wire.py", "ReceiverCache.reset", "valid_uint8", "write", dtype="<u1", shape=(NODES,), value=self._valid),
            event("src/autorole/data/gas_wire.py", "ReceiverCache.reset", "last_decision_tick", "unresolved"),
        )
        events = self._constructor_scale_events + zero_events if origin == "constructor" else zero_events
        append_group(self._initialization_groups, "ReceiverCache", origin,
                     len(self._initialization_groups), events)

    def initialization_record(self):
        return record("ReceiverCache", self._initialization_groups)


    @staticmethod
    def _nodes(nodes, name):
        result = tuple(_integer(node, name, 0, NODES - 1) for node in nodes)
        if not result or len(set(result)) != len(result): raise ValueError(f"{name} must be nonempty and unique")
        return result

    def ingest(self, packets, decision_tick):
        """Accept a unique exact-timestamp report batch for the current receiver tick."""
        decision_tick = _integer(decision_tick, "decision_tick", 0, 0xffffffff)
        if self._last_decision_tick is not None and decision_tick < self._last_decision_tick:
            raise ValueError("receiver decision tick rewinds")
        if isinstance(packets, bytes): packets = (packets,)
        else: packets = tuple(packets)
        rows = tuple(decode_score(packet, buffer_observer=self._buffer_observer) for packet in packets)
        if not rows: raise ValueError("at least one report is required")
        if any(row["tick"] != decision_tick for row in rows):
            raise ValueError("reports must match the exact current decision tick")
        nodes = [row["node_id"] for row in rows]
        if len(set(nodes)) != len(nodes): raise ValueError("duplicate node report in one cut")
        if any(self._valid[row["node_id"]] and int(self._tick[row["node_id"]]) >= row["tick"] for row in rows):
            raise ValueError("node report duplicates or rewinds")
        # Logical causal guards and declared-array traffic for accepted calls.
        # Parsing/type/range checks, set construction, Python/NumPy machinery,
        # tracing and counter updates are outside this validated-input model.
        valid_count = sum(bool(self._valid[row["node_id"]]) for row in rows)
        had_decision = self._last_decision_tick is not None
        self._counts["causal_guard_comparisons"] += len(rows) + valid_count + int(had_decision)
        self._counts["state_read_bytes"] += len(rows) + 4 * valid_count + 4 * int(had_decision)
        for packet, row in zip(packets, rows):
            node = row["node_id"]
            if self._buffer_observer is not None:
                with self._buffer_observer.operation(
                        "receiver_ingest", tick=decision_tick, node_id=node,
                        branch=row["branch"], packet=packet) as observe:
                    observe("read", "decoded_score_acc_i32", row["acc"], digest=True)
                    self._acc[node], self._branch[node], self._tick[node], self._valid[node] = (
                        row["acc"], row["branch"], row["tick"], 1)
            else:
                self._acc[node], self._branch[node], self._tick[node], self._valid[node] = (
                    row["acc"], row["branch"], row["tick"], 1)
        self._last_decision_tick = decision_tick
        self._counts["score_rx_packets"] += len(rows); self._counts["score_rx_bytes"] += len(rows) * SCORE_BYTES
        self._counts["score_decode_fields"] += len(rows) * 13
        self._counts["cache_state_writes"] += len(rows) * (CLASSES * 4 + 1 + 4 + 1)
        self._counts["state_write_bytes"] += len(rows) * (CLASSES * 4 + 1 + 4 + 1) + 4
        return rows

    def fuse(self, *, decision_tick, required_current_nodes=(), active_nodes=None):
        """Fuse current required reports or explicitly retained paid cache entries."""
        required = tuple(required_current_nodes)
        if required: required = self._nodes(required, "required current node")
        active = self._nodes(active_nodes if active_nodes is not None else (required or tuple(np.flatnonzero(self._valid))), "active node")
        decision_tick = _integer(decision_tick, "decision_tick", 0, 0xffffffff)
        if self._last_decision_tick is not None and decision_tick < self._last_decision_tick:
            raise ValueError("receiver decision tick rewinds")
        if required and not set(required).issubset(active):
            raise ValueError("required current nodes must be fused")
        if any(not self._valid[node] for node in active): raise ValueError("cache is missing a paid report")
        if any(int(self._tick[node]) > decision_tick for node in active):
            raise ValueError("cache cannot use future reports")
        if required and any(int(self._tick[node]) != decision_tick for node in required):
            raise ValueError("required current reports are unavailable")
        had_decision = self._last_decision_tick is not None
        active_index = list(active)
        observer = ReceiverBufferObserver(decision_tick, active) if self._observe_buffers else None
        observe = observer.event if observer is not None else None
        if observe is not None:
            observe("read", "cache_acc_i32", 40 * len(active))
        selected_acc = self._acc[active_index]
        if observe is not None:
            observe("allocate", "selected_acc_i32", selected_acc)
            observe("write", "selected_acc_i32", selected_acc)
            observe("read", "selected_acc_i32", selected_acc)
        selected_float = selected_acc.astype(np.float64)
        if observe is not None:
            observe("allocate", "selected_float_f64", selected_float)
            observe("write", "selected_float_f64", selected_float)
            observe("release", "selected_acc_i32", selected_acc)
        del selected_acc
        if observe is not None:
            observe("read", "cache_branch_u8", len(active))
        selected_branch = self._branch[active_index]
        if observe is not None:
            observe("allocate", "selected_branch_u8", selected_branch)
            observe("write", "selected_branch_u8", selected_branch)
            observe("read", "selected_branch_u8", selected_branch)
            observe("read", "branch_scales_f64", 8 * len(active))
        scale_entries = self._scales[selected_branch]
        if observe is not None:
            observe("allocate", "scale_entries_f64", scale_entries)
            observe("write", "scale_entries_f64", scale_entries)
            observe("release", "selected_branch_u8", selected_branch)
        del selected_branch
        if observe is not None:
            observe("read", "selected_float_f64", selected_float)
            observe("read", "scale_entries_f64", scale_entries)
        logits = selected_float * scale_entries[:, None]
        if observe is not None:
            observe("allocate", "logits_f64", logits)
            observe("write", "logits_f64", logits)
            observe("release", "selected_float_f64", selected_float)
            observe("release", "scale_entries_f64", scale_entries)
        del selected_float, scale_entries
        if observe is not None:
            observe("read", "logits_f64", logits)
        mean = logits.mean(axis=0)
        if observe is not None:
            observe("allocate", "mean_f64", mean)
            observe("write", "mean_f64", mean)
            observe("release", "logits_f64", logits)
        del logits
        if observe is not None:
            observe("read", "mean_f64", mean)
        max_scalar = mean.max()
        if observe is not None:
            observe("allocate", "max_scalar_f64", max_scalar)
            observe("write", "max_scalar_f64", max_scalar)
            observe("read", "mean_f64", mean)
            observe("read", "max_scalar_f64", max_scalar)
        shifted = mean - max_scalar
        if observe is not None:
            observe("allocate", "shifted_f64", shifted)
            observe("write", "shifted_f64", shifted)
            observe("release", "max_scalar_f64", max_scalar)
        del max_scalar
        if observe is not None:
            observe("read", "shifted_f64", shifted)
        exp = np.exp(shifted)
        if observe is not None:
            observe("allocate", "exp_f64", exp)
            observe("write", "exp_f64", exp)
            observe("release", "shifted_f64", shifted)
        del shifted
        if observe is not None:
            observe("read", "exp_f64", exp)
        sum_scalar = exp.sum()
        if observe is not None:
            observe("allocate", "sum_scalar_f64", sum_scalar)
            observe("write", "sum_scalar_f64", sum_scalar)
            observe("read", "exp_f64", exp)
            observe("read", "sum_scalar_f64", sum_scalar)
        probabilities = exp / sum_scalar
        if observe is not None:
            observe("allocate", "probabilities_f64", probabilities)
            observe("write", "probabilities_f64", probabilities)
            observe("release", "exp_f64", exp)
            observe("release", "sum_scalar_f64", sum_scalar)
        del exp, sum_scalar
        codes = quantize_probabilities(probabilities, buffer_observer=observe)
        if observe is not None:
            observe("transfer", "mean_f64", mean)
            observe("transfer", "probabilities_f64", probabilities)
            observe("transfer", "codes_u8", codes)
            buffer_record = observer.record()
        else:
            buffer_record = None
        self._counts["fusion_values"] += len(active) * CLASSES
        self._counts["branch_scale_multiplies"] += len(active) * CLASSES
        self._counts["fusion_adds"] += (len(active) - 1) * CLASSES
        self._counts["softmax_exp"] += CLASSES; self._counts["softmax_divisions"] += CLASSES
        self._counts["fusion_calls"] += 1
        self._counts["mean_divisions"] += CLASSES
        self._counts["softmax_max_comparisons"] += CLASSES - 1
        self._counts["softmax_shift_subtracts"] += CLASSES
        self._counts["softmax_sum_adds"] += CLASSES - 1
        self._counts["probability_code_multiplies"] += CLASSES
        self._counts["probability_code_rounds"] += CLASSES
        self._counts["state_read_bytes"] += len(active) * (CLASSES * 4 + 1 + 4 + 1) + len(required) * 4 + 4 * int(had_decision)
        self._counts["branch_scale_metadata_read_bytes"] += len(active) * 8
        self._counts["state_write_bytes"] += 4
        self._counts["causal_guard_comparisons"] += len(active) + len(required) + int(had_decision)
        self._last_decision_tick = decision_tick
        if buffer_record is not None:
            self._buffer_fusions.append(buffer_record)
        return {"mean_logits": mean, "probabilities": probabilities,
                "probability_codes": codes}

    def feedback(self, generation_tick, fused):
        if not isinstance(fused, dict) or "probability_codes" not in fused: raise ValueError("fused result requires probability codes")
        packet = encode_feedback(generation_tick, fused["probability_codes"], buffer_observer=self._buffer_observer)
        self._counts["feedback_tx_packets"] += 1; self._counts["feedback_tx_bytes"] += FEEDBACK_BYTES
        return packet

    def logical_counts(self): return dict(self._counts)

    def buffer_execution_record(self):
        """Return opt-in receiver intermediate-array observations.

        Ingest/decode and feedback codec buffers are intentionally absent; this
        is not a complete live-memory or physical allocator record.
        """
        fusions = deepcopy(self._buffer_fusions)
        return {
            "schema": "autorole.gas-receiver-buffers.v1",
            "enabled": self._observe_buffers,
            "fusions": fusions,
            "totals": {
                "logical_read_bytes": sum(row["logical_read_bytes"] for row in fusions),
                "logical_write_bytes": sum(row["logical_write_bytes"] for row in fusions),
                "logical_highwater_bytes": max((row["peak_payload_bytes"] for row in fusions), default=0),
            },
            "scope": {
                "payload": "named fuse ndarray/reduction values and returned mean/probability/codes transfer",
                "missing": "ingest/decode, feedback codec, indexing/allocator/Python/NumPy internals and physical RAM",
                "complete_live_buffer_axis": False,
            },
        }

    @staticmethod
    def accounting_scope():
        return {"arithmetic": "Accepted-call scalar mathematical fusion, stable softmax and probability rounding; floating work is separate from local integer MACs",
                "state_traffic": "Declared cache arrays, decision clock and branch scales; excludes decode/caller/intermediate buffers",
                "causal_guards": "Executed clock, source timestamp and required-current timestamp comparisons",
                "excludes": "Type/range/schema checks, active-set construction, Python/NumPy internals, tracing/instrumentation, allocator and temporary buffers",
                "complete_deployment_cost": False}

    @staticmethod
    def state_accounting():
        return {"array_bytes": 414, "static_model_metadata_bytes": 16, "control_guard_bytes": 4,
                "components": {"acc_int32": 360, "branch_uint8": 9,
                "tick_uint32": 36, "valid_uint8": 9, "branch_scales_float64": 16,
                "last_decision_tick_u32": 4},
                "excludes": "Python object/dict/ndarray-header/allocator/interpreter overhead"}


__all__ = ["CHEAP", "CLASSES", "CausalBeliefState", "FEEDBACK_BYTES", "FEEDBACK_TYPE", "FULL", "NODES",
           "ReceiverCache", "SCORE_BYTES", "decode_feedback", "decode_score", "encode_feedback", "encode_score"]
