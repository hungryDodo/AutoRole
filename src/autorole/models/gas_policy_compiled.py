"""Independent flattened H8 state transitions using the same validated kernels.

This does not call rollout_policy. Shared pure validation, numerical kernels
and canonical wire operations are specifications, not a second actor execution.
"""
import hashlib
import numpy as np

from autorole.data.gas_wire import (
    ReceiverCache,
    decode_feedback,
    empty_belief_counters,
    encode_score,
    record_belief_before_decision,
    record_belief_receive,
)
from .gas_gate import encode_features, gate_action
from .gas_policy_accounting import empty_policy_counters, logical_memory_record
from .gas_buffers import RuntimeBufferTracker
from .gas_policy import _codes, _instrumentation, _kernel_cost
from .int8_incremental import IncrementalAffine, IncrementalMLP
from .gas_kernel_execution import KernelExecution, validate_kernel_library
from .gas_gate_execution import make_gate_execution
from autorole.data.gas_wire_buffers import WireBufferObserver


def rollout_compiled_h8(q, cheap_model, full_model, *, gate_model, threshold, instrumentation=None, kernel_library=None):
    validate_kernel_library(kernel_library); q = _codes(q)
    execution = KernelExecution(kernel_library, "HELD_CONTEXT_H8") if kernel_library is not None else None
    gate_execution = make_gate_execution(kernel_library, gate_model, threshold, "HELD_CONTEXT_H8") if kernel_library is not None else None
    wire_observer = WireBufferObserver() if kernel_library is not None else None
    wire_options = {"buffer_observer": wire_observer} if wire_observer is not None else {}
    cheap = [execution.affine(cheap_model, node) if execution else IncrementalAffine(cheap_model) for node in range(9)]
    full = [execution.mlp(full_model, node) if execution else IncrementalMLP(full_model) for node in range(9)]
    receiver = ReceiverCache([float(cheap_model["input_scale"]) * float(cheap_model["weight_scale"]),
                              float(full_model["output_scale"])], observe_buffers=kernel_library is not None, **wire_options)
    codes = np.full((9, 10), 26, dtype=np.uint8)
    generations = np.zeros(9, dtype=np.uint32)
    valid = np.zeros(9, dtype=np.uint8)
    # The flattened state deliberately does not instantiate CausalBeliefState.
    # Its independent arrays nevertheless account for the same accepted causal
    # transitions and use -1 solely as the host representation of no prior
    # u32 decision-clock update.
    last_decision = np.full(9, -1, dtype=np.int64)
    deliveries = [empty_belief_counters() for _ in range(9)]
    supplied, missing = _instrumentation(instrumentation)
    typed_policy_counters = empty_policy_counters()
    cost = {"gate_macs": 0, "score_tx_application_bytes": 0,
            "score_rx_application_bytes": 0, "feedback_tx_application_bytes": 0,
            "feedback_rx_application_bytes": 0, "score_messages": 0, "feedback_messages": 0}
    pending, ticks = None, []
    buffers = RuntimeBufferTracker()
    def validate_delivery(row, node, tick):
        if last_decision[node] >= 0 and tick < last_decision[node]:
            raise ValueError("compiled decision tick rewinds")
        if row["generation_tick"] >= tick:
            raise ValueError("compiled feedback cannot be current or future")
        if valid[node] and row["generation_tick"] <= generations[node]:
            raise ValueError("compiled feedback generation rewinds")
    def deliver(row, node, tick, packet):
        record_belief_receive(deliveries[node], had_last_decision=last_decision[node] >= 0,
                              had_valid=bool(valid[node]))
        if wire_observer is not None:
            wire_observer.belief_copy(row["codes"], tick=tick, node_id=node, packet=packet)
        codes[node] = row["codes"]
        generations[node], valid[node] = row["generation_tick"], 1
        last_decision[node] = tick
    for offset in range(60):
        tick = 21 + offset
        buffers.begin_tick(tick)
        if pending is not None:
            if wire_observer is not None:
                for node in range(9):
                    row = decode_feedback(pending, **wire_options)
                    validate_delivery(row, node, tick)
                    deliver(row, node, tick, pending)
                    del row
            else:
                row = decode_feedback(pending)
                for node in range(9): validate_delivery(row, node, tick)
                for node in range(9): deliver(row, node, tick, pending)
            pending = None
            buffers.set_count("pending_feedback_payload", 0)
        contexts, reports, actions = [], [], []
        buffers.set_count("current_q_row", 1)
        for node in range(9):
            if last_decision[node] >= 0 and tick < last_decision[node]:
                raise ValueError("compiled decision tick rewinds")
            if valid[node] and tick <= generations[node]:
                raise ValueError("compiled feedback cannot be exposed at generation tick")
            record_belief_before_decision(
                deliveries[node],
                had_last_decision=last_decision[node] >= 0,
                valid=bool(valid[node]),
            )
            last_decision[node] = tick
            age = min(8, tick - int(generations[node])) if valid[node] else 8
            contexts.append({"codes": codes[node].tolist(), "age": age,
                             "generation_tick": int(generations[node]) if valid[node] else None})
            current_q = q[offset, node]
            current_cheap = cheap[node].infer(current_q)
            if execution is not None:
                execution.return_observer.checkpoint("gate_input", tick=tick, node=node)
            if gate_execution is not None:
                gain, refine = gate_execution.decide(current_cheap, codes[node], age, node, tick,
                                                      counters=typed_policy_counters)
            else:
                features = encode_features(current_cheap, codes[node], age, node,
                                           gate_model["fit_logit_max_abs_accumulator"], counters=typed_policy_counters)
                gain, refine = gate_action(gate_model, features, threshold, counters=typed_policy_counters)
                del features
            if refine:
                del current_cheap
                current_cheap = None
                selected = full[node].infer(current_q)
            else:
                selected = current_cheap
            branch = 1 if refine else 0
            if execution is not None:
                execution.return_observer.checkpoint("score_encode", tick=tick, node=node)
            packet = encode_score(tick, node, branch, selected, **wire_options)
            del selected
            if current_cheap is not None:
                del current_cheap
                current_cheap = None
            del current_q
            buffers.set_count("retained_score_packets", 1)
            if execution is not None:
                execution.return_observer.checkpoint("receiver_ingest", tick=tick, node=node)
            receiver.ingest(packet, tick)
            reports.append(packet)
            del packet
            buffers.set_count("retained_score_packets", 0)
            actions.append({"active": True, "branch": "full" if refine else "cheap",
                            "full": bool(refine), "cheap": True, "gain": int(gain)})
            cost["gate_macs"] += 30
            cost["score_messages"] += 1
            cost["score_tx_application_bytes"] += 46
            cost["score_rx_application_bytes"] += 46
        buffers.set_count("current_q_row", 0)
        if execution is not None:
            execution.return_observer.checkpoint("receiver_fuse", tick=tick)
        fused = receiver.fuse(decision_tick=tick, required_current_nodes=tuple(range(9)))
        buffers.set_count("receiver_prediction", 1)
        feedback = None
        if offset % 8 == 0:
            feedback = receiver.feedback(tick, fused)
            pending = feedback
            buffers.set_count("pending_feedback_payload", 1)
            cost["feedback_messages"] += 9
            cost["feedback_tx_application_bytes"] += 135
            cost["feedback_rx_application_bytes"] += 135
        ticks.append({"tick": tick, "contexts": contexts, "actions": actions,
                      "score_messages": reports, "feedback_message": feedback,
                      "report_count": 9, "receiver_prediction": fused})
        del fused, feedback
        buffers.set_count("receiver_prediction", 0)
        buffers.end_tick()
    if pending is not None:
        raise AssertionError("H8 final feedback must already be delivered by t80")
    result = {"mode": "HELD_CONTEXT_H8", "ticks": ticks, "input_feature_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
            "kernel_counters": {"cheap": _kernel_cost(cheap), "full": _kernel_cost(full)},
            "typed_policy_counters": typed_policy_counters,
            "runtime_buffer_record": buffers.record(mode="HELD_CONTEXT_H8", selected_static_node=None,
                                                     input_feature_sha256=hashlib.sha256(q.tobytes()).hexdigest()),
            "logical_memory": logical_memory_record(cheap_model=cheap_model, full_model=full_model,
                gate_model=gate_model, needs_cheap=True, needs_full=True, mode="HELD_CONTEXT_H8"),
            "costs": {"policy_kernel": cost, "frontend_instrumentation": supplied,
                      "cost_coverage": {"complete": False, "missing_required_typed_fields": missing,
                                        "no_physical_energy_latency_or_memory_claim": True}},
            "receiver_counters": receiver.logical_counts(), "node_feedback_counters": deliveries,
            "terminal_feedback_deliveries": [], "compiled_h8_twin": None}
    if execution is not None: result["kernel_execution_record"] = execution.record(result["input_feature_sha256"])
    if execution is not None: result["caller_return_execution_record"] = execution.caller_return_record(result["input_feature_sha256"])
    if execution is not None:
        setup = execution.setup_record(result["input_feature_sha256"])
        if setup is not None: result["kernel_setup_execution_record"] = setup
    if execution is not None: result["receiver_buffer_execution_record"] = receiver.buffer_execution_record()
    if gate_execution is not None: result["gate_execution_record"] = gate_execution.record(result["input_feature_sha256"])
    if wire_observer is not None: result["wire_buffer_execution_record"] = wire_observer.record(mode="HELD_CONTEXT_H8", input_feature_sha256=result["input_feature_sha256"])
    return result
