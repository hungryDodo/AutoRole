"""Causal policy rollouts for the frozen gas paid-context pilot.

This is an actor/replay primitive: inputs are already-quantized native ticks
and FIT-selected numeric artifacts only.  It intentionally has no labels,
source-data loading, fitting, or physical-cost conversion.
"""
from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module

import numpy as np
import hashlib

from .gas_gate import encode_features, gate_action
from .gas_validation_payloads import validation_scope
from .gas_policy_accounting import add as _count, empty_policy_counters, logical_memory_record
from .gas_buffers import RuntimeBufferTracker
from .gas_caller_ownership import CallerOwnership, local_initialization_record, validate_ownership_backend
from .int8_incremental import IncrementalAffine, IncrementalMLP
from .gas_kernel_execution import KernelExecution, validate_kernel_library
from .gas_gate_execution import make_gate_execution
from autorole.data.gas_wire_buffers import WireBufferObserver


_MODES = {"FULL", "CHEAP", "BEST_STATIC", "LOCAL_EXIT", "DIRECT_CONTEXT_H1",
          "HELD_CONTEXT_H8", "CONTEXT_ONLY", "CONTEXT_ONLY_FULL", "LOCAL_CACHE"}
_CONTEXT = {"DIRECT_CONTEXT_H1", "HELD_CONTEXT_H8"}


def _codes(q: object) -> np.ndarray:
    with validation_scope('full_input_validation') as v:
        q = v.asarray('codes', q)
        if q.ndim != 3 or q.shape[1:] != (9, 32) or q.dtype != np.int8 or q.shape[0] != 60 or v.call('codes_any','any',v.call('codes_minus128','equal',q,-128)):
            raise ValueError("q must be frozen [60, 9, 32] int8 codes without -128")
    return q


def _wire():
    """Load the sole canonical wire implementation at rollout time."""
    wire = import_module("autorole.data.gas_wire")
    required = ("encode_score", "decode_score", "encode_feedback", "decode_feedback", "CausalBeliefState", "ReceiverCache", "empty_belief_counters")
    if any(not hasattr(wire, name) for name in required):
        raise RuntimeError("gas_wire canonical API is incomplete")
    return wire


def _state_fields(value: object) -> tuple[np.ndarray, int, int | None]:
    """Accept the canonical state record without imposing its representation."""
    if isinstance(value, Mapping):
        codes, age, generation = value["probability_codes"], value["age"], value.get("generation_tick")
    elif isinstance(value, tuple):
        codes, age, *tail = value; generation = tail[0] if tail else None
    else:
        codes, age, generation = value.codes, value.age, getattr(value, "generation_tick", None)
    codes = np.asarray(codes)
    if codes.shape != (10,) or codes.dtype != np.uint8 or not 0 <= int(age) <= 8:
        raise RuntimeError("invalid canonical belief state")
    return codes, int(age), None if generation is None else int(generation)


def _kernel_cost(kernels: list[object | None]) -> dict[str, int]:
    total: dict[str, int] = {}
    for kernel in kernels:
        if kernel is None:
            continue
        for key, value in kernel.counters.items():
            total[key] = total.get(key, 0) + int(value)
    return total


def _instrumentation(value: object) -> tuple[dict[str, int], list[str]]:
    required = ("sensing_samples", "decimal_parse_frontend_work", "buffer_reads_bytes", "buffer_writes_bytes")
    if value is None:
        return {}, list(required) + ["receiver_typed_costs", "model_memory", "gate_nonmac_primitives", "frontend_subcosts"]
    if not isinstance(value, Mapping):
        raise ValueError("instrumentation must be a mapping")
    result: dict[str, int] = {}
    for key, raw in value.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)) or raw < 0:
            raise ValueError("instrumentation values must be nonnegative integers")
        result[str(key)] = int(raw)
    return result, [key for key in required if key not in result] + ["receiver_typed_costs", "model_memory", "gate_nonmac_primitives", "frontend_subcosts"]


def rollout_policy(q: object, cheap_model: Mapping[str, object], full_model: Mapping[str, object], *,
                   mode: str, gate_model: Mapping[str, object] | None = None, threshold: int | None = None,
                   local_gate_model: Mapping[str, object] | None = None, local_threshold: int | None = None,
                   static_node: int | None = None, cache_threshold: int | None = None,
                   instrumentation: Mapping[str, int] | None = None, kernel_library=None,
                   observe_ownership: bool = False, observe_finite_payloads: bool = False) -> dict[str, object]:
    """Roll the frozen actor from its historical validated ndarray input."""
    return _rollout_policy_rows(iter(_codes(q)), cheap_model, full_model, mode=mode,
                                gate_model=gate_model, threshold=threshold,
                                local_gate_model=local_gate_model, local_threshold=local_threshold,
                                static_node=static_node, cache_threshold=cache_threshold,
                                instrumentation=instrumentation, kernel_library=kernel_library,
                                observe_ownership=observe_ownership, observe_finite_payloads=observe_finite_payloads)


def _rollout_policy_rows(rows: object, cheap_model: Mapping[str, object], full_model: Mapping[str, object], *,
                         mode: str, gate_model: Mapping[str, object] | None = None, threshold: int | None = None,
                         local_gate_model: Mapping[str, object] | None = None, local_threshold: int | None = None,
                         static_node: int | None = None, cache_threshold: int | None = None,
                         instrumentation: Mapping[str, int] | None = None, kernel_library=None,
                         observe_ownership: bool = False, observe_finite_payloads: bool = False) -> dict[str, object]:
    """Roll one 60-tick, nine-node trial under a named frozen control.

    Reports/actions are retained per node and tick.  `contexts[t,n]` is always
    the belief available before that node's branch at tick `t`, hence never a
    current remote score.  The independent flattened H8 twin is supplied by a
    separate module; this trace explicitly leaves it pending.
    """
    validate_kernel_library(kernel_library)
    if type(observe_ownership) is not bool or (observe_ownership and kernel_library is None):
        raise ValueError("ownership observation requires a concrete kernel library")
    if observe_ownership: validate_ownership_backend(kernel_library, mode)
    if type(observe_finite_payloads) is not bool or observe_finite_payloads and not observe_ownership:
        raise ValueError('finite payload observation requires ownership observation')
    clock_options = {'typed_clock': True} if observe_finite_payloads else {}
    l1_calls = []
    caller = CallerOwnership() if observe_ownership else None
    if mode not in _MODES: raise ValueError("unknown gas policy mode")
    if mode == "BEST_STATIC" and (not isinstance(static_node, int) or not 0 <= static_node < 9):
        raise ValueError("BEST_STATIC requires static_node in [0, 8]")
    if mode == "LOCAL_CACHE" and cache_threshold not in (0, 16, 64):
        raise ValueError("LOCAL_CACHE requires cache_threshold 0, 16, or 64")
    if mode in _CONTEXT | {"LOCAL_EXIT"}:
        selected_model = local_gate_model if mode == "LOCAL_EXIT" else gate_model
        selected_threshold = local_threshold if mode == "LOCAL_EXIT" else threshold
        if selected_model is None or selected_threshold is None: raise ValueError("gain-gated mode requires FIT gate model and threshold")
    wire = _wire()
    needs_cheap = mode not in {"FULL", "BEST_STATIC", "CONTEXT_ONLY_FULL"}
    needs_full = mode != "CHEAP" and mode != "CONTEXT_ONLY"
    execution = KernelExecution(kernel_library, mode) if kernel_library is not None else None
    gate_execution = (make_gate_execution(kernel_library, selected_model, selected_threshold, mode)
                      if kernel_library is not None and mode in _CONTEXT | {"LOCAL_EXIT"} else None)
    if caller is not None and mode in _CONTEXT | {"LOCAL_EXIT"} and gate_execution is None:
        raise ValueError("ownership observation requires concrete gate execution")
    wire_observer = WireBufferObserver() if kernel_library is not None else None
    wire_options = {"buffer_observer": wire_observer} if wire_observer is not None else {}
    cheap = [(execution.affine(cheap_model, node) if execution else IncrementalAffine(cheap_model)) if needs_cheap else None for node in range(9)]
    full = [(execution.mlp(full_model, node) if execution else IncrementalMLP(full_model)) if needs_full and (mode != "BEST_STATIC" or node == static_node) else None for node in range(9)]
    uses_belief = mode in _CONTEXT
    beliefs = [wire.CausalBeliefState(**({"node_id": node, **wire_options} if wire_observer is not None else {}), **clock_options)
               for node in range(9)] if uses_belief else []
    audit_codes = np.full(10, 26, dtype=np.uint8)
    cheap_scale, full_scale = float(cheap_model["input_scale"]) * float(cheap_model["weight_scale"]), float(full_model["output_scale"])
    receiver = wire.ReceiverCache([cheap_scale, full_scale], observe_buffers=kernel_library is not None, **wire_options, **clock_options)
    # Only LOCAL_CACHE retains full input/output.  LOCAL_EXIT needs just its
    # sentinel-capable previous-full tick; the other modes allocate neither.
    cache_input = np.zeros((9, 32), dtype=np.int8) if mode == "LOCAL_CACHE" else None
    cache_output = np.zeros((9, 10), dtype=np.int32) if mode == "LOCAL_CACHE" else None
    cache_valid = np.zeros(9, dtype=np.uint8) if mode == "LOCAL_CACHE" else None
    local_exit_tick = np.zeros(9, dtype=np.uint32) if mode == "LOCAL_EXIT" else None
    local_initialization = (local_initialization_record(mode, cache_input, cache_output, cache_valid, local_exit_tick)
                            if caller is not None else None)
    ticks: list[dict[str, object]] = []; pending: list[object] = []; held_prediction = None
    typed_policy_counters = empty_policy_counters()
    supplementary_work = ({
        "local_cache_valid_comparisons": 0,
        "local_exit_tick_zero_comparisons": 0,
        "local_exit_age_subtracts": 0,
        "local_exit_age_clamp_comparisons": 0,
    } if mode in {"LOCAL_CACHE", "LOCAL_EXIT"} else None)
    first_full_tick_by_node: list[int | None] = [None] * 9
    cost = {"gate_macs": 0, "score_tx_application_bytes": 0,
            "score_rx_application_bytes": 0, "feedback_tx_application_bytes": 0,
            "feedback_rx_application_bytes": 0, "score_messages": 0, "feedback_messages": 0}
    supplied, missing = _instrumentation(instrumentation)
    row_iterator = iter(rows)
    input_feature_digest = hashlib.sha256()
    buffers = RuntimeBufferTracker()
    for offset in range(60):
        tick = 21 + offset
        buffers.begin_tick(tick)
        # Logical delivery is before the next decision only; no same-tick feedback enters a branch.
        if uses_belief:
            for packet in pending:
                for belief in beliefs: belief.receive(packet, tick)
                if caller is not None:
                    caller.packet('audit_transfer', packet, kind='feedback', tick=int.from_bytes(packet[:4], 'little'))
                del packet
        pending = []
        buffers.set_count("pending_feedback_payload", 0)
        contexts = ([_state_fields(belief.before_decision(tick)) for belief in beliefs] if uses_belief
                    else [(audit_codes, 8, None)] * 9)
        if caller is not None and uses_belief:
            for context_node, context in enumerate(contexts):
                caller.array(context[0], 'belief_context', tick=tick, node=context_node)
            del context
        reports: list[object] = []; actions: list[dict[str, object]] = []
        current_q = None
        for node in range(9):
            active = mode not in {"BEST_STATIC"} or node == static_node
            one_shot = mode in {"CONTEXT_ONLY", "CONTEXT_ONLY_FULL"} and offset > 0
            if one_shot or not active:
                actions.append({"active": False, "branch": "OFF", "full": False, "cheap": False, "gain": None})
                continue
            if current_q is None:
                try:
                    current_q = next(row_iterator)
                except StopIteration as exc:
                    raise ValueError("policy readout stream ended before required actor tick") from exc
                with validation_scope('current_row_validation') as v:
                    current_q = v.asarray('codes', current_q)
                    if current_q.shape != (9, 32) or current_q.dtype != np.int8 or v.call('codes_any','any',v.call('codes_minus128','equal',current_q,-128)):
                        raise ValueError("streamed readout must be current [9, 32] int8 codes without -128")
                input_feature_digest.update(current_q.tobytes())
                buffers.set_count("current_q_row", 1)
            branch, output, scale, sent = "cheap", None, cheap_scale, True
            use_full = mode in {"FULL", "BEST_STATIC", "CONTEXT_ONLY_FULL"}
            use_cheap = mode not in {"FULL", "BEST_STATIC", "CONTEXT_ONLY_FULL"}
            if mode == "LOCAL_CACHE":
                assert cache_input is not None and cache_output is not None and cache_valid is not None
                # The valid byte gates the first refresh.  A subsequent L1
                # check reads 32 cached codes and explicitly charges each
                # subtract/absolute/add/comparison primitive.
                typed_policy_counters["local_cache_state_read_bytes"] += 1
                assert supplementary_work is not None
                supplementary_work["local_cache_valid_comparisons"] += 1
                if cache_valid[node]:
                    typed_policy_counters["local_cache_state_read_bytes"] += 32
                    _count(typed_policy_counters, local_cache_l1_subtracts=32,
                           local_cache_l1_abs_sign_comparisons=32, local_cache_l1_reduction_adds=32)
                    if observe_finite_payloads:
                        from .gas_cache_l1 import observe_cache_l1
                        delta, l1 = observe_cache_l1(current_q[node], cache_input[node], source_ref=dict(record='cache_l1', ordinal=len(l1_calls), tick=tick, node=node))
                        l1_calls.append(dict(tick=tick, node=node, runtime_components=buffers.live_payloads(), record=l1))
                    else:
                        delta = int(np.abs(current_q[node].astype(np.int16) - cache_input[node].astype(np.int16)).sum())
                else:
                    delta = 999
                _count(typed_policy_counters, local_cache_threshold_comparisons=1)
                refresh = delta > cache_threshold
                use_full, use_cheap, sent = refresh, True, refresh
            cheap_output = cheap[node].infer(current_q[node]) if use_cheap else None
            if caller is not None and use_cheap:
                caller.phase('affine', tick=tick, node=node, runtime=buffers,
                             transient_bytes=execution.calls[-1]['bridge_buffers']['peak_payload_bytes'])
            gain = None
            if mode in _CONTEXT | {"LOCAL_EXIT"}:
                context_codes, age, _ = contexts[node]
                if mode == "LOCAL_EXIT":
                    # UINT8 128 maps exactly to signed feature code zero, making
                    # the local-ablation probability block truly zero.
                    context_codes = np.full(10, 128, dtype=np.uint8)
                    if caller is not None:
                        caller.array(context_codes, 'local_exit_context', tick=tick, node=node)
                    assert local_exit_tick is not None
                    typed_policy_counters["local_exit_tick_state_read_bytes"] += 4
                    assert supplementary_work is not None
                    supplementary_work["local_exit_tick_zero_comparisons"] += 1
                    if local_exit_tick[node] == 0:
                        age = 8
                    else:
                        supplementary_work["local_exit_age_subtracts"] += 1
                        supplementary_work["local_exit_age_clamp_comparisons"] += 1
                        age = min(8, tick - int(local_exit_tick[node]))
                if execution is not None:
                    execution.return_observer.checkpoint("gate_input", tick=tick, node=node)
                if gate_execution is not None:
                    gain, use_full = gate_execution.decide(cheap_output, context_codes, age, node, tick,
                                                           counters=typed_policy_counters)
                    if caller is not None:
                        caller.phase('gate', tick=tick, node=node, runtime=buffers,
                                     transient_bytes=40+gate_execution.calls[-1]['bridge_buffers']['peak_payload_bytes'])
                else:
                    gain_features = encode_features(cheap_output, context_codes, age, node,
                                                    (local_gate_model if mode == "LOCAL_EXIT" else gate_model)["fit_logit_max_abs_accumulator"],
                                                    counters=typed_policy_counters)
                    gain, use_full = gate_action(local_gate_model if mode == "LOCAL_EXIT" else gate_model, gain_features,
                                                 local_threshold if mode == "LOCAL_EXIT" else threshold,
                                                 counters=typed_policy_counters)
                    del gain_features
                # Kept as a scalar compatibility aggregate.  The detailed
                # schema above is normative and must not be summed again.
                cost["gate_macs"] += 30
                del context_codes
            if use_full:
                if full[node] is None: raise RuntimeError("full kernel was not instantiated for an actual call")
                if cheap_output is not None:
                    del cheap_output
                    cheap_output = None
                output, scale, branch = full[node].infer(current_q[node]), full_scale, "full"
                if caller is not None:
                    caller.phase('mlp', tick=tick, node=node, runtime=buffers,
                                 transient_bytes=execution.calls[-1]['bridge_buffers']['peak_payload_bytes'])
                if supplementary_work is not None and first_full_tick_by_node[node] is None:
                    first_full_tick_by_node[node] = tick
                if mode == "LOCAL_CACHE":
                    assert cache_input is not None and cache_output is not None and cache_valid is not None
                    cache_input[node], cache_output[node], cache_valid[node] = current_q[node], output, 1
                    _count(typed_policy_counters, local_cache_state_write_bytes=73, local_cache_refreshes=1)
                elif mode == "LOCAL_EXIT":
                    assert local_exit_tick is not None
                    local_exit_tick[node] = tick
                    typed_policy_counters["local_exit_tick_state_write_bytes"] += 4
            elif mode == "LOCAL_CACHE":
                assert cache_output is not None
                if cheap_output is not None:
                    # The cheap return only fed the cache refresh decision.
                    del cheap_output
                    cheap_output = None
                typed_policy_counters["local_cache_state_read_bytes"] += 40
                output, scale, branch = cache_output[node].copy(), full_scale, "cached_full"
                if caller is not None:
                    caller.array(output, 'cache_output_copy', tick=tick, node=node)
                    caller.phase('cache_hit', tick=tick, node=node, runtime=buffers)
            else:
                output = cheap_output
            if output is None: raise RuntimeError("policy selected no report output")
            actions.append({"active": True, "branch": branch, "full": bool(use_full), "cheap": bool(use_cheap), "gain": None if gain is None else int(gain)})
            if sent:
                if execution is not None:
                    # Capture the selected concrete return before score encoding
                    # can copy it into a packet.
                    execution.return_observer.checkpoint("score_encode", tick=tick, node=node)
                packet = wire.encode_score(tick, node, 1 if branch == "full" else 0, output, **wire_options)
                if caller is not None:
                    caller.phase('encode_score', tick=tick, node=node, runtime=buffers, transient_bytes=86)
                    caller.packet('acquire', packet, kind='score', tick=tick, node=node)
                # The encoded packet owns its score bytes; no model return may
                # remain live across receiver ingestion.
                del output
                if cheap_output is not None:
                    del cheap_output
                    cheap_output = None
                # Receiver ingest is immediate; ``reports`` is audit-only and
                # deliberately does not make nine packets production-live.
                buffers.set_count("retained_score_packets", 1)
                reports.append(packet); cost["score_messages"] += 1; cost["score_tx_application_bytes"] += 46; cost["score_rx_application_bytes"] += 46
                if execution is not None:
                    execution.return_observer.checkpoint("receiver_ingest", tick=tick, node=node)
                receiver.ingest(packet, tick)
                if caller is not None:
                    caller.phase('receiver_ingest', tick=tick, node=node, runtime=buffers, transient_bytes=40)
                    caller.packet('audit_transfer', packet, kind='score', tick=tick, node=node)
                del packet
                buffers.set_count("retained_score_packets", 0)
            else:
                # LOCAL_CACHE cache hits have neither a selected model return
                # nor a score packet to retain.
                del output
        if current_q is not None:
            del current_q
            current_q = None
        buffers.set_count("current_q_row", 0)
        # Cache fusion is explicit even when no fresh LOCAL_CACHE report arrived.
        if mode in {"CONTEXT_ONLY", "CONTEXT_ONLY_FULL"} and offset > 0:
            fused = held_prediction
        else:
            required = () if mode == "LOCAL_CACHE" else tuple(a for a in range(9) if actions[a]["active"])
            if execution is not None:
                execution.return_observer.checkpoint("receiver_fuse", tick=tick)
            fused = receiver.fuse(decision_tick=tick, required_current_nodes=required,
                                  active_nodes=tuple(range(9)) if mode == "LOCAL_CACHE" else None)
            if caller is not None:
                caller.phase('receiver_fuse', tick=tick, runtime=buffers,
                             transient_bytes=receiver.buffer_execution_record()['fusions'][-1]['peak_payload_bytes'])
                caller.prediction('acquire', fused, tick=tick)
            buffers.set_count("receiver_prediction", 1)
            if mode in {"CONTEXT_ONLY", "CONTEXT_ONLY_FULL"}:
                held_prediction = fused
                buffers.alias("held_prediction", "receiver_prediction")
        feedback_packet = None
        if mode in _CONTEXT and (mode == "DIRECT_CONTEXT_H1" or offset % 8 == 0):
            packet = receiver.feedback(tick, fused)
            if caller is not None:
                caller.phase('encode_feedback', tick=tick, runtime=buffers, transient_bytes=15)
                caller.packet('acquire', packet, kind='feedback', tick=tick)
            pending.append(packet); cost["feedback_messages"] += 9; cost["feedback_tx_application_bytes"] += 9 * 15; cost["feedback_rx_application_bytes"] += 9 * 15
            buffers.set_count("pending_feedback_payload", len(pending))
            feedback_packet = packet
            del packet
        ticks.append({"tick": tick, "contexts": [{"codes": c.tolist(), "age": age, "generation_tick": generation} for c, age, generation in contexts],
                      "actions": actions, "score_messages": reports, "feedback_message": feedback_packet,
                      "report_count": len(reports), "receiver_prediction": fused})
        del contexts, feedback_packet
        if mode in {"CONTEXT_ONLY", "CONTEXT_ONLY_FULL"} and offset == 59:
            if caller is not None: caller.prediction('audit_transfer', fused, tick=tick)
            held_prediction = None
            buffers.release_alias("held_prediction")
            buffers.set_count("receiver_prediction", 0)
        elif mode not in {"CONTEXT_ONLY", "CONTEXT_ONLY_FULL"}:
            if caller is not None: caller.prediction('audit_transfer', fused, tick=tick)
            buffers.set_count("receiver_prediction", 0)
        del fused
        buffers.end_tick()
    terminal_deliveries = []
    # The frozen H1 schedule sends after t80. Charge and explicitly deliver
    # those queued packets at t81 without sensing, inference or a new readout.
    if uses_belief:
        if pending:
            buffers.begin_tick(81)
        for packet in pending:
            for node, belief in enumerate(beliefs):
                belief.receive(packet, 81)
                terminal_deliveries.append({"node_id": node, "delivery_tick": 81,
                                            "generation_tick": wire.decode_feedback(packet)["generation_tick"]})
            if caller is not None:
                caller.packet('audit_transfer', packet, kind='feedback', tick=int.from_bytes(packet[:4], 'little'))
            del packet
        if pending:
            pending = []
            buffers.set_count("pending_feedback_payload", 0)
            buffers.end_tick()
    selected_gate = local_gate_model if mode == "LOCAL_EXIT" else gate_model if mode in _CONTEXT else None
    result = {"mode": mode, "ticks": ticks, "kernel_counters": {"cheap": _kernel_cost(cheap), "full": _kernel_cost(full)},
              "selected_static_node": static_node if mode == "BEST_STATIC" else None,
              "input_feature_sha256": input_feature_digest.hexdigest(),
              "runtime_buffer_record": buffers.record(mode=mode, selected_static_node=static_node if mode == "BEST_STATIC" else None,
                                                       input_feature_sha256=input_feature_digest.hexdigest()),
              "typed_policy_counters": typed_policy_counters,
              "logical_memory": logical_memory_record(cheap_model=cheap_model, full_model=full_model,
                  gate_model=selected_gate, needs_cheap=needs_cheap, needs_full=needs_full, mode=mode),
              "costs": {"policy_kernel": cost, "frontend_instrumentation": supplied,
                        "cost_coverage": {"complete": False, "missing_required_typed_fields": missing,
                                          "no_physical_energy_latency_or_memory_claim": True}},
              "receiver_counters": receiver.logical_counts(),
              "node_feedback_counters": ([belief.logical_counts() for belief in beliefs] if uses_belief
                                         else [wire.empty_belief_counters() for _ in range(9)]),
              "terminal_feedback_deliveries": terminal_deliveries,
              "compiled_h8_twin": None}
    if execution is not None: result["kernel_execution_record"] = execution.record(input_feature_digest.hexdigest())
    if execution is not None: result["caller_return_execution_record"] = execution.caller_return_record(input_feature_digest.hexdigest())
    if execution is not None:
        setup = execution.setup_record(input_feature_digest.hexdigest())
        if setup is not None: result["kernel_setup_execution_record"] = setup
    if execution is not None: result["receiver_buffer_execution_record"] = receiver.buffer_execution_record()
    if gate_execution is not None: result["gate_execution_record"] = gate_execution.record(result["input_feature_sha256"])
    if wire_observer is not None: result["wire_buffer_execution_record"] = wire_observer.record(mode=mode, input_feature_sha256=result["input_feature_sha256"])
    if supplementary_work is not None:
        configuration = ({"cache_l1_threshold_i32": int(cache_threshold)} if mode == "LOCAL_CACHE"
                         else {"local_exit_threshold_i32": int(local_threshold)})
        result["supplementary_policy_work"] = {
            "schema": "autorole.gas-local-policy-work.v1",
            "mode": mode,
            "input_feature_sha256": input_feature_digest.hexdigest(),
            "configuration": configuration,
            "counters": supplementary_work,
            "first_full_tick_by_node": first_full_tick_by_node,
        }
    if caller is not None:
        result['ownership_execution_record'] = {
            'schema': 'autorole.gas-constructor-caller.v1', 'mode': mode,
            'input_feature_sha256': result['input_feature_sha256'],
            'caller': caller.record(mode=mode, digest=result['input_feature_sha256']),
            'receiver': receiver.initialization_record(),
            'beliefs': [{'node': node, 'initialization': belief.initialization_record()}
                        for node, belief in enumerate(beliefs)],
            'gate': None if gate_execution is None else gate_execution.initialization_record(),
            'local_policy': local_initialization,
            'frontends': None,
        }
    if observe_finite_payloads:
        result['finite_payload_execution_record'] = dict(
            schema='autorole.gas-finite-payloads.v1', mode=mode, input_feature_sha256=result['input_feature_sha256'],
            receiver_clock=receiver.clock_execution_record(),
            belief_clocks=[dict(node=node, record=belief.clock_execution_record()) for node, belief in enumerate(beliefs)],
            cache_l1_calls=l1_calls)
    return result


__all__ = ["rollout_policy"]
