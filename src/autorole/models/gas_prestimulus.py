"""Frozen t20 full-inference control for the gas paid-context comparison."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping

import numpy as np

from .gas_buffers import RuntimeBufferTracker
from .gas_caller_ownership import CallerOwnership, local_initialization_record, validate_ownership_backend
from .gas_policy import _instrumentation, _kernel_cost, _wire
from .gas_policy_accounting import empty_policy_counters, logical_memory_record
from .int8_incremental import IncrementalMLP
from .int8_mlp import _validate
from .gas_kernel_execution import KernelExecution, validate_kernel_library
from autorole.data.gas_wire_buffers import WireBufferObserver


_MODE = "PRESTIMULUS_FULL"


def _q20(value: object) -> np.ndarray:
    from .gas_validation_payloads import validation_scope
    with validation_scope('prestimulus_row_validation') as v:
        q = v.asarray('codes', value)
        if q.shape != (9, 32) or q.dtype != np.int8 or v.call('codes_any','any',v.call('codes_minus128','equal',q,-128)):
            raise ValueError("q20 must be [9, 32] int8 codes without -128")
    return q


def validate_prestimulus_model(full_model: Mapping[str, object]) -> None:
    """Require the separately supplied frozen PRESTIMULUS_FULL 32/32/10 ABI."""
    dimension, hidden, classes, *_ = _validate(full_model)
    if (dimension, hidden, classes) != (32, 32, 10):
        raise ValueError("PRESTIMULUS_FULL requires dimension=32, hidden=32, n_classes=10")


def prestimulus_training_rows(q20_by_trial: object, labels: object) -> dict[str, object]:
    """Expand one frozen t20 row into the equal 60-readout optimizer budget.

    Repetitions preserve the trial-major/readout-major/node-major ordering and
    are explicitly not independent samples.  This performs no fit and makes
    no provenance/authentication claim about a later supplied model.
    """
    q = np.asarray(q20_by_trial)
    y = np.asarray(labels)
    if q.ndim != 3 or q.shape[1:] != (9, 32) or q.shape[0] < 1 or q.dtype != np.int8 or np.any(q == -128):
        raise ValueError("q20_by_trial must be nonempty [T, 9, 32] int8 without -128")
    if y.shape != (q.shape[0],) or y.dtype.kind not in "iu" or np.any(y < 0) or np.any(y > 9):
        raise ValueError("labels must be [T] integer codes in [0, 9]")
    rows = np.repeat(q[:, None, :, :], 60, axis=1).reshape(q.shape[0] * 60 * 9, 32)
    repeated = np.repeat(y, 60 * 9).astype(np.int64, copy=False)
    weights = np.ones(len(repeated), dtype=np.float64)
    return {"q": rows, "labels": repeated, "weights": weights,
            "metadata": {"order": "trial_major/readout_major/node_major", "readout_repetitions": 60,
                         "views_per_trial": 540, "repetitions_are_independent_samples": False,
                         "scope": "row preparation only; source/model provenance remains caller responsibility"}}


def rollout_prestimulus_full(q20: object, full_model: Mapping[str, object], *,
                              instrumentation: Mapping[str, int] | None = None, kernel_library=None,
                              observe_ownership: bool = False, observe_finite_payloads: bool = False) -> dict[str, object]:
    """Run the fixed t20 full branch, then reuse its one fused prediction.

    ``full_model`` is supplied by the caller as the separately trained
    prestimulus model; this primitive neither trains nor substitutes an
    early-policy model.
    """
    validate_kernel_library(kernel_library); validate_prestimulus_model(full_model)
    if type(observe_ownership) is not bool or (observe_ownership and kernel_library is None):
        raise ValueError('ownership observation requires concrete kernels')
    if observe_ownership: validate_ownership_backend(kernel_library, _MODE)
    if type(observe_finite_payloads) is not bool or observe_finite_payloads and not observe_ownership:
        raise ValueError('finite payload observation requires ownership observation')
    clock_options = {'typed_clock': True} if observe_finite_payloads else {}
    caller = CallerOwnership() if observe_ownership else None
    q = _q20(q20)
    digest = hashlib.sha256(q.tobytes()).hexdigest()
    wire = _wire()
    execution = KernelExecution(kernel_library, _MODE) if kernel_library is not None else None
    wire_observer = WireBufferObserver() if kernel_library is not None else None
    wire_options = {"buffer_observer": wire_observer} if wire_observer is not None else {}
    full = [execution.mlp(full_model, node) if execution else IncrementalMLP(full_model) for node in range(9)]
    scale = float(full_model["output_scale"])
    receiver = wire.ReceiverCache([scale, scale], observe_buffers=kernel_library is not None, **wire_options, **clock_options)
    supplied, missing = _instrumentation(instrumentation)
    buffers = RuntimeBufferTracker()
    cost = {"gate_macs": 0, "score_tx_application_bytes": 0, "score_rx_application_bytes": 0,
            "feedback_tx_application_bytes": 0, "feedback_rx_application_bytes": 0,
            "score_messages": 0, "feedback_messages": 0}
    audit_context = {"codes": [26] * 10, "age": 8, "generation_tick": None}
    buffers.begin_tick(20); buffers.set_count("current_q_row", 1)
    reports, actions = [], []
    for node, kernel in enumerate(full):
        output = kernel.infer(q[node])
        if caller is not None:
            caller.phase('mlp', tick=20, node=node, runtime=buffers,
                         transient_bytes=execution.calls[-1]['bridge_buffers']['peak_payload_bytes'])
        if execution is not None:
            execution.return_observer.checkpoint("score_encode", tick=20, node=node)
        packet = wire.encode_score(20, node, 1, output, **wire_options)
        if caller is not None:
            caller.phase('encode_score', tick=20, node=node, runtime=buffers, transient_bytes=86)
            caller.packet('acquire', packet, kind='score', tick=20, node=node)
        del output
        buffers.set_count("retained_score_packets", 1)
        if execution is not None:
            execution.return_observer.checkpoint("receiver_ingest", tick=20, node=node)
        receiver.ingest(packet, 20)
        if caller is not None:
            caller.phase('receiver_ingest', tick=20, node=node, runtime=buffers, transient_bytes=40)
        buffers.set_count("retained_score_packets", 0)
        reports.append(packet)
        if caller is not None: caller.packet('audit_transfer', packet, kind='score', tick=20, node=node)
        del packet
        actions.append({"active": True, "branch": "full", "full": True, "cheap": False, "gain": None})
        cost["score_messages"] += 1; cost["score_tx_application_bytes"] += 46; cost["score_rx_application_bytes"] += 46
    # The t20 q payload has no later consumer.  Audit report retention is
    # separate from this logical live-input lifetime.
    del q, q20
    buffers.set_count("current_q_row", 0)
    if execution is not None:
        execution.return_observer.checkpoint("receiver_fuse", tick=20)
    fused = receiver.fuse(decision_tick=20, required_current_nodes=tuple(range(9)))
    if caller is not None:
        caller.phase('receiver_fuse', tick=20, runtime=buffers,
                     transient_bytes=receiver.buffer_execution_record()['fusions'][-1]['peak_payload_bytes'])
        caller.prediction('acquire', fused, tick=20)
    buffers.set_count("receiver_prediction", 1); buffers.alias("held_prediction", "receiver_prediction")
    initialization = {"tick": 20, "contexts": [dict(audit_context) for _ in range(9)], "actions": actions,
                      "score_messages": reports, "feedback_message": None, "report_count": 9,
                      "receiver_prediction": fused}
    buffers.end_tick()
    ticks = []
    for tick in range(21, 81):
        buffers.begin_tick(tick)
        ticks.append({"tick": tick, "contexts": [dict(audit_context) for _ in range(9)],
                      "actions": [{"active": False, "branch": "OFF", "full": False, "cheap": False, "gain": None} for _ in range(9)],
                      "score_messages": [], "feedback_message": None, "report_count": 0,
                      "receiver_prediction": fused})
        if tick == 80:
            if caller is not None: caller.prediction('audit_transfer', fused, tick=80)
            buffers.release_alias("held_prediction"); buffers.set_count("receiver_prediction", 0)
        buffers.end_tick()
    del fused
    result = {"mode": _MODE, "selected_static_node": None, "input_feature_sha256": digest,
            "initialization": initialization, "ticks": ticks,
            "kernel_counters": {"cheap": _kernel_cost([]), "full": _kernel_cost(full)},
            "typed_policy_counters": empty_policy_counters(),
            "runtime_buffer_record": buffers.record(mode=_MODE, selected_static_node=None, input_feature_sha256=digest),
            "logical_memory": logical_memory_record(cheap_model={}, full_model=full_model, gate_model=None,
                                                      needs_cheap=False, needs_full=True, mode=_MODE),
            "costs": {"policy_kernel": cost, "frontend_instrumentation": supplied,
                      "cost_coverage": {"complete": False, "missing_required_typed_fields": missing,
                                        "no_physical_energy_latency_or_memory_claim": True}},
            "receiver_counters": receiver.logical_counts(),
            "node_feedback_counters": [wire.empty_belief_counters() for _ in range(9)],
            "terminal_feedback_deliveries": [], "compiled_h8_twin": None}
    if execution is not None: result["kernel_execution_record"] = execution.record(digest)
    if execution is not None: result["caller_return_execution_record"] = execution.caller_return_record(digest)
    if execution is not None:
        setup = execution.setup_record(digest)
        if setup is not None: result["kernel_setup_execution_record"] = setup
    if execution is not None: result["receiver_buffer_execution_record"] = receiver.buffer_execution_record()
    if wire_observer is not None: result["wire_buffer_execution_record"] = wire_observer.record(mode=_MODE, input_feature_sha256=digest)
    if caller is not None:
        result['ownership_execution_record'] = dict(
            schema='autorole.gas-constructor-caller.v1', mode=_MODE, input_feature_sha256=digest,
            caller=caller.record(mode=_MODE, digest=digest), receiver=receiver.initialization_record(),
            beliefs=[], gate=None, local_policy=local_initialization_record(_MODE, None, None, None, None), frontends=None)
    if observe_finite_payloads:
        result['finite_payload_execution_record'] = dict(
            schema='autorole.gas-finite-payloads.v1', mode=_MODE, input_feature_sha256=digest,
            receiver_clock=receiver.clock_execution_record(), belief_clocks=[], cache_l1_calls=[])
    return result


__all__ = ["prestimulus_training_rows", "rollout_prestimulus_full", "validate_prestimulus_model"]
