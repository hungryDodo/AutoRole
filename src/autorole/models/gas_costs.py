"""Typed, deliberately incomplete cost reports for gas-policy rollouts.

This module derives only logical primitives evidenced by a rollout.  It does
not turn Python execution into MCU timing, energy, latency, or peak-RAM data.
"""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
import numbers
import numpy as np

from .gas_policy_accounting import empty_policy_counters


AXES = (
    "Sensing_samples", "decimal_parse_frontend_work", "buffer_reads_writes_bytes", "MACs", "adds",
    "comparisons", "integer_divisions", "requantizations", "lookups", "argmax", "softmax_log_exp",
    "TX_application_bytes", "RX_application_bytes", "messages", "model_bytes", "persistent_state_bytes",
    "peak_live_buffers",
)


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return int(value)


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _binding(binding):
    value = _mapping(binding, "binding")
    if set(value) != {"arm", "seed", "trial_id"}:
        raise ValueError("binding must contain exactly arm, seed, trial_id")
    if not isinstance(value["arm"], str) or not value["arm"]:
        raise ValueError("binding arm must be nonempty text")
    if isinstance(value["seed"], (bool, np.bool_)) or not isinstance(value["seed"], numbers.Integral) or int(value["seed"]) not in (0, 1, 2):
        raise ValueError("binding seed must be one of 0, 1, 2")
    if not isinstance(value["trial_id"], str) or not value["trial_id"]:
        raise ValueError("binding trial_id must be nonempty text")
    return {"arm": value["arm"], "seed": int(value["seed"]), "trial_id": value["trial_id"]}


def _counter_map(value, name):
    value = _mapping(value, name)
    return {str(key): _number(raw, f"{name}.{key}") for key, raw in value.items()}


def _axis(value, unit, sources, missing=()):
    if not sources:
        raise ValueError("each cost axis needs source fields")
    return {"value": value, "unit": unit, "direction": "lower_better",
            "source_fields": list(sources), "missing_components": list(missing),
            "complete": not missing}


def _rollout_parts(rollout):
    rollout = _mapping(rollout, "rollout")
    costs = _mapping(rollout.get("costs"), "rollout.costs")
    policy = _counter_map(costs.get("policy_kernel"), "policy_kernel")
    required_policy = {"gate_macs", "score_tx_application_bytes", "score_rx_application_bytes",
                       "feedback_tx_application_bytes", "feedback_rx_application_bytes",
                       "score_messages", "feedback_messages"}
    if not required_policy <= policy.keys():
        raise ValueError("policy_kernel lacks required source counters")
    coverage = _mapping(costs.get("cost_coverage"), "cost_coverage")
    if coverage.get("complete") is not False:
        raise ValueError("opaque or complete cost coverage is not accepted at this stage")
    kernels = _mapping(rollout.get("kernel_counters"), "kernel_counters")
    kernel = {name: _counter_map(kernels.get(name, {}), f"kernel_counters.{name}") for name in ("cheap", "full")}
    kernel_required = {"macs", "adds", "comparisons", "requantizations", "persistent_state_bytes"}
    if any(part and not kernel_required <= part.keys() for part in kernel.values()):
        raise ValueError("active kernel counters are partial")
    receiver = _counter_map(rollout.get("receiver_counters"), "receiver_counters")
    nodes = rollout.get("node_feedback_counters")
    if not isinstance(nodes, list) or len(nodes) != 9:
        raise ValueError("node_feedback_counters must retain all nine nodes")
    node_counts = [_counter_map(value, "node_feedback_counter") for value in nodes]
    required_receiver = {"score_rx_packets", "score_rx_bytes", "feedback_tx_packets", "feedback_tx_bytes", "softmax_exp"}
    if not required_receiver <= receiver.keys():
        raise ValueError("receiver counters lack packet byte identities")
    if any(not {"feedback_rx_packets", "feedback_rx_bytes"} <= value.keys() for value in node_counts):
        raise ValueError("node feedback counters lack packet byte identities")
    instrumentation = _counter_map(costs.get("frontend_instrumentation", {}), "frontend_instrumentation")
    return policy, kernel, receiver, node_counts, instrumentation


def _sum_kernel(kernel, key):
    return sum(part.get(key, 0) for part in kernel.values())


def _runtime_parts(rollout, policy):
    typed = _counter_map(rollout.get("typed_policy_counters", {}), "typed_policy_counters")
    if typed and (set(typed) != set(empty_policy_counters()) or typed["gate_macs"] != policy["gate_macs"]):
        raise ValueError("typed policy counters are partial or disagree on gate MACs")
    memory = deepcopy(rollout.get("logical_memory", {}))
    if memory:
        memory = dict(_mapping(memory, "logical_memory"))
        model = _mapping(memory.get("model_static"), "model_static")
        multiplicities = _counter_map(memory.get("multiplicities"), "multiplicities")
        if set(multiplicities) != {"cheap", "full", "gate", "belief", "policy"} or any(v > 9 for v in multiplicities.values()):
            raise ValueError("model/state multiplicities must specify all deployed components")
        models_total = 0
        for kind, record in model.items():
            if kind not in {"cheap", "full", "gate"}: raise ValueError("unknown model component")
            components = _counter_map(record["components"], "model components")
            if _number(record["total_bytes"], "model total") != sum(components.values()):
                raise ValueError("model byte components disagree")
            models_total += record["total_bytes"] * multiplicities[kind]
        kernel_state = _counter_map(memory["kernel_persistent_state"], "kernel state")
        belief = _counter_map(memory["belief_state"], "belief state")
        policy_state = _counter_map(memory["policy_state"], "policy state")
        if belief != {"probability_codes_u8": 10, "generation_tick_u32": 4, "valid_u8": 1, "last_decision_tick_u32": 4}:
            raise ValueError("belief state must retain the canonical19bytes including clock guard")
        per_node = sum(kernel_state.values()) + sum(belief.values()) + sum(policy_state.values())
        total = (kernel_state.get("cheap_incremental", 0) * multiplicities["cheap"]
                 + kernel_state.get("full_incremental", 0) * multiplicities["full"]
                 + sum(belief.values()) * multiplicities["belief"] + sum(policy_state.values()) * multiplicities["policy"])
        if (_number(memory["persistent_state_bytes"], "per-node state") != per_node
                or _number(memory["persistent_state_bytes_total"], "total state") != total
                or _number(memory["model_static_bytes_total"], "model static bytes") != models_total):
            raise ValueError("declared model/state byte totals disagree with components")
    return typed, memory


def _derive(rollout, binding):
    binding = _binding(binding)
    policy, kernel, receiver, nodes, instrumentation = _rollout_parts(rollout)
    typed, memory = _runtime_parts(rollout, policy)
    score_messages = policy["score_messages"]
    feedback_messages = policy["feedback_messages"]
    if policy["score_tx_application_bytes"] != score_messages * 46:
        raise ValueError("score TX bytes do not equal actual 46-byte packets")
    if policy["score_tx_application_bytes"] != policy["score_rx_application_bytes"] or policy["score_rx_application_bytes"] != receiver["score_rx_bytes"]:
        raise ValueError("score TX/RX byte identities disagree")
    if receiver["score_rx_packets"] != score_messages or receiver["score_rx_packets"] * 46 != receiver["score_rx_bytes"]:
        raise ValueError("receiver score packet/byte identity fails")
    if policy["feedback_tx_application_bytes"] != feedback_messages * 15:
        raise ValueError("feedback TX bytes do not equal actual 15-byte deliveries")
    if receiver["feedback_tx_bytes"] != receiver["feedback_tx_packets"] * 15:
        raise ValueError("receiver feedback packet/byte identity fails")
    if receiver["feedback_tx_packets"] * 15 * 9 != policy["feedback_tx_application_bytes"]:
        raise ValueError("receiver feedback packet and policy TX bytes disagree")
    node_rx_bytes = sum(row["feedback_rx_bytes"] for row in nodes)
    node_rx_packets = sum(row["feedback_rx_packets"] for row in nodes)
    if any(row["feedback_rx_packets"] != receiver["feedback_tx_packets"]
           or row["feedback_rx_bytes"] != 15 * row["feedback_rx_packets"] for row in nodes):
        raise ValueError("per-node feedback delivery identities disagree")
    if policy["feedback_rx_application_bytes"] != node_rx_bytes or node_rx_packets != feedback_messages:
        raise ValueError("node feedback receive identities disagree")

    axes = {}
    frontend = (("Sensing_samples", "sensing_samples", "samples"),
                ("decimal_parse_frontend_work", "decimal_parse_frontend_work", "logical_parse_operations"))
    for axis, source, unit in frontend:
        if source in instrumentation:
            axes[axis] = _axis(instrumentation[source], unit, [f"frontend_instrumentation.{source}"])
        else:
            axes[axis] = _axis(None, unit, [f"frontend_instrumentation.{source}"], ["frontend implementation record"])
    reads, writes = "buffer_reads_bytes", "buffer_writes_bytes"
    if reads in instrumentation and writes in instrumentation:
        axes["buffer_reads_writes_bytes"] = _axis(instrumentation[reads] + instrumentation[writes], "bytes",
                                                    [f"frontend_instrumentation.{reads}", f"frontend_instrumentation.{writes}"])
    else:
        axes["buffer_reads_writes_bytes"] = _axis(None, "bytes", [f"frontend_instrumentation.{reads}", f"frontend_instrumentation.{writes}"], ["frontend buffer traffic record"])
    axes["MACs"] = _axis(_sum_kernel(kernel, "macs") + policy["gate_macs"], "integer_MACs",
                           ["kernel_counters.*.macs", "policy_kernel.gate_macs"])
    for name, key, unit, missing in (
        ("adds", "adds", "integer_adds", ("gate affine bias/add record",)),
        ("comparisons", "comparisons", "integer_comparisons", ("gate/cache/frontend comparison record",)),
        ("requantizations", "requantizations", "integer_requantizations", ("frontend quantization record",)),
    ):
        axes[name] = _axis(_sum_kernel(kernel, key), unit, [f"kernel_counters.*.{key}"], missing)
    if typed:
        axes["adds"] = _axis(_sum_kernel(kernel, "adds") + sum(v for k, v in typed.items() if k.endswith("_adds")),
                             "integer_adds_and_declared_subtracts",
                             ["kernel_counters.*.adds", "typed_policy_counters.gate_bias_adds",
                              "typed_policy_counters.gate_feature_probability_adds", "typed_policy_counters.local_cache_l1_reduction_adds"],
                             ["frontend arithmetic", "rounding subprimitives", "receiver floating adds separately retained"])
        axes["comparisons"] = _axis(_sum_kernel(kernel, "comparisons") + sum(v for k, v in typed.items() if k.endswith("comparisons")),
                                    "integer_comparisons", ["kernel_counters.*.comparisons", "typed_policy_counters.*comparisons"],
                                    ["frontend and belief guards", "rounding subprimitives", "receiver guards separately retained"])
    for name, unit, reason in (
        ("integer_divisions", "integer_divisions", "frontend/gate division record"),
        ("lookups", "logical_lookups", "frontend/gate lookup record"),
        ("argmax", "argmax_calls", "prediction/metric argmax record"),
    ):
        axes[name] = _axis(None, unit, ["unimplemented typed source"], [reason])
    if typed:
        axes["integer_divisions"] = _axis(sum(v for k, v in typed.items() if k.endswith("divisions")),
                                           "integer_divisions", ["typed_policy_counters.*divisions"],
                                           ["frontend deployed sample record"])
    axes["softmax_log_exp"] = _axis(receiver.get("softmax_exp", 0), "floating_softmax_exp_calls",
                                      ["receiver_counters.softmax_exp"], ["softmax log/division and evaluator record"])
    axes["TX_application_bytes"] = _axis(policy["score_tx_application_bytes"] + policy["feedback_tx_application_bytes"], "application_bytes",
                                           ["policy_kernel.score_tx_application_bytes", "policy_kernel.feedback_tx_application_bytes"])
    axes["RX_application_bytes"] = _axis(policy["score_rx_application_bytes"] + policy["feedback_rx_application_bytes"], "application_bytes",
                                           ["policy_kernel.score_rx_application_bytes", "policy_kernel.feedback_rx_application_bytes"])
    axes["messages"] = _axis(score_messages + feedback_messages, "application_messages",
                               ["policy_kernel.score_messages", "policy_kernel.feedback_messages"])
    axes["model_bytes"] = _axis(None, "bytes", ["unimplemented typed source"], ["quantized model allocation record"])
    axes["persistent_state_bytes"] = _axis(_sum_kernel(kernel, "persistent_state_bytes"), "bytes",
                                             ["kernel_counters.*.persistent_state_bytes"], ["wire/cache/local-cache state record"])
    axes["peak_live_buffers"] = _axis(None, "bytes", ["unimplemented typed source"], ["frontend/policy peak-live-buffer record"])
    if memory:
        axes["model_bytes"] = _axis(memory["model_static_bytes_total"] + 16, "declared_deployment_bytes",
                                    ["logical_memory.model_static_bytes_total", "ReceiverCache.state_accounting.branch_scales_float64"],
                                    ["compiled allocation and runtime-field liveness"])
        axes["persistent_state_bytes"] = _axis(memory["persistent_state_bytes_total"] + 418, "declared_deployment_bytes",
                                               ["logical_memory.persistent_state_bytes_total", "ReceiverCache.state_accounting.array_bytes+control_guard_bytes"],
                                               ["streaming frontend state", "pending packets and held prediction state"])
    missing = [name for name in AXES if not axes[name]["complete"]]
    axes = {name: axes[name] for name in AXES}
    gate_scalars = {"local_macs": axes["MACs"]["value"], "application_tx_bytes": axes["TX_application_bytes"]["value"],
                    "feedback_tx_bytes": policy["feedback_tx_application_bytes"]}
    derived = {**gate_scalars, "application_rx_bytes": axes["RX_application_bytes"]["value"], "messages": axes["messages"]["value"]}
    return {"schema": "autorole.gas-typed-cost-report.v2", "binding": binding, "gate_scalars": gate_scalars,
            "derived": derived, "axes": axes,
            "coverage": {"complete": False, "missing_required_components": missing,
                         "scope": "logical primitive counts only; not Python instruction, power, latency, cycle, or peak-RAM claims"},
            "validation": {"status": "INCOMPLETE_VALIDATED", "validated": True},
            "raw_rollout_counters": {"policy_kernel": deepcopy(policy), "kernel_counters": deepcopy(kernel),
                                       "receiver_counters": deepcopy(receiver), "node_feedback_counters": deepcopy(nodes),
                                       "frontend_instrumentation": deepcopy(instrumentation),
                                       "typed_policy_counters": deepcopy(typed), "logical_memory": deepcopy(memory)}}


def cost_report_from_rollout(rollout, *, binding):
    """Derive a source-bound incomplete report; caller scalar totals are ignored."""
    report = _derive(rollout, binding)
    return validate_cost_report(report)


def validate_cost_report(report):
    """Reject tampering, opaque completion, invalid counts, or broken identities."""
    report = _mapping(report, "report")
    if report.get("schema") != "autorole.gas-typed-cost-report.v2":
        raise ValueError("unknown cost report schema")
    raw = _mapping(report.get("raw_rollout_counters"), "raw_rollout_counters")
    rollout = {"costs": {"policy_kernel": raw.get("policy_kernel"),
                           "frontend_instrumentation": raw.get("frontend_instrumentation"),
                           "cost_coverage": {"complete": False}},
               "kernel_counters": raw.get("kernel_counters"), "receiver_counters": raw.get("receiver_counters"),
               "node_feedback_counters": raw.get("node_feedback_counters"),
               "typed_policy_counters": raw.get("typed_policy_counters", {}), "logical_memory": raw.get("logical_memory", {})}
    expected = _derive(rollout, report.get("binding"))
    coverage = _mapping(report.get("coverage"), "report.coverage")
    _counter_map(report.get("gate_scalars"), "report.gate_scalars")
    _counter_map(report.get("derived"), "report.derived")
    if (coverage.get("complete") is not False or coverage != expected["coverage"] or report.get("gate_scalars") != expected["gate_scalars"]
            or report.get("derived") != expected["derived"] or report.get("axes") != expected["axes"]
            or report.get("validation") != expected["validation"]
            or raw != expected["raw_rollout_counters"]):
        raise ValueError("cost report does not match derived rollout evidence")
    return expected


__all__ = ["AXES", "cost_report_from_rollout", "validate_cost_report"]
