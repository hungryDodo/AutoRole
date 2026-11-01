"""Typed, deliberately incomplete cost reports for gas-policy rollouts.

This module derives only logical primitives evidenced by a rollout.  It does
not turn Python execution into MCU timing, energy, latency, or peak-RAM data.
"""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
import numbers
import re
import numpy as np

from autorole.data.gas_streaming import GasStreamingFrontend
from .gas_policy_accounting import empty_policy_counters
from .gas_buffer_validation import execution_schedule, validate_buffer_record
from .gas_wrapper_validation import validate_wrapper_payload_record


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


def validate_frontend_record(record, *, mode, input_feature_sha256, static_node=None):
    """Check executed scheduler/counter identities, without source authentication."""
    record = deepcopy(dict(_mapping(record, "frontend_record")))
    if record.get("schema") != "autorole.gas-frontend-execution.v1" or record.get("mode") != mode:
        raise ValueError("frontend schema/mode binding differs from actor")
    prestimulus = mode == "PRESTIMULUS_FULL"
    horizon = 20 if prestimulus else 21 if mode in {"CONTEXT_ONLY", "CONTEXT_ONLY_FULL"} else 80
    rows = 1 if horizon <= 21 else 60
    feature_ticks = [20] if prestimulus else list(range(21, 21 + rows))
    if mode == "BEST_STATIC":
        node = _number(static_node, "actor static node")
        if node > 8: raise ValueError("invalid selected static node")
        if _number(record.get("static_node"), "record static node") != node:
            raise ValueError("frontend static node differs from actor parameter")
        selected = [node]
    else:
        selected = list(range(9))
    nodes = record.get("selected_nodes")
    if not isinstance(nodes, list) or [_number(n, "selected node") for n in nodes] != selected:
        raise ValueError("frontend selected node binding differs from policy")
    if record.get("selected_node_ids") != selected or _number(record.get("horizon_seconds"), "horizon") != horizon:
        raise ValueError("frontend horizon/node alias differs from policy")
    if (_number(record.get("readout_horizon"), "readout horizon") != (1 if prestimulus else 60)
            or _number(record.get("generated_readout_rows"), "feature rows") != rows
            or record.get("readout_ticks") != feature_ticks):
        raise ValueError("frontend readout binding differs from actor schedule")
    for field in ("consumed_input_sha256", "features_sha256"):
        if not isinstance(record.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", record[field]):
            raise ValueError("frontend digest must be SHA256 hex")
    if (record.get("normalized_consumed_input_sha256") != record["consumed_input_sha256"]
            or record.get("generated_q_sha256") != record["features_sha256"]
            or input_feature_sha256 != record["features_sha256"]):
        raise ValueError("frontend digest differs from actual actor inputs")
    units = {"bin_index": "seconds_0_through_79", "samples": "eight_channel_sample_rows",
             "channel_parses": "individual_decimal_resistance_values", "q": "int8_codes_9x32", "digests": "sha256_hex"}
    if (record.get("units") != units or record.get("source_authentication") != "not_claimed"
            or record.get("scope") != GasStreamingFrontend.accounting_scope()
            or record.get("declared_state") != GasStreamingFrontend.state_accounting()):
        raise ValueError("frontend units/state/scope are not the executed frontend contract")
    per_node = _mapping(record.get("per_node"), "per_node frontend records")
    keys = {str(node) for node in selected}
    if set(per_node) != keys: raise ValueError("frontend node records differ from selected nodes")
    aggregate = {}
    samples = {}
    counter_keys = set(GasStreamingFrontend().counters)
    for node, data in per_node.items():
        c = _counter_map(data.get("counters"), "frontend node counters")
        if set(c) != counter_keys: raise ValueError("frontend node counter schema is partial")
        counts = data.get("samples_per_bin")
        if not isinstance(counts, list) or len(counts) != horizon:
            raise ValueError("frontend samples_per_bin differs from policy horizon")
        counts = [_number(value, "samples per bin") for value in counts]
        if any(not 90 <= value <= 110 for value in counts): raise ValueError("frontend bin requires90through110samples")
        samples[node] = counts
        n = sum(counts)
        ratios, features, raw_tail_bins = (32, 1, 4) if prestimulus else (8 * (horizon - 17), horizon - 20, 3)
        expected = {"samples": n, "channel_parses": 8*n, "decimal_parse_calls": 8*n,
                    "bin_sum_adds": 8*n, "bin_count_adds": n, "baseline_sum_adds": 160,
                    "baseline_count_adds": 20, "finished_seconds": horizon, "ratio_calls": ratios,
                    "ratio_multiplications": 5*ratios, "ratio_subtracts": ratios, "ratio_clamps": 2*ratios,
                    "ratio_source_reads_bytes": 20*ratios, "history_reads_bytes": 32*features,
                    "feature_output_writes_bytes": 32*features, "raw_tail_reserved_bytes": 0,
                    "raw_tail_occupied_bytes": 0, "logical_state_bytes": record["declared_state"]["total_declared_bytes"],
                    "buffer_reads_bytes": 66*(n+horizon+20+raw_tail_bins)+20*ratios+32*features,
                    "buffer_writes_bytes": 66*(n+horizon+20+raw_tail_bins)+ratios+32*features,
                    "control_scalar_reads_bytes": n+horizon+max(0,horizon-20), "control_scalar_writes_bytes": horizon+1}
        if any(c[k] != value for k, value in expected.items()):
            raise ValueError("frontend counters disagree with executed bin/sample identities")
        if (sum(c[k] for k in ("decimal_scale_nonnegative_branches", "decimal_scale_tiny_branches", "decimal_scale_fractional_branches")) != 8*n
                or c["decimal_digits"] < 8*n or c["integer_divisions"] != ratios+c["decimal_scale_fractional_branches"]
                or c["ratio_rounding_half_checks"] != c["integer_divisions"]
                or not c["integer_divisions"] <= c["ratio_nearest_even_branches"] <= 2*c["integer_divisions"]
                or c["rounding_complement_subtracts"] != c["integer_divisions"]
                or c["rounding_sign_comparisons"] != c["integer_divisions"]
                or c["rounding_parity_checks"] > c["integer_divisions"]
                or c["rounding_increment_adds"] > c["integer_divisions"] or c["rounding_negates"] > ratios):
            raise ValueError("frontend parser/rounding source identities disagree")
        for key, value in c.items(): aggregate[key] = aggregate.get(key, 0) + value
    if len({tuple(counts) for counts in samples.values()}) != 1:
        raise ValueError("selected nodes must share the qualified native row counts")
    if (record.get("per_node_counters") != {k: v["counters"] for k, v in per_node.items()}
            or record.get("per_node_samples_per_bin") != samples
            or record.get("consumed_bins_per_selected_node") != {key: horizon for key in keys}
            or _counter_map(record.get("totals"), "frontend totals") != aggregate
            or record.get("aggregate_counters") != aggregate):
        raise ValueError("frontend totals/aliases disagree with per-node execution")
    if "wrapper_payload_record" in record:
        record["wrapper_payload_record"] = validate_wrapper_payload_record(
            record["wrapper_payload_record"], mode=mode, selected_nodes=selected,
            readout_ticks=record["readout_ticks"], feature_digest=input_feature_sha256)
    return record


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
        models_total = metadata_shared = metadata_if_copied = artifact_shared = 0
        for kind, record in model.items():
            if kind not in {"cheap", "full", "gate"}: raise ValueError("unknown model component")
            components = _counter_map(record["components"], "model components")
            if _number(record["total_bytes"], "model total") != sum(components.values()):
                raise ValueError("model byte components disagree")
            classified = {}
            for field in ("node_runtime_parameters", "export_host_receiver_metadata"):
                part = _mapping(record.get(field), field)
                part_components = _counter_map(part.get("components"), field+".components")
                if _number(part.get("total_bytes"), field+".total") != sum(part_components.values()):
                    raise ValueError("classified model components disagree with total")
                consumers = _mapping(part.get("consumer_symbols"), "consumer symbols")
                if (set(consumers) != set(part_components) or any(not isinstance(v,list) or not v
                    or any(not isinstance(s,str) or not s for s in v) for v in consumers.values())):
                    raise ValueError("classified model fields need explicit consumer symbols")
                classified[field] = part_components
            runtime, metadata = classified["node_runtime_parameters"], classified["export_host_receiver_metadata"]
            if (set(runtime) & set(metadata) or {**runtime,**metadata} != components
                    or _number(record.get("node_runtime_total_bytes"), "runtime model total") != sum(runtime.values())):
                raise ValueError("model runtime/metadata partition disagrees")
            models_total += sum(runtime.values()) * multiplicities[kind]
            metadata_shared += sum(metadata.values())
            metadata_if_copied += sum(metadata.values()) * multiplicities[kind]
            artifact_shared += sum(components.values())
        configuration = _counter_map(memory.get("runtime_configuration"), "runtime configuration")
        expected_configuration = {"gate_strict_threshold_i32":4} if multiplicities["gate"] else {}
        if (configuration != expected_configuration
                or _number(memory.get("runtime_configuration_bytes_per_node"), "configuration per node") != sum(configuration.values())
                or _number(memory.get("runtime_configuration_bytes_total"), "configuration total") != sum(configuration.values())*multiplicities["gate"]
                or _number(memory.get("shared_model_metadata_bytes_total"), "shared metadata") != metadata_shared
                or _number(memory.get("metadata_bytes_if_copied_per_node"), "hypothetical metadata copies") != metadata_if_copied
                or _number(memory.get("logical_artifact_payload_bytes_shared"), "shared artifact payload") != artifact_shared):
            raise ValueError("model parameter ownership-domain totals disagree")
        kernel_state = _counter_map(memory["kernel_persistent_state"], "kernel state")
        belief = _counter_map(memory["belief_state"], "belief state")
        policy_state = _counter_map(memory["policy_state"], "policy state")
        context = rollout.get("mode") in {"DIRECT_CONTEXT_H1", "HELD_CONTEXT_H8"}
        expected_belief = {"probability_codes_u8": 10, "generation_tick_u32": 4, "valid_u8": 1, "last_decision_tick_u32": 4} if context else {}
        if belief != expected_belief or multiplicities["belief"] != (9 if context else 0):
            raise ValueError("belief allocation differs from the mode that consumes feedback")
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
    frontend_record = rollout.get("frontend_record")
    mode, feature_digest = rollout.get("mode"), rollout.get("input_feature_sha256")
    static_node = rollout.get("selected_static_node")
    buffer_record = rollout.get("runtime_buffer_record")
    buffer_schedule = execution_schedule(rollout) if buffer_record is not None else None
    if buffer_record is not None:
        buffer_record = validate_buffer_record(buffer_record, mode=mode, static_node=static_node,
                                               feature_digest=feature_digest, schedule=buffer_schedule, policy=policy)
    frontend = {}
    if frontend_record is not None:
        if binding["arm"].split(":")[0] != mode:
            raise ValueError("frontend policy mode differs from result binding")
        frontend_record = validate_frontend_record(frontend_record, mode=mode, input_feature_sha256=feature_digest, static_node=static_node)
        frontend = frontend_record["totals"]
        expected_instrumentation = {"sensing_samples": frontend["channel_parses"], "sensing_sample_rows": frontend["samples"],
                                    "decimal_parse_frontend_work": frontend["decimal_parse_calls"],
                                    "buffer_reads_bytes": frontend["buffer_reads_bytes"], "buffer_writes_bytes": frontend["buffer_writes_bytes"]}
        if instrumentation != expected_instrumentation:
            raise ValueError("frontend scalar instrumentation disagrees with execution record")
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
    frontend_axes = (("Sensing_samples", "sensing_samples", "individual_channel_values"),
                ("decimal_parse_frontend_work", "decimal_parse_frontend_work", "logical_parse_operations"))
    for axis, source, unit in frontend_axes:
        if source in instrumentation:
            axes[axis] = _axis(instrumentation[source], unit, [f"frontend_instrumentation.{source}"],
                               () if frontend else ("bound frontend_record",))
        else:
            axes[axis] = _axis(None, unit, [f"frontend_instrumentation.{source}"], ["frontend implementation record"])
    reads, writes = "buffer_reads_bytes", "buffer_writes_bytes"
    if reads in instrumentation and writes in instrumentation:
        axes["buffer_reads_writes_bytes"] = _axis(instrumentation[reads] + instrumentation[writes], "bytes",
                                                    [f"frontend_instrumentation.{reads}", f"frontend_instrumentation.{writes}"],
                                                    ("temporary/kernel/wire buffers",) if frontend else ("bound frontend_record", "other buffer traffic"))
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
    if frontend:
        axes["adds"]["value"] += sum(frontend[k] for k in ("bin_sum_adds", "bin_count_adds", "baseline_sum_adds", "baseline_count_adds", "rounding_increment_adds"))
        axes["adds"]["source_fields"].append("frontend_record.totals.*_adds")
        axes["comparisons"]["value"] += sum(frontend[k] for k in ("ratio_clamps", "ratio_nearest_even_branches", "rounding_sign_comparisons"))
        axes["comparisons"]["source_fields"].append("frontend_record.totals.ratio_clamps+ratio_nearest_even_branches+rounding_sign_comparisons")
        traffic = (_sum_kernel(kernel, "state_read_bytes") + _sum_kernel(kernel, "state_write_bytes")
                   + sum(v for k, v in typed.items() if k.endswith(("state_read_bytes", "state_write_bytes")))
                   + receiver.get("state_read_bytes", 0) + receiver.get("state_write_bytes", 0)
                   + sum(row.get(k, 0) for row in nodes for k in
                         ("belief_declared_state_read_bytes", "belief_declared_state_write_bytes", "belief_caller_copy_bytes"))
                   + frontend["control_scalar_reads_bytes"] + frontend["control_scalar_writes_bytes"])
        axes["buffer_reads_writes_bytes"]["value"] += traffic
        axes["buffer_reads_writes_bytes"]["source_fields"] += ["kernel_counters.*.state_*_bytes", "typed_policy_counters.*state_*_bytes",
                                                               "receiver_counters.state_*_bytes", "node_feedback_counters.*.belief_declared_state_*_bytes",
                                                               "node_feedback_counters.*.belief_caller_copy_bytes", "frontend_record.totals.control_scalar_*_bytes"]
    belief_subtracts = sum(row.get("belief_age_subtracts", 0) for row in nodes)
    belief_comparisons = sum(row.get("belief_timestamp_comparisons", 0) + row.get("belief_valid_checks", 0) for row in nodes)
    axes["adds"]["value"] += belief_subtracts
    axes["comparisons"]["value"] += belief_comparisons
    axes["adds"]["source_fields"].append("node_feedback_counters.*.belief_age_subtracts")
    axes["comparisons"]["source_fields"] += ["node_feedback_counters.*.belief_timestamp_comparisons", "node_feedback_counters.*.belief_valid_checks"]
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
    if frontend:
        axes["integer_divisions"] = _axis(sum(v for k, v in typed.items() if k.endswith("divisions")) + frontend["integer_divisions"],
                                           "logical_quotient_remainder_calls", ["typed_policy_counters.*divisions", "frontend_record.totals.integer_divisions"])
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
        axes["model_bytes"] = _axis(memory["model_static_bytes_total"] + memory["runtime_configuration_bytes_total"] + 16, "node_parameter_configuration_and_receiver_payload_bytes",
                                    ["logical_memory.model_static_bytes_total", "logical_memory.runtime_configuration_bytes_total", "ReceiverCache.state_accounting.branch_scales_float64"],
                                    ["compiled allocation and runtime-field liveness"])
        axes["persistent_state_bytes"] = _axis(memory["persistent_state_bytes_total"] + 418, "declared_deployment_bytes",
                                               ["logical_memory.persistent_state_bytes_total", "ReceiverCache.state_accounting.array_bytes+control_guard_bytes"],
                                               ["streaming frontend state", "pending packets and held prediction state"])
        if frontend:
            axes["persistent_state_bytes"]["value"] += frontend["logical_state_bytes"]
            axes["persistent_state_bytes"]["source_fields"].append("frontend_record.totals.logical_state_bytes")
            axes["persistent_state_bytes"]["missing_components"] = ["pending packets and held prediction state"]
    if buffer_record is not None:
        axes["peak_live_buffers"] = _axis(buffer_record["logical_highwater_bytes"], "known_host_actor_payload_highwater_bytes",
                                          ["runtime_buffer_record.per_tick.events", "runtime_buffer_record.logical_highwater_bytes"],
                                          ["node frontend outputs", "wrapper and NumPy/kernel scratch", "compiled stack and allocation"])
        axes["persistent_state_bytes"]["missing_components"] = ["persistent versus transient classification and compiled allocation"]
    wrapper = frontend_record.get("wrapper_payload_record") if frontend_record is not None else None
    if wrapper is not None:
        axes["buffer_reads_writes_bytes"]["value"] += sum(wrapper["totals"][key] for key in ("copy_read_bytes", "copy_write_bytes"))
        axes["buffer_reads_writes_bytes"]["source_fields"].append("frontend_record.wrapper_payload_record.totals.copy_*_bytes")
        if buffer_record is not None:
            axes["peak_live_buffers"] = _axis(
                max(buffer_record["logical_highwater_bytes"], wrapper["totals"]["logical_highwater_bytes"]),
                "known_host_actor_and_wrapper_payload_highwater_bytes",
                ["runtime_buffer_record.per_tick.events", "frontend_record.wrapper_payload_record.per_readout.events"],
                ["frontend and NumPy/kernel internal scratch", "compiler stack and allocation"])
    missing = [name for name in AXES if not axes[name]["complete"]]
    axes = {name: axes[name] for name in AXES}
    gate_scalars = {"local_macs": axes["MACs"]["value"], "application_tx_bytes": axes["TX_application_bytes"]["value"],
                    "feedback_tx_bytes": policy["feedback_tx_application_bytes"]}
    derived = {**gate_scalars, "application_rx_bytes": axes["RX_application_bytes"]["value"], "messages": axes["messages"]["value"]}
    return {"schema": "autorole.gas-typed-cost-report.v4", "binding": binding, "gate_scalars": gate_scalars,
            "derived": derived, "axes": axes,
            "coverage": {"complete": False, "missing_required_components": missing,
                         "scope": "logical primitive counts only; not Python instruction, power, latency, cycle, or peak-RAM claims"},
            "validation": {"status": "INCOMPLETE_VALIDATED", "validated": True},
            "raw_rollout_counters": {"policy_kernel": deepcopy(policy), "kernel_counters": deepcopy(kernel),
                                       "receiver_counters": deepcopy(receiver), "node_feedback_counters": deepcopy(nodes),
                                       "frontend_instrumentation": deepcopy(instrumentation),
                                       "typed_policy_counters": deepcopy(typed), "logical_memory": deepcopy(memory),
                                       "mode": mode, "selected_static_node": static_node, "input_feature_sha256": feature_digest, "frontend_record": deepcopy(frontend_record),
                                       "runtime_buffer_record": deepcopy(buffer_record), "buffer_schedule": deepcopy(buffer_schedule)}}


def cost_report_from_rollout(rollout, *, binding, version=4, evaluation_record=None):
    """Derive a source-bound incomplete report; caller scalar totals are ignored."""
    if isinstance(version, bool) or not isinstance(version, numbers.Integral) or version not in (4, 5):
        raise ValueError("cost report version must be4or5")
    if version == 5:
        from .gas_costs_v5 import cost_report_v5
        return cost_report_v5(rollout, binding=binding, evaluation_record=evaluation_record)
    if evaluation_record is not None:
        raise ValueError("evaluation work requires version5")
    report = _derive(rollout, binding)
    return validate_cost_report(report)


def _rollout_from_raw(raw):
    return {"costs": {"policy_kernel": raw.get("policy_kernel"),
                           "frontend_instrumentation": raw.get("frontend_instrumentation"),
                           "cost_coverage": {"complete": False}},
               "kernel_counters": raw.get("kernel_counters"), "receiver_counters": raw.get("receiver_counters"),
               "node_feedback_counters": raw.get("node_feedback_counters"),
               "typed_policy_counters": raw.get("typed_policy_counters", {}), "logical_memory": raw.get("logical_memory", {}),
               "mode": raw.get("mode"), "selected_static_node": raw.get("selected_static_node"),
               "input_feature_sha256": raw.get("input_feature_sha256"), "frontend_record": raw.get("frontend_record"),
               "runtime_buffer_record": raw.get("runtime_buffer_record"), "buffer_schedule": raw.get("buffer_schedule")}


def validate_cost_report(report):
    """Reject tampering, opaque completion, invalid counts, or broken identities."""
    report = _mapping(report, "report")
    if report.get("schema") == "autorole.gas-typed-cost-report.v5":
        from .gas_costs_v5 import validate_cost_report_v5
        return validate_cost_report_v5(report)
    if report.get("schema") != "autorole.gas-typed-cost-report.v4":
        raise ValueError("unknown cost report schema")
    raw = _mapping(report.get("raw_rollout_counters"), "raw_rollout_counters")
    rollout = _rollout_from_raw(raw)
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


__all__ = ["AXES", "cost_report_from_rollout", "validate_cost_report", "validate_frontend_record"]
