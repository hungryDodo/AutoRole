"""Evidence-derived logical gas cost vectors; v4 remains an independent legacy path."""
from copy import deepcopy
from numbers import Integral
import re

import numpy as np

from .gas_costs import AXES, _derive, _mapping, _number, _rollout_from_raw
from .gas_logical_inventory import derive_inventory_axes
from .gas_metric_work import prediction_digest, validate_metric_work
from .gas_primitive_vector import derive_primitive_axes
from .gas_execution_buffers import kernel_action_schedule, validate_execution_buffers
from .gas_host_payloads import host_frame_schedule


_LOCAL_COUNTERS = ("local_cache_valid_comparisons", "local_exit_tick_zero_comparisons",
                   "local_exit_age_subtracts", "local_exit_age_clamp_comparisons")


def _axis(value, unit, sources, components, missing=()):
    return {"value": value, "unit": unit, "direction": "lower_better", "source_fields": sources,
            "components": components, "missing_components": list(missing), "complete": not missing}


def _local_work(raw, record, binding, action_schedule):
    mode = raw["mode"]
    if mode not in {"LOCAL_CACHE", "LOCAL_EXIT"}:
        if record is not None or action_schedule is not None:
            raise ValueError("local policy work supplied for a nonlocal mode")
        return None
    record = deepcopy(dict(_mapping(record, "supplementary policy work")))
    if set(record) != {"schema", "mode", "input_feature_sha256", "configuration", "counters", "first_full_tick_by_node"}:
        raise ValueError("supplementary policy work schema differs")
    if (record["schema"] != "autorole.gas-local-policy-work.v1" or record["mode"] != mode
            or record["input_feature_sha256"] != raw["input_feature_sha256"]):
        raise ValueError("supplementary policy work differs from actor binding")
    c = record["counters"]
    if not isinstance(c, dict) or set(c) != set(_LOCAL_COUNTERS):
        raise ValueError("supplementary policy counter schema differs")
    for name, value in c.items():
        c[name] = _number(value, name)
    first = record["first_full_tick_by_node"]
    if not isinstance(first, list) or len(first) != 9 or any(
            v is not None and (isinstance(v, bool) or not isinstance(v, Integral) or not 21 <= v <= 80) for v in first):
        raise ValueError("first full-call clock vector is invalid")
    observed_first = [None]*9
    full_calls = 0
    if not isinstance(action_schedule, list) or len(action_schedule) != 60:
        raise ValueError("local policy work requires the actual full-action schedule")
    for offset, row in enumerate(action_schedule):
        if not isinstance(row, dict) or set(row) != {"tick", "full_nodes"} or row["tick"] != 21+offset:
            raise ValueError("local full-action clock schedule differs")
        nodes = row["full_nodes"]
        if (not isinstance(nodes, list) or any(isinstance(n, bool) or not isinstance(n, Integral) or not 0 <= n < 9 for n in nodes)
                or nodes != sorted(set(nodes))):
            raise ValueError("local full-action node schedule differs")
        full_calls += len(nodes)
        for node in nodes:
            if observed_first[node] is None:
                observed_first[node] = row["tick"]
    if observed_first != first or full_calls != raw["kernel_counters"]["full"]["invocations"]:
        raise ValueError("local first full calls differ from full-action/kernel schedule")
    configuration = record["configuration"]
    key = "cache_l1_threshold_i32" if mode == "LOCAL_CACHE" else "local_exit_threshold_i32"
    if not isinstance(configuration, dict) or set(configuration) != {key}:
        raise ValueError("supplementary policy configuration schema differs")
    threshold = configuration[key]
    if isinstance(threshold, bool) or not isinstance(threshold, Integral) or not -(1<<31) <= threshold < (1<<31):
        raise ValueError("supplementary policy threshold must fit int32")
    expected = dict.fromkeys(_LOCAL_COUNTERS, 0)
    if mode == "LOCAL_CACHE":
        if threshold not in (0, 16, 64) or first != [21]*9:
            raise ValueError("cache threshold or first refresh violates frozen mode")
        if ":" in binding["arm"] and binding["arm"] != f"LOCAL_CACHE:{threshold}":
            raise ValueError("cache threshold differs from arm binding")
        expected["local_cache_valid_comparisons"] = raw["kernel_counters"]["cheap"]["invocations"]
    else:
        expected["local_exit_tick_zero_comparisons"] = raw["typed_policy_counters"]["gate_strict_threshold_comparisons"]
        expected["local_exit_age_subtracts"] = expected["local_exit_age_clamp_comparisons"] = sum(80-v for v in first if v is not None)
    if c != expected:
        raise ValueError("supplementary policy work differs from first-call/clock identities")
    return record


def _derive_v5(legacy, supplementary, evaluation_record, evaluation_binding, action_schedule, execution_buffers=None, raw_payloads=None, ownership=None, finite_payloads=None):
    raw = legacy["raw_rollout_counters"]
    binding = legacy["binding"]
    if binding["arm"].split(":")[0] != raw["mode"]:
        raise ValueError("v5 arm differs from actual actor mode")
    supplementary = _local_work(raw, supplementary, binding, action_schedule)
    axes = deepcopy(legacy["axes"])
    primitive = derive_primitive_axes(raw)
    negations = primitive.pop("integer_negations")
    axes.update(primitive)
    axes["adds"]["value"] += negations["value"]
    axes["adds"]["components"]["integer_negations"] = negations["value"]
    axes["adds"]["source_fields"] += negations["source_fields"]
    axes["adds"]["unit"] = "logical_add_sub_negation_operations"
    if supplementary is not None:
        c = supplementary["counters"]
        axes["adds"]["value"] += c["local_exit_age_subtracts"]
        axes["adds"]["components"]["local_exit_age_subtracts"] = c["local_exit_age_subtracts"]
        axes["adds"]["source_fields"].append("supplementary_policy_work.counters.local_exit_age_subtracts")
        extra_comparisons = sum(c[k] for k in _LOCAL_COUNTERS if k != "local_exit_age_subtracts")
        axes["comparisons"]["value"] += extra_comparisons
        axes["comparisons"]["components"]["local_state_guards_and_age_clamp"] = extra_comparisons
        axes["comparisons"]["source_fields"] += ["supplementary_policy_work.counters."+k for k in _LOCAL_COUNTERS if k != "local_exit_age_subtracts"]
    work = None
    if evaluation_record is not None:
        if (not isinstance(evaluation_binding, dict) or set(evaluation_binding) != {"input_logits_sha256", "readout_ticks"}
                or evaluation_binding["readout_ticks"] != list(range(21, 81))
                or not isinstance(evaluation_binding["input_logits_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", evaluation_binding["input_logits_sha256"])):
            raise ValueError("evaluation work needs actual readout prediction binding")
        work = validate_metric_work(evaluation_record, evaluation_binding["input_logits_sha256"])
    elif evaluation_binding is not None:
        raise ValueError("evaluation binding without executed metric work")
    eval_counts = work["counters"] if work else {}
    for name, keys in {"adds": ("shift_subtracts", "exp_sum_adds", "label_nll_subtracts", "nll_mean_adds", "accuracy_mean_adds", "confusion_increment_adds"),
                       "comparisons": ("max_comparisons", "argmax_comparisons", "accuracy_comparisons")}.items():
        offline = {k: eval_counts.get(k, 0) for k in keys}
        axes[name]["value"] += sum(offline.values())
        axes[name]["components"]["offline_evaluator"] = offline
        axes[name]["source_fields"] += ["evaluation_work.counters."+k for k in keys]
        if work is None:
            axes[name]["missing_components"].append("executed evaluator work")
        axes[name]["complete"] = not axes[name]["missing_components"]
    receiver = raw["receiver_counters"]
    metadata_reads = _number(receiver.get("branch_scale_metadata_read_bytes"), "branch scale metadata bytes")
    if metadata_reads % 8:
        raise ValueError("branch scale reads must consist of float64 entries")
    scale_multiplies = _number(receiver.get("branch_scale_multiplies"), "branch scale multiplications")
    if scale_multiplies % 10 or metadata_reads != scale_multiplies//10*8:
        raise ValueError("branch scale metadata reads disagree with executed fusion")
    axes["lookups"] = _axis(metadata_reads//8, "explicit_table_entry_reads",
                            ["receiver_counters.branch_scale_metadata_read_bytes/8", "fixed integer kernels/gate/frontend: no explicit lookup tables"],
                            {"receiver_branch_scale_entries": metadata_reads//8, "node_explicit_LUT_entries": 0})
    axes["argmax"] = _axis(eval_counts.get("argmax_calls", 0), "argmax_calls",
                           ["evaluation_work.counters.argmax_calls", "fixed online actor/receiver: no argmax operation"],
                           {"online_actor_receiver": 0, "offline_evaluator": eval_counts.get("argmax_calls", 0)},
                           [] if work else ["executed evaluator work"])
    axes["softmax_log_exp"]["value"] = receiver["softmax_exp"] + eval_counts.get("exp_calls", 0) + eval_counts.get("log_calls", 0)
    axes["softmax_log_exp"]["unit"] = "scalar_exp_log_calls"
    axes["softmax_log_exp"]["components"]["offline_evaluator"] = {k: eval_counts.get(k, 0) for k in ("exp_calls", "log_calls", "nll_mean_divisions", "accuracy_mean_divisions")}
    axes["softmax_log_exp"]["source_fields"] += ["evaluation_work.counters."+k for k in ("exp_calls", "log_calls", "nll_mean_divisions", "accuracy_mean_divisions")]
    if work is None:
        axes["softmax_log_exp"]["missing_components"].append("executed evaluator work")
    axes["softmax_log_exp"]["complete"] = not axes["softmax_log_exp"]["missing_components"]
    axes.update(derive_inventory_axes(raw, supplementary))
    axes["buffer_reads_writes_bytes"]["missing_components"] = ["model/input/output/workspace and gate scratch traffic", "receiver intermediate and wire encode/decode traffic", "sample/token/parser scratch traffic"]
    axes["peak_live_buffers"]["missing_components"] = ["receiver named intermediates", "kernel/gate workspace and caller buffer lifetimes", "sample/token/parser scratch ownership"]
    execution_summary = None
    if execution_buffers is not None:
        execution_buffers, execution_summary = validate_execution_buffers(execution_buffers, raw, action_schedule)
        axes["buffer_reads_writes_bytes"]["value"] += execution_summary["additional_receiver_traffic_bytes"]
        axes["buffer_reads_writes_bytes"]["source_fields"].append("execution_buffers.receiver.fusions.events (temporary reads/writes and scales; excludes already-counted cache reads)")
        axes["buffer_reads_writes_bytes"]["missing_components"] = ["executed kernel/model/caller and gate scratch traffic", "receiver ingest/encode/decode and feedback codec traffic", "sample/token/parser traffic"]
        axes["peak_live_buffers"]["value"] = execution_summary["C_workspace_reservations_bytes"] + max(axes["peak_live_buffers"]["value"], execution_summary["receiver_named_payload_peak_bytes"])
        axes["peak_live_buffers"]["unit"] = "known_C_workspace_and_host_payload_capacity_bytes"
        axes["peak_live_buffers"]["source_fields"] += ["execution_buffers.kernel.workspace_bytes_total", "execution_buffers.receiver.totals.logical_highwater_bytes"]
        axes["peak_live_buffers"]["missing_components"] = ["caller output/copy and gate buffer lifetimes", "receiver codec buffers", "sample/token/parser ownership"]
        if "kernel_payload" in execution_summary:
            payload = execution_summary["kernel_payload"]
            axes["buffer_reads_writes_bytes"]["value"] += payload["kernel_traffic_adjustment_bytes"]
            axes["buffer_reads_writes_bytes"]["source_fields"].append("execution_buffers.kernel.calls.payload_traffic + bridge_buffers logical reads/writes; replaces kernel_counters.*.state_*_bytes already charged")
            axes["buffer_reads_writes_bytes"]["missing_components"] = ["gate feature/scratch traffic and kernel construction/model loading", "receiver ingest/encode/decode and feedback codec traffic", "sample/token/parser traffic"]
            axes["peak_live_buffers"]["value"] = execution_summary["C_workspace_reservations_bytes"] + max(
                axes["peak_live_buffers"]["value"] - execution_summary["C_workspace_reservations_bytes"],
                288 + payload["bridge_named_payload_peak_bytes"])
            axes["peak_live_buffers"]["source_fields"].append("288-byte current actor q row + execution_buffers.kernel.calls.bridge_buffers.peak_payload_bytes")
            axes["peak_live_buffers"]["missing_components"] = ["actor return and gate buffer lifetimes and constructor/model loading", "receiver codec buffers", "sample/token/parser ownership"]
        if "host_payloads" in execution_summary:
            host = execution_summary["host_payloads"]
            if (raw["mode"] == "LOCAL_EXIT" and "gate" in execution_buffers
                    and execution_buffers["gate"]["model_threshold_binding"]["threshold"] != supplementary["configuration"]["local_exit_threshold_i32"]):
                raise ValueError("C gate threshold differs from local policy configuration")
            axes["buffer_reads_writes_bytes"]["value"] += host["gate_payload_traffic_bytes"] + host["wire_payload_traffic_bytes"]
            axes["buffer_reads_writes_bytes"]["source_fields"].append("execution_buffers.wire.calls codec/copy events; excludes cache/belief state already charged")
            if "gate" in execution_buffers:
                axes["buffer_reads_writes_bytes"]["source_fields"].append("execution_buffers.gate.calls payload_traffic/bridge_buffers")
            reservation = execution_summary["C_workspace_reservations_bytes"]
            axes["peak_live_buffers"]["value"] = reservation + host["gate_workspace_reservations_bytes"] + max(
                axes["peak_live_buffers"]["value"] - reservation,
                host["gate_known_call_phase_bytes"], host["wire_known_score_call_phase_bytes"],
                host["decoded_array_peak_bytes"])
            axes["peak_live_buffers"]["source_fields"].append("gate nine workspace reservations plus maximum known call phase/weak decoded-array lifetime peak; not total RAM")
            axes["buffer_reads_writes_bytes"]["missing_components"] = ["constructor/model loading and host validation internals", "sample/token/parser traffic"]
            if "kernel_payload" not in execution_summary:
                axes["buffer_reads_writes_bytes"]["missing_components"].append("executed kernel/model/caller traffic")
            if "gate" not in execution_buffers and raw["mode"] in {"LOCAL_EXIT", "DIRECT_CONTEXT_H1", "HELD_CONTEXT_H8"}:
                axes["buffer_reads_writes_bytes"]["missing_components"].append("Python gate feature/scratch traffic")
            axes["peak_live_buffers"]["missing_components"] = ["constructor/model loading and caller packet/return ownership", "sample/token/parser and host validation scratch"]
            if "gate" not in execution_buffers and raw["mode"] in {"LOCAL_EXIT", "DIRECT_CONTEXT_H1", "HELD_CONTEXT_H8"}:
                axes["peak_live_buffers"]["missing_components"].append("Python gate feature/scratch lifetimes")
        if "caller_returns" in execution_summary:
            axes["peak_live_buffers"]["source_fields"].append("execution_buffers.caller_returns weak model-return releases and call boundaries; writes already in kernel bridge")
            axes["peak_live_buffers"]["missing_components"][0] = "constructor/model loading, caller packet/prediction and other scratch ownership"
            axes["buffer_reads_writes_bytes"]["missing_components"].append("actor synthetic context/cache copies and other caller traffic")
        if "kernel_setup" in execution_summary:
            setup = execution_summary["kernel_setup"]
            axes["buffer_reads_writes_bytes"]["value"] += setup["additional_setup_traffic_bytes"]
            axes["buffer_reads_writes_bytes"]["source_fields"].append("execution_buffers.kernel_setup.per_instance.setup C payloads and host allocation/copy events, once per trial")
            axes["buffer_reads_writes_bytes"]["missing_components"][0] = "gate/frontend/receiver construction and host validation internals"
            axes["peak_live_buffers"]["source_fields"].append("execution_buffers.kernel_setup temporary materialization; model/state and existing workspace capacity not counted twice")
            reservations = execution_summary["C_workspace_reservations_bytes"] + execution_summary.get("host_payloads", {}).get("gate_workspace_reservations_bytes", 0)
            axes["peak_live_buffers"]["value"] = max(axes["peak_live_buffers"]["value"], reservations + setup["temporary_materialization_peak_bytes"])
            axes["peak_live_buffers"]["missing_components"][0] = "gate/frontend/receiver construction and other caller ownership"
    raw_summary = None
    if raw_payloads is not None:
        from .gas_raw_validation import validate_raw_payloads
        raw_payloads, raw_summary = validate_raw_payloads(raw_payloads, raw)
        axes["buffer_reads_writes_bytes"]["value"] += raw_summary["additional_raw_traffic_bytes"]
        axes["buffer_reads_writes_bytes"]["source_fields"].append("raw_payload_execution per-bin parser/normalization histograms; surfaced logical values and explicit ASCII frames")
        reservations = 0 if execution_summary is None else execution_summary["C_workspace_reservations_bytes"] + execution_summary.get("host_payloads", {}).get("gate_workspace_reservations_bytes", 0)
        axes["peak_live_buffers"]["value"] = max(axes["peak_live_buffers"]["value"], reservations+raw_summary["known_raw_phase_peak_bytes"])
        axes["peak_live_buffers"]["source_fields"].append("raw_payload_execution known surfaced parser and ASCII normalization phases; opaque object storage excluded")
        for name in ("buffer_reads_writes_bytes", "peak_live_buffers"):
            axes[name]["missing_components"].append("opaque Decimal/bigint/string/JSON/iterator internals and unknown Unicode storage widths")
    ownership_summary = None
    if ownership is not None:
        from .gas_ownership_validation import validate_ownership
        ownership, ownership_summary = validate_ownership(ownership, raw, execution_buffers)
        axes['buffer_reads_writes_bytes']['value'] += ownership_summary['additional_payload_traffic_bytes']
        axes['buffer_reads_writes_bytes']['source_fields'].append('ownership_execution validated actual initialization and caller destination writes; existing state/codec/receiver writes charged once')
        reservations = execution_summary['C_workspace_reservations_bytes'] + execution_summary.get('host_payloads', {}).get('gate_workspace_reservations_bytes', 0)
        axes['peak_live_buffers']['value'] = max(axes['peak_live_buffers']['value'], reservations + ownership_summary['known_coexisting_caller_payload_peak_bytes'])
        axes['peak_live_buffers']['source_fields'].append('ownership_execution.caller.events phase-local coexistence: context/copy arrays + runtime shared identities + actual kernel/gate/codec/receiver phase')
        axes['buffer_reads_writes_bytes']['missing_components'] = [
            'constructor/adapter validation and nullable clock representation',
            'LOCAL_CACHE widening/absolute/reduction scratch and other unobserved caller conversions',
            'deployed parser representation and source/audit reconciliation',
            'opaque Decimal/bigint/string/JSON/iterator internals and unknown Unicode storage widths']
        axes['peak_live_buffers']['missing_components'] = [
            'constructor temporary last-use and host validation scratch',
            'LOCAL_CACHE widening/absolute/reduction scratch and other unobserved caller conversions',
            'sample/token/parser ownership and deployment/source-audit reconciliation',
            'opaque Decimal/bigint/string/JSON/iterator internals and unknown Unicode storage widths']
    finite_summary = None
    if finite_payloads is not None:
        from .gas_finite_payloads import validate_finite_payloads
        finite_payloads, finite_summary = validate_finite_payloads(finite_payloads, raw, execution_buffers, ownership, supplementary)
        axes['buffer_reads_writes_bytes']['value'] += finite_summary['additional_payload_RW_bytes']
        axes['buffer_reads_writes_bytes']['source_fields'].append('finite_payload_execution: actual clock RW minus previous abstract u32 clock RW; L1 RW minus already-paid cached32B read')
        axes['persistent_state_bytes']['value'] += finite_summary['additional_persistent_capacity_bytes']
        axes['persistent_state_bytes']['components']['typed_nullable_clock_validity_flags'] = finite_summary['additional_persistent_capacity_bytes']
        axes['persistent_state_bytes']['source_fields'].append('finite_payload_execution: packed5B clock replaces declared4B clock per actual instance')
        reservations = execution_summary['C_workspace_reservations_bytes'] + execution_summary.get('host_payloads',{}).get('gate_workspace_reservations_bytes',0)
        axes['peak_live_buffers']['value'] = max(axes['peak_live_buffers']['value'], reservations+finite_summary['known_L1_coexisting_peak_bytes'])
        axes['peak_live_buffers']['source_fields'].append('finite_payload_execution cache_l1_calls: current288B row + simultaneous actual192B L1 arrays; clocks are persistent aliases')
        axes['buffer_reads_writes_bytes']['missing_components'] = [
            'finite audit-runtime boundary validation array evidence',
            'deployed parser/interface and source/audit component reconciliation',
            'constructor temporary ownership beyond typed clocks',
            'opaque Decimal/bigint/string/JSON/iterator internals and unknown Unicode storage widths']
        axes['peak_live_buffers']['missing_components'] = [
            'finite audit-runtime boundary validation array evidence',
            'deployed parser/interface and source/audit ownership reconciliation',
            'constructor temporary ownership beyond typed clocks',
            'opaque Decimal/bigint/string/JSON/iterator internals and unknown Unicode storage widths']
    for name in ("buffer_reads_writes_bytes", "peak_live_buffers"):
        axes[name]["complete"] = not axes[name]["missing_components"]
    axes = {name: axes[name] for name in AXES}
    missing = [name for name in AXES if not axes[name]["complete"]]
    result = {"schema": "autorole.gas-typed-cost-report.v5", "binding": binding,
            "gate_scalars": deepcopy(legacy["gate_scalars"]), "derived": deepcopy(legacy["derived"]), "axes": axes,
            "coverage": {"complete": not missing, "missing_required_components": missing,
                         "scope": "Source-backed accepted logical operations and typed payload capacities; evaluator domain explicit; no physical energy/latency/cycles/RAM or all-instruction claim"},
            "validation": {"status": "COMPLETE_VALIDATED" if not missing else "INCOMPLETE_VALIDATED", "validated": True},
            "raw_rollout_counters": deepcopy(raw), "supplementary_policy_work": supplementary,
            "evaluation_work": work, "evaluation_binding": deepcopy(evaluation_binding),
            "local_action_schedule": deepcopy(action_schedule)}
    if execution_buffers is not None:
        result["execution_buffers"] = execution_buffers
        result["execution_buffer_summary"] = execution_summary
    if raw_payloads is not None:
        result["raw_payload_execution"] = raw_payloads
        result["raw_payload_summary"] = raw_summary
    if ownership is not None:
        result['ownership_execution'] = ownership
        result['ownership_summary'] = ownership_summary
    if finite_payloads is not None:
        result['finite_payload_execution'] = finite_payloads
        result['finite_payload_summary'] = finite_summary
    return result


def cost_report_v5(rollout, *, binding, evaluation_record=None):
    legacy = _derive(rollout, binding)
    evaluation_binding = None
    action_schedule = None
    if rollout.get("mode") in {"LOCAL_CACHE", "LOCAL_EXIT"}:
        rows = rollout.get("ticks")
        if not isinstance(rows, list):
            raise ValueError("v5 local policies require actual actions")
        action_schedule = []
        for row in rows:
            actions = row.get("actions")
            if (not isinstance(actions, list) or len(actions) != 9
                    or any(action.get("active") is not True or action.get("cheap") is not True
                           or type(action.get("full")) is not bool for action in actions)):
                raise ValueError("v5 local policy action vector differs")
            action_schedule.append({"tick": row["tick"], "full_nodes": [node for node, action in enumerate(actions) if action["full"]]})
    if evaluation_record is not None:
        rows = rollout.get("ticks")
        if not isinstance(rows, list) or [row["tick"] for row in rows] != list(range(21, 81)):
            raise ValueError("evaluation record requires the actual60rollout readouts")
        digest = prediction_digest(np.stack([row["receiver_prediction"]["mean_logits"] for row in rows]))
        evaluation_binding = {"input_logits_sha256": digest, "readout_ticks": list(range(21, 81))}
    if any(key in rollout for key in ("caller_return_execution_record", "kernel_setup_execution_record")) and ("kernel_execution_record" not in rollout or "receiver_buffer_execution_record" not in rollout):
        raise ValueError("caller return evidence requires actual C and receiver execution records")
    execution = None
    if "kernel_execution_record" in rollout or "receiver_buffer_execution_record" in rollout:
        execution = {"kernel": rollout.get("kernel_execution_record"), "receiver": rollout.get("receiver_buffer_execution_record"),
                     "kernel_action_schedule": kernel_action_schedule(rollout)}
        if "wire_buffer_execution_record" in rollout:
            execution.update(wire=rollout["wire_buffer_execution_record"], host_frame_schedule=host_frame_schedule(rollout))
        if "gate_execution_record" in rollout:
            execution["gate"] = rollout["gate_execution_record"]
        if "caller_return_execution_record" in rollout:
            execution["caller_returns"] = rollout["caller_return_execution_record"]
        if "kernel_setup_execution_record" in rollout:
            execution["kernel_setup"] = rollout["kernel_setup_execution_record"]
    return _derive_v5(legacy, rollout.get("supplementary_policy_work"), evaluation_record, evaluation_binding, action_schedule, execution, rollout.get("raw_payload_execution_record"), rollout.get('ownership_execution_record'), rollout.get('finite_payload_execution_record'))


def validate_cost_report_v5(report):
    raw = _mapping(report.get("raw_rollout_counters"), "v5 raw rollout counters")
    legacy = _derive(_rollout_from_raw(raw), report.get("binding"))
    expected = _derive_v5(legacy, report.get("supplementary_policy_work"), report.get("evaluation_work"), report.get("evaluation_binding"), report.get("local_action_schedule"), report.get("execution_buffers"), report.get("raw_payload_execution"), report.get('ownership_execution'), report.get('finite_payload_execution'))
    if not _typed_equal(report, expected):
        raise ValueError("v5 cost report does not match derived component evidence")
    return expected


def _typed_equal(value, expected):
    if isinstance(expected, bool):
        return value is expected
    if isinstance(expected, Integral):
        return isinstance(value, Integral) and not isinstance(value, bool) and value == expected
    if isinstance(expected, dict):
        return isinstance(value, dict) and set(value) == set(expected) and all(_typed_equal(value[k], x) for k, x in expected.items())
    if isinstance(expected, list):
        return isinstance(value, list) and len(value) == len(expected) and all(_typed_equal(a, b) for a, b in zip(value, expected))
    return type(value) is type(expected) and value == expected
