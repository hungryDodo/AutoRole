"""Independent binding/replay of concrete C calls and named receiver payloads.

These records extend known logical traffic/capacity. They deliberately do not
complete codec, gate, parser, caller-copy or physical-memory inventories.
"""
from copy import deepcopy
import hashlib
from numbers import Integral
import re

import numpy as np

from .int8_incremental import _COUNTER_KEYS


def _integer(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError("execution buffer counts must be nonnegative integers")
    return int(value)


def _plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list): return [_plain(v) for v in value]
    return deepcopy(value)


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def kernel_action_schedule(rollout):
    rows = ([rollout["initialization"]] if "initialization" in rollout else []) + rollout["ticks"]
    expected_ticks = list(range(20 if rollout["mode"] == "PRESTIMULUS_FULL" else 21, 81))
    if [row["tick"] for row in rows] != expected_ticks:
        raise ValueError("C execution action clock differs from frozen mode")
    result = []
    for row in rows:
        if len(row["actions"]) != 9:
            raise ValueError("C execution needs nine-node action vectors")
        for node, action in enumerate(row["actions"]):
            for kind, key in (("affine", "cheap"), ("mlp", "full")):
                if type(action[key]) is not bool:
                    raise ValueError("C execution branch flags must be boolean")
                if action[key]: result.append({"tick": row["tick"], "node": node, "kind": kind})
    return result


def _validate_call_clock(raw, schedule, local_schedule):
    mode = raw["mode"]
    if (mode in {"LOCAL_CACHE", "LOCAL_EXIT"}) != (local_schedule is not None):
        raise ValueError("local C execution requires its validated local action schedule")
    ticks = [20] if mode == "PRESTIMULUS_FULL" else [21] if mode in {"CONTEXT_ONLY","CONTEXT_ONLY_FULL"} else list(range(21,81))
    nodes = [raw["selected_static_node"]] if mode == "BEST_STATIC" else list(range(9))
    cheap = mode not in {"FULL","BEST_STATIC","CONTEXT_ONLY_FULL","PRESTIMULUS_FULL"}
    fixed_full = mode in {"FULL","BEST_STATIC","CONTEXT_ONLY_FULL","PRESTIMULUS_FULL"}
    dynamic = mode in {"LOCAL_CACHE","LOCAL_EXIT","DIRECT_CONTEXT_H1","HELD_CONTEXT_H8"}
    local = {row["tick"]: row["full_nodes"] for row in local_schedule} if local_schedule is not None else None
    at = 0
    def take(kind, tick, node):
        nonlocal at
        if at >= len(schedule) or schedule[at] != {"tick":tick,"node":node,"kind":kind}:
            raise ValueError("C call timing/order differs from frozen mode/actions")
        at += 1
    for tick in ticks:
        for node in nodes:
            if cheap: take("affine",tick,node)
            if fixed_full:
                take("mlp",tick,node)
            elif dynamic:
                if local is not None:
                    if node in local[tick]: take("mlp",tick,node)
                elif at < len(schedule) and schedule[at] == {"tick":tick,"node":node,"kind":"mlp"}:
                    take("mlp",tick,node)
    if at != len(schedule):
        raise ValueError("C call schedule contains extra or mis-timed invocations")


def _validate_kernel(record, raw, schedule, local_schedule):
    if not isinstance(record, dict): raise ValueError("C execution record must be a mapping")
    if record.get("schema") == "autorole.gas-kernel-execution.v2":
        from .gas_kernel_payload import validate_payload_kernel
        return validate_payload_kernel(_plain(record), raw, schedule, local_schedule, _validate_kernel)
    r = _plain(record)
    if set(r) != {"schema","backend","mode","input_feature_sha256","library","ctypes_abi_sizes","per_instance","calls","workspace_bytes_total","scope","excludes"}:
        raise ValueError("C execution record schema differs")
    if (r.get("schema") != "autorole.gas-kernel-execution.v1" or r.get("backend") != "c_fixed32"
            or r.get("mode") != raw["mode"] or r.get("input_feature_sha256") != raw["input_feature_sha256"]):
        raise ValueError("C execution binding differs from actor")
    if (r["scope"] != "successful concrete C calls and caller workspaces only; caller input aliases actor codes only when input_c_contiguous is true"
            or r["excludes"] != "model/state/telemetry payloads, transient caller C output[10], returned NumPy output copy, bridge-private input copies, Python objects, stack, allocator and physical RAM"):
        raise ValueError("C execution workspace scope differs")
    lib = r.get("library")
    if not isinstance(lib, dict) or set(lib) != {"path","sha256"} or not isinstance(lib.get("path"), str) or not lib["path"].startswith("/") or not _sha(lib.get("sha256")):
        raise ValueError("C execution requires loaded artifact identity")
    sizes = {"gas_inc_affine_model_sizeof": 360, "gas_inc_affine_state_sizeof": 72,
             "gas_inc_affine_workspace_sizeof": 80, "gas_inc_mlp_model_sizeof": 1516,
             "gas_inc_mlp_state_sizeof": 232, "gas_inc_mlp_workspace_sizeof": 368,
             "gas_inc_counters_sizeof": 136, "gas_inc_input_sizeof": 32, "gas_inc_output_sizeof": 40}
    actual_sizes = r.get("ctypes_abi_sizes")
    if not isinstance(actual_sizes, dict) or {k: _integer(v) for k, v in actual_sizes.items()} != sizes:
        raise ValueError("C execution ABI differs from fixed typed kernel")
    instances, calls = r.get("per_instance"), r.get("calls")
    if not isinstance(instances, list) or not isinstance(calls, list) or not isinstance(schedule, list) or len(calls) != len(schedule):
        raise ValueError("C execution lacks actual call/action schedule")
    _validate_call_clock(raw, schedule, local_schedule)
    expected_keys = set()
    mult = raw["logical_memory"]["multiplicities"]
    for kind, key in (("affine", "cheap"), ("mlp", "full")):
        nodes = ([raw["selected_static_node"]] if raw["mode"] == "BEST_STATIC" and key == "full" else list(range(mult[key])))
        expected_keys.update((kind, node) for node in nodes)
    by_instance = {}
    for item in instances:
        key = (item.get("kind"), _integer(item.get("node")))
        if key not in expected_keys or key in by_instance:
            raise ValueError("C instance allocation differs from frozen mode")
        counters = item.get("counters")
        if not isinstance(counters, dict) or set(counters) != set(_COUNTER_KEYS):
            raise ValueError("C instance counters are incomplete")
        for value in counters.values(): _integer(value)
        by_instance[key] = item
    if set(by_instance) != expected_keys:
        raise ValueError("C instance allocation is partial")
    deltas = {key: dict.fromkeys(_COUNTER_KEYS[:-1], 0) for key in expected_keys}
    last_calls = {}
    for ordinal, (call, action) in enumerate(zip(calls, schedule)):
        key = (call.get("kind"), _integer(call.get("node")))
        if (_integer(call.get("ordinal")) != ordinal or key not in expected_keys
                or action.get("kind") != key[0] or _integer(action.get("node")) != key[1]
                or not 20 <= _integer(action.get("tick")) <= 80
                or not _sha(call.get("input_sha256")) or not _sha(call.get("output_sha256"))):
            raise ValueError("C call ordinal/hash differs from actual action schedule")
        contiguous = call.get("input_c_contiguous")
        if type(contiguous) is not bool or _integer(call.get("input_copy_bytes")) != (0 if contiguous else 32):
            raise ValueError("C input alias/copy declaration differs")
        delta = call.get("counter_delta")
        if not isinstance(delta, dict) or set(delta) != set(_COUNTER_KEYS)-{"persistent_state_bytes"}:
            raise ValueError("C call counter delta is partial")
        if _integer(delta["invocations"]) != 1:
            raise ValueError("C call must account for one actual invocation")
        for name, value in delta.items(): deltas[key][name] += _integer(value)
        last_calls[key] = call
    for key, item in by_instance.items():
        expected_state_bytes = 72 if key[0] == "affine" else 232
        counter = item["counters"]
        if counter["persistent_state_bytes"] != expected_state_bytes or _integer(item["call_count"]) != deltas[key]["invocations"]:
            raise ValueError("C instance state/call count differs")
        if any(counter[k] != v for k, v in deltas[key].items()):
            raise ValueError("C call deltas do not replay instance counters")
        state = item.get("state")
        fields = {"last_input": (32, -128, 127, np.int8), "output": (10, -(1<<31), (1<<31)-1, np.int32)}
        if key[0] == "mlp": fields.update(preactivation=(32, -(1<<31), (1<<31)-1, np.int32), hidden=(32, -128, 127, np.int8))
        if not isinstance(state, dict) or set(state) != set(fields)|{"persistent_state_bytes"} or state["persistent_state_bytes"] != expected_state_bytes:
            raise ValueError("C final state payload is incomplete")
        for name, (length, low, high, dtype) in fields.items():
            values = np.asarray(state[name])
            if values.shape != (length,) or values.dtype.kind not in "iu" or np.any(values < low) or np.any(values > high) or any(isinstance(v,bool)for v in state[name]):
                raise ValueError("C final state type/range differs")
        if key in last_calls:
            if -128 in state["last_input"] or key[0] == "mlp" and any(v < 0 for v in state["hidden"]):
                raise ValueError("C invoked state still contains initialization sentinels")
            for field, digest, dtype in (("last_input", "input_sha256", np.int8), ("output", "output_sha256", np.int32)):
                if hashlib.sha256(np.asarray(state[field], dtype=dtype).tobytes()).hexdigest() != last_calls[key][digest]:
                    raise ValueError("C final state differs from last actual call")
        elif (state["last_input"] != [-128]*32 or state["output"] != [0]*10
              or key[0] == "mlp" and (state["preactivation"] != [0]*32 or state["hidden"] != [-128]*32)):
            raise ValueError("C uninvoked state differs from reset state")
    for kind, name in (("affine", "cheap"), ("mlp", "full")):
        expected = {k: sum(item["counters"][k] for (which, _), item in by_instance.items() if which == kind) for k in _COUNTER_KEYS}
        if mult[name] == 0: expected = {}
        if raw["kernel_counters"][name] != expected:
            raise ValueError("C observed counters differ from actor totals")
    workspace = sum(80 if kind == "affine" else 368 for kind, _ in expected_keys)
    if _integer(r.get("workspace_bytes_total")) != workspace:
        raise ValueError("C workspace allocation differs from actual instances")
    return r, workspace


def _receiver_events(a):
    events = []
    def e(op, name, size): events.append({"op": op, "component": name, "bytes": size})
    for op, name, size in [
        ("read","cache_acc_i32",40*a),("allocate","selected_acc_i32",40*a),("write","selected_acc_i32",40*a),("read","selected_acc_i32",40*a),
        ("allocate","selected_float_f64",80*a),("write","selected_float_f64",80*a),("release","selected_acc_i32",40*a),
        ("read","cache_branch_u8",a),("allocate","selected_branch_u8",a),("write","selected_branch_u8",a),("read","selected_branch_u8",a),
        ("read","branch_scales_f64",8*a),("allocate","scale_entries_f64",8*a),("write","scale_entries_f64",8*a),("release","selected_branch_u8",a),
        ("read","selected_float_f64",80*a),("read","scale_entries_f64",8*a),("allocate","logits_f64",80*a),("write","logits_f64",80*a),
        ("release","selected_float_f64",80*a),("release","scale_entries_f64",8*a),("read","logits_f64",80*a),
        ("allocate","mean_f64",80),("write","mean_f64",80),("release","logits_f64",80*a),
        ("read","mean_f64",80),("allocate","max_scalar_f64",8),("write","max_scalar_f64",8),("read","mean_f64",80),("read","max_scalar_f64",8),
        ("allocate","shifted_f64",80),("write","shifted_f64",80),("release","max_scalar_f64",8),
        ("read","shifted_f64",80),("allocate","exp_f64",80),("write","exp_f64",80),("release","shifted_f64",80),
        ("read","exp_f64",80),("allocate","sum_scalar_f64",8),("write","sum_scalar_f64",8),("read","exp_f64",80),("read","sum_scalar_f64",8),
        ("allocate","probabilities_f64",80),("write","probabilities_f64",80),("release","exp_f64",80),("release","sum_scalar_f64",8),
        ("read","probabilities_f64",80),("allocate","prob_scaled_f64",80),("write","prob_scaled_f64",80),("read","prob_scaled_f64",80),
        ("allocate","prob_rounded_f64",80),("write","prob_rounded_f64",80),("release","prob_scaled_f64",80),("read","prob_rounded_f64",80),
        ("allocate","codes_u8",10),("write","codes_u8",10),("release","prob_rounded_f64",80),
        ("transfer","mean_f64",80),("transfer","probabilities_f64",80),("transfer","codes_u8",10)]: e(op,name,size)
    return events


def _validate_receiver(record, raw):
    if not isinstance(record, dict): raise ValueError("receiver buffer record must be a mapping")
    r = _plain(record)
    if set(r) != {"schema","enabled","fusions","totals","scope"}:
        raise ValueError("receiver buffer record schema differs")
    if r.get("schema") != "autorole.gas-receiver-buffers.v1" or r.get("enabled") is not True:
        raise ValueError("receiver buffer observation was not enabled")
    if r.get("scope") != {"payload":"named fuse ndarray/reduction values and returned mean/probability/codes transfer",
                          "missing":"ingest/decode, feedback codec, indexing/allocator/Python/NumPy internals and physical RAM",
                          "complete_live_buffer_axis":False} or r["scope"]["complete_live_buffer_axis"]is not False:
        raise ValueError("receiver named-payload scope differs")
    mode = raw["mode"]
    clocks = [20] if mode == "PRESTIMULUS_FULL" else [21] if mode in {"CONTEXT_ONLY","CONTEXT_ONLY_FULL"} else list(range(21,81))
    nodes = [raw["selected_static_node"]] if mode == "BEST_STATIC" else list(range(9))
    a = len(nodes)
    fusions = r.get("fusions")
    if not isinstance(fusions, list) or len(fusions) != len(clocks):
        raise ValueError("receiver fusion lifetime horizon differs")
    for tick, row in zip(clocks, fusions):
        for node in row.get("active_nodes", []): _integer(node)
        for event in row.get("events", []): _integer(event.get("bytes"))
        for key in ("decision_tick", "peak_payload_bytes", "transferred_output_bytes", "logical_read_bytes", "logical_write_bytes", "end_observer_owned_bytes"): _integer(row.get(key))
        expected = {"decision_tick": tick, "active_nodes": nodes, "events": _receiver_events(a),
                    "peak_payload_bytes": max(168*a,320), "transferred_output_bytes": 170,
                    "logical_read_bytes": 258*a+656, "logical_write_bytes": 209*a+506, "end_observer_owned_bytes": 0}
        if row != expected: raise ValueError("receiver array events/traffic do not replay")
    expected_totals = {"logical_read_bytes": len(clocks)*(258*a+656), "logical_write_bytes": len(clocks)*(209*a+506), "logical_highwater_bytes": max(168*a,320)}
    if not isinstance(r.get("totals"), dict) or {k:_integer(v)for k,v in r["totals"].items()} != expected_totals:
        raise ValueError("receiver buffer totals disagree with fusion events")
    c = raw["receiver_counters"]
    if c["fusion_calls"] != len(clocks) or c["fusion_values"] != len(clocks)*a*10 or c["branch_scale_metadata_read_bytes"] != len(clocks)*a*8:
        raise ValueError("receiver fusion records differ from actual counters")
    # Cache acc/branch reads are already in the legacy persistent-state traffic.
    added_traffic = len(clocks)*(426*a+1162)
    return r, added_traffic, max(168*a,320)


def validate_execution_buffers(records, raw, local_schedule=None):
    required = {"kernel", "receiver", "kernel_action_schedule"}
    optional = {"wire", "host_frame_schedule", "gate", "caller_returns", "kernel_setup"}
    if (not isinstance(records, dict) or not required <= set(records) <= required | optional
            or ("wire" in records) != ("host_frame_schedule" in records)
            or "gate" in records and "wire" not in records
            or "caller_returns" in records and "wire" not in records):
        raise ValueError("execution buffers require paired C/receiver/action records")
    kernel, workspace = _validate_kernel(records["kernel"], raw, records["kernel_action_schedule"], local_schedule)
    receiver, traffic, receiver_peak = _validate_receiver(records["receiver"], raw)
    summary = {
        "additional_receiver_traffic_bytes": traffic, "C_workspace_reservations_bytes": workspace,
        "receiver_named_payload_peak_bytes": receiver_peak,
        "scope": "Known explicit C workspace plus named receiver payloads; caller/gate/codec/parser and physical allocation remain incomplete"}
    if kernel["schema"] == "autorole.gas-kernel-execution.v2":
        from .gas_kernel_payload import payload_summary
        summary["kernel_payload"] = payload_summary(kernel, raw)
    normalized = {"kernel": kernel, "receiver": receiver, "kernel_action_schedule": _plain(records["kernel_action_schedule"])}
    if "wire" in records:
        from .gas_host_payloads import validate_host_payloads
        extras = {key: _plain(records[key]) for key in ("wire", "host_frame_schedule", "gate") if key in records}
        summary["host_payloads"] = validate_host_payloads(extras, raw, kernel, normalized["kernel_action_schedule"])
        normalized.update(extras)
    if "caller_returns" in records:
        from .gas_caller_validation import validate_caller_returns
        normalized["caller_returns"], summary["caller_returns"] = validate_caller_returns(
            records["caller_returns"], raw, kernel, normalized["kernel_action_schedule"],
            normalized["host_frame_schedule"])
    if "kernel_setup" in records:
        from .gas_setup_validation import validate_kernel_setup
        normalized["kernel_setup"], summary["kernel_setup"] = validate_kernel_setup(records["kernel_setup"], raw, kernel)
    return normalized, summary
