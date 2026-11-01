"""Validation for prospective gas constructor/caller initialization evidence.

This is deliberately an inventory validator, not a deployment-cost closure.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping

import numpy as np


_CONTEXT = {"DIRECT_CONTEXT_H1", "HELD_CONTEXT_H8"}
_GATED = _CONTEXT | {"LOCAL_EXIT"}


def _fail(message):
    raise ValueError(f"gas initialization evidence: {message}")


def _groups(item, owner, label):
    if (not isinstance(item, Mapping) or set(item) != {'schema', 'owner', 'resets'}
            or item.get("schema") != "autorole.gas_initialization_record.v1" or item.get("owner") != owner):
        _fail(f"{label} schema/owner differs")
    groups = item.get("resets")
    if not isinstance(groups, list) or not groups:
        _fail(f"{label} requires initialization groups")
    for index, group in enumerate(groups):
        if (not isinstance(group, Mapping) or set(group) != {"origin", "reset_index", "events"}
                or type(group.get("reset_index")) is not int or group["reset_index"] != index
                or group.get("origin") != ("constructor" if index == 0 else "reset")):
            _fail(f"{label} reset ordering differs")
        if not isinstance(group.get("events"), list): _fail(f"{label} events differ")
    return groups


def _event_payload(event, label):
    required = {"source", "site", "field", "operation", "dtype", "shape", "bytes", "snapshot_hex", "sha256"}
    if not isinstance(event, Mapping) or set(event) != required or event["operation"] not in {"read", "write", "capacity", "unresolved"}:
        _fail(f"{label} event schema differs")
    if event["operation"] in {"read", "write"}:
        try:
            if type(event['bytes']) is not int or event['bytes'] < 0: raise ValueError
            dtype = np.dtype(event["dtype"])
            if dtype.byteorder not in {"<", "|", "="} or not isinstance(event["shape"], list): raise ValueError
            payload = bytes.fromhex(event["snapshot_hex"])
            if int(event["bytes"]) != len(payload) or hashlib.sha256(payload).hexdigest() != event["sha256"]:
                raise ValueError
            if int(np.prod(event["shape"], dtype=np.int64)) * dtype.itemsize != len(payload): raise ValueError
        except (TypeError, ValueError, OverflowError):
            _fail(f"{label} typed snapshot/hash differs")
        return payload
    if event["snapshot_hex"] is not None or event["sha256"] is not None:
        _fail(f"{label} non-value event has snapshot")
    if event["operation"] == "unresolved" and any(event[key] is not None for key in ("dtype", "shape", "bytes")):
        _fail(f"{label} unresolved event invents representation")
    if event['operation'] == 'capacity' and (type(event['bytes']) is not int or event['bytes'] < 0):
        _fail(f'{label} capacity type differs')
    return None


def _only_constructor(groups, label):
    if len(groups) != 1: _fail(f"{label} has unexpected reset groups for one rollout")
    return groups[0]["events"]


def _assert_fields(events, expected, label):
    def canonical(dtype):
        if dtype is None or dtype == "ctypes_abi": return dtype
        if not isinstance(dtype, str): _fail(f"{label} dtype differs")
        return dtype if "/" in dtype else np.dtype(dtype).newbyteorder("<").str
    actual = [(event["field"], event["operation"], canonical(event["dtype"]), tuple(event["shape"]) if event["shape"] is not None else None, event["bytes"])
              for event in events]
    expected = [(field, operation, canonical(dtype), shape, size) for field, operation, dtype, shape, size in expected]
    if actual != expected: _fail(f"{label} event inventory differs")
    for index, event in enumerate(events): _event_payload(event, f"{label}[{index}]")


def _frontends(record, raw):
    frontends, frontend_raw = record.get("frontends"), raw.get("frontend_record")
    mode = raw.get("mode")
    if frontend_raw is None:
        if frontends is not None: _fail("frontends exist without raw frontend record")
        return 0
    if not isinstance(frontends, list): _fail("frontends missing for raw frontend record")
    selected = frontend_raw.get("selected_nodes") if isinstance(frontend_raw, Mapping) else None
    if not isinstance(selected, list) or sorted(selected) != sorted(set(selected)):
        _fail("raw frontend selected nodes differ")
    if [row.get("node") if isinstance(row, Mapping) else None for row in frontends] != selected:
        _fail("frontend instances do not bind raw selected nodes")
    for row in frontends:
        if set(row) != {'node', 'initialization'} or type(row['node']) is not int:
            _fail('frontend node inventory differs')
        events = _only_constructor(_groups(row.get("initialization"), "GasStreamingFrontend", "frontend"), "frontend")
        expected = [("current_sums_i64", "write", "<i8", (8,), 64), ("current_count_u16", "write", "<u2", (), 2),
                    ("baseline_sums_i64", "write", "<i8", (8,), 64), ("baseline_count_u16", "write", "<u2", (), 2),
                    ("raw_tail_four_bins", "capacity", "<i8/u2", (4,), 264), ("feature_history_i8", "capacity", "<i1", (4, 8), 32),
                    ("second_u8", "write", "<u1", (), 1), ("baseline_ready_u8", "write", "<u1", (), 1), ("emit_prestimulus_u8", "write", "<u1", (), 1)]
        _assert_fields(events, expected, "frontend")
        if any(event["source"] != "src/autorole/data/gas_streaming.py" or event["site"] != "GasStreamingFrontend.__init__" for event in events): _fail("frontend source site differs")
        expected_payloads = [np.zeros(8, "<i8").tobytes(), np.zeros((), "<u2").tobytes(), np.zeros(8, "<i8").tobytes(), np.zeros((), "<u2").tobytes(), None, None, np.zeros((), "<u1").tobytes(), np.zeros((), "<u1").tobytes(), np.asarray(mode == "PRESTIMULUS_FULL", "<u1").tobytes()]
        if any(_event_payload(event, "frontend") != payload for event, payload in zip(events, expected_payloads) if payload is not None): _fail("frontend initial value differs")
    return len(frontends)


def _traffic_bytes(item):
    return sum(int(event["bytes"] or 0) for group in item["resets"] for event in group["events"]
               if event["operation"] in {"read", "write"})


def validate_initializations(record, raw, execution):
    """Validate source-site initialization inventory and return non-closure facts."""
    if not isinstance(record, Mapping) or record.get("schema") != "autorole.gas-constructor-caller.v1": _fail("aggregate schema differs")
    if not isinstance(raw, Mapping) or not isinstance(execution, Mapping): _fail("raw/execution bindings differ")
    mode = raw.get("mode")
    if record.get("mode") != mode: _fail("aggregate mode differs from raw")
    unresolved = []
    receiver_events = _only_constructor(_groups(record.get("receiver"), "ReceiverCache", "receiver"), "receiver")
    receiver_expected = [("validated_branch_scales_f64", "read", "<f8", (2,), 16), ("branch_scales_float64", "write", "<f8", (2,), 16),
                         ("scale_validation_intermediates", "unresolved", None, None, None), ("acc_int32", "write", "<i4", (9, 10), 360),
                         ("branch_uint8", "write", "<u1", (9,), 9), ("tick_uint32", "write", "<u4", (9,), 36),
                         ("valid_uint8", "write", "<u1", (9,), 9), ("last_decision_tick", "unresolved", None, None, None)]
    _assert_fields(receiver_events, receiver_expected, "receiver")
    if any(event["source"] != "src/autorole/data/gas_wire.py" for event in receiver_events): _fail("receiver source differs")
    if ([event["site"] for event in receiver_events]
            != ["ReceiverCache.__init__", "ReceiverCache.__init__", "ReceiverCache.__init__._scale_vector"]
            + ["ReceiverCache.reset"] * 5): _fail("receiver source site differs")
    if any(_event_payload(event, "receiver") != bytes(int(event["bytes"] or 0)) for event in receiver_events[3:7]): _fail("receiver zero initialization differs")
    unresolved.extend(["receiver.scale_validation_intermediates", "receiver.last_decision_tick"])
    wire = execution.get("wire")
    scales = wire.get("receiver_branch_scales_f64") if isinstance(wire, Mapping) else None
    expected_scale = np.asarray(scales, dtype="<f8")
    if expected_scale.shape != (2,) or receiver_events[0]["snapshot_hex"] != expected_scale.tobytes().hex() or receiver_events[1]["snapshot_hex"] != expected_scale.tobytes().hex():
        _fail("receiver scales differ from wire binding")
    beliefs = record.get("beliefs")
    if not isinstance(beliefs, list) or len(beliefs) != (9 if mode in _CONTEXT else 0): _fail("belief mode multiplicity differs")
    for node, row in enumerate(beliefs):
        if (not isinstance(row, Mapping) or set(row) != {'node', 'initialization'}
                or type(row.get('node')) is not int or row['node'] != node):
            _fail("belief node inventory differs")
        events = _only_constructor(_groups(row.get("initialization"), "CausalBeliefState", "belief"), "belief")
        _assert_fields(events, [("initial_probability_codes_u8", "write", "<u1", (10,), 10), ("initial_probability_codes_u8", "read", "<u1", (10,), 10), ("codes_uint8", "write", "<u1", (10,), 10), ("generation_tick_u32", "write", "<u4", (), 4), ("valid_u8", "write", "<u1", (), 1), ("last_decision_tick", "unresolved", None, None, None)], "belief")
        if events[0]["source"] != "src/autorole/models/gas_gate.py" or events[0]["site"] != "initial_probability_codes" or any(event["source"] != "src/autorole/data/gas_wire.py" or event["site"] != "CausalBeliefState.reset" for event in events[1:]): _fail("belief source site differs")
        if [_event_payload(event, "belief") for event in events[:5]] != [bytes([26]) * 10, bytes([26]) * 10, bytes([26]) * 10, bytes(4), bytes(1)]: _fail("belief initial value differs")
        unresolved.append(f"belief[{node}].last_decision_tick")
    local_events = _only_constructor(_groups(record.get("local_policy"), "LocalPolicyArrays", "local policy"), "local policy")
    local_expected = {"LOCAL_CACHE": [("cache_input", "write", "<i1", (9, 32), 288), ("cache_output", "write", "<i4", (9, 10), 360), ("cache_valid", "write", "<u1", (9,), 9)],
                      "LOCAL_EXIT": [("local_exit_tick", "write", "<u4", (9,), 36)]}.get(mode, [])
    _assert_fields(local_events, local_expected, "local policy")
    if any(event["source"] != "src/autorole/models/gas_policy.py" or event["site"] != "_rollout_policy_rows." + event["field"] + "=np.zeros" or _event_payload(event, "local policy") != bytes(int(event["bytes"])) for event in local_events): _fail("local policy source/value differs")
    gate = record.get("gate")
    if (gate is not None) != (mode in _GATED): _fail("gate mode multiplicity differs")
    gate_instances = 0
    if gate is not None:
        gate_events = _only_constructor(_groups(gate, "GateExecution", "gate"), "gate")
        gate_execution = execution.get("gate")
        binding = gate_execution.get("model_threshold_binding") if isinstance(gate_execution, Mapping) else None
        if not isinstance(binding, Mapping): _fail("gate execution binding differs")
        expected_fields = {
            "model_binding.weights_i8": np.asarray(binding.get("weights_i8"), dtype="<i1"),
            "model_binding.bias_i32": np.asarray(binding.get("bias"), dtype="<i4"),
            "model_binding.fit_max_abs_accumulator_i32": np.asarray(binding.get("fit_max_abs_accumulator"), dtype="<i4"),
            "model_binding.threshold_i32": np.asarray(binding.get("threshold"), dtype="<i4"),
        }
        if expected_fields["model_binding.weights_i8"].shape != (30,): _fail("gate binding weights differ")
        expected_inventory = []
        expected_payloads = []
        for node in range(9):
            prefix = f"model[{node}]"
            expected_inventory.extend([(f"{prefix}.logical_fields", "write", "<u1", (42,), 42),
                ("model_binding.weights_i8", "read", "<i1", (30,), 30), (f"{prefix}.weights_i8", "write", "<i1", (30,), 30),
                ("model_binding.bias_i32", "read", "<i4", (), 4), (f"{prefix}.bias_i32", "write", "<i4", (), 4),
                ("model_binding.fit_max_abs_accumulator_i32", "read", "<i4", (), 4), (f"{prefix}.fit_max_abs_accumulator_i32", "write", "<i4", (), 4),
                ("model_binding.threshold_i32", "read", "<i4", (), 4), (f"{prefix}.threshold_i32", "write", "<i4", (), 4),
                (f"workspace[{node}].features", "write", "<i1", (30,), 30), (f"{prefix}.ctypes_abi", "capacity", "ctypes_abi", (44,), 44)])
            expected_payloads.extend([bytes(42), expected_fields["model_binding.weights_i8"].tobytes(), expected_fields["model_binding.weights_i8"].tobytes(), expected_fields["model_binding.bias_i32"].tobytes(), expected_fields["model_binding.bias_i32"].tobytes(), expected_fields["model_binding.fit_max_abs_accumulator_i32"].tobytes(), expected_fields["model_binding.fit_max_abs_accumulator_i32"].tobytes(), expected_fields["model_binding.threshold_i32"].tobytes(), expected_fields["model_binding.threshold_i32"].tobytes(), bytes(30), None])
        _assert_fields(gate_events, expected_inventory, "gate")
        if any(event["source"] != "src/autorole/models/gas_gate_execution.py" or event["site"] != "GateExecution.__init__" for event in gate_events): _fail("gate source site differs")
        if any(_event_payload(event, "gate") != payload for event, payload in zip(gate_events, expected_payloads) if payload is not None): _fail("gate initial value differs")
        gate_instances = 9
    frontend_instances = _frontends(record, raw)
    initialization_items = [record["receiver"], record["local_policy"]]
    initialization_items += [row["initialization"] for row in beliefs]
    if gate is not None: initialization_items.append(gate)
    if record.get("frontends") is not None: initialization_items += [row["initialization"] for row in record["frontends"]]
    return {"additional_initialization_traffic_bytes": sum(_traffic_bytes(item) for item in initialization_items),
            "unresolved_fields": unresolved, "frontend_instances": frontend_instances,
            "belief_instances": len(beliefs), "gate_instances": gate_instances,
            "local_initialization_bytes": sum(int(event["bytes"] or 0) for event in local_events),
            "complete_deployment_cost": False}


__all__ = ["validate_initializations"]
