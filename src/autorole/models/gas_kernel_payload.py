"""Validate new optional C payload records without rewriting historical v1s."""
from copy import deepcopy
from numbers import Integral


PAYLOAD_FIELDS = ("model_read_bytes", "input_read_bytes", "state_read_bytes", "state_write_bytes",
                  "workspace_read_bytes", "workspace_write_bytes", "caller_output_write_bytes")


def _count(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < 1 << 64:
        raise ValueError("C payload count must be uint64")
    return int(value)


def _bridge_expected(copied):
    events = []
    def e(op, component, size): events.append({"op": op, "component": component, "bytes": size})
    if copied:
        e("allocate", "input_copy_i8", 32)
        e("read", "caller_input_i8", 32)
        e("write", "input_copy_i8", 32)
    e("allocate", "caller_output_i32", 40)
    e("read", "caller_output_i32", 40)
    e("allocate", "returned_output_i32", 40)
    e("write", "returned_output_i32", 40)
    e("release", "caller_output_i32", 40)
    if copied: e("release", "input_copy_i8", 32)
    e("transfer", "returned_output_i32", 40)
    return {"schema": "autorole.gas-bridge-buffers.v1", "events": events,
            "peak_payload_bytes": 112 if copied else 80,
            "logical_read_bytes": 72 if copied else 40,
            "logical_write_bytes": 72 if copied else 40,
            "transferred_output_bytes": 40, "end_bridge_owned_bytes": 0,
            "scope": "named bridge input copy, C output and returned NumPy payload; excludes validation, constructor initialization, actor return lifetimes, Python/NumPy internals and physical RAM"}


def validate_payload_kernel(record, raw, schedule, local_schedule, validate_v1):
    """Reuse unchanged v1 action/state validation, then check new payloads.

    This checks record consistency. Numerical all-call reproduction and actual
    C access-count replay require the separately retained differential run.
    """
    r = deepcopy(record)
    if (r.get("scope") != "successful concrete C calls, explicit C payload value accesses, named bridge arrays and caller workspaces"
            or r.get("excludes") != "constructor/model-loading internals, actor return lifetimes, gate/codec/parser, telemetry, Python/NumPy internals, compiler stack and physical RAM"):
        raise ValueError("C payload execution scope differs")
    old = deepcopy(r)
    old.update(schema="autorole.gas-kernel-execution.v1",
               scope="successful concrete C calls and caller workspaces only; caller input aliases actor codes only when input_c_contiguous is true",
               excludes="model/state/telemetry payloads, transient caller C output[10], returned NumPy output copy, bridge-private input copies, Python objects, stack, allocator and physical RAM")
    if _count(old["ctypes_abi_sizes"].pop("gas_inc_payload_traffic_sizeof", None)) != 56:
        raise ValueError("C payload observer ABI must be seven uint64 fields")
    for call in old.get("calls", []):
        traffic = call.pop("payload_traffic", None)
        bridge = call.pop("bridge_buffers", None)
        if not isinstance(traffic, dict) or set(traffic) != set(PAYLOAD_FIELDS):
            raise ValueError("C payload record is partial")
        for value in traffic.values(): _count(value)
        if traffic["caller_output_write_bytes"] != 40 or traffic["input_read_bytes"] < 64:
            raise ValueError("C payload record lacks input validation/scan or output copy")
        if bridge != _bridge_expected(not call.get("input_c_contiguous")):
            raise ValueError("bridge allocation/copy/lifetime record differs")
        for event in bridge["events"]: _count(event["bytes"])
        for key in ("peak_payload_bytes", "logical_read_bytes", "logical_write_bytes", "transferred_output_bytes", "end_bridge_owned_bytes"):
            _count(bridge[key])
    _, workspace = validate_v1(old, raw, schedule, local_schedule)
    return r, workspace


def payload_summary(record, raw):
    calls = record["calls"]
    observed = sum(sum(call["payload_traffic"].values()) for call in calls)
    replaced = sum(c.get("state_read_bytes", 0) + c.get("state_write_bytes", 0)
                   for c in raw["kernel_counters"].values())
    bridge = sum(call["bridge_buffers"]["logical_read_bytes"] + call["bridge_buffers"]["logical_write_bytes"] for call in calls)
    return {"observed_C_payload_traffic_bytes": observed,
            "replaced_abstract_kernel_state_traffic_bytes": replaced,
            "additional_bridge_copy_traffic_bytes": bridge,
            "kernel_traffic_adjustment_bytes": observed + bridge - replaced,
            "bridge_named_payload_peak_bytes": max((call["bridge_buffers"]["peak_payload_bytes"] for call in calls), default=0),
            "scope": "Explicit C source-value payload accesses and named bridge copies; not machine loads, all instructions or whole RAM"}
