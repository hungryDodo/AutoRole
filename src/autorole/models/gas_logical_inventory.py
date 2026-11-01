"""Mode-bound typed model/state payloads, separate from transient peak memory."""
from autorole.data.gas_wire import ReceiverCache
from .int8_incremental import _COUNTER_KEYS


_MODES = {"FULL", "CHEAP", "BEST_STATIC", "CONTEXT_ONLY", "CONTEXT_ONLY_FULL",
          "PRESTIMULUS_FULL", "LOCAL_CACHE", "LOCAL_EXIT", "DIRECT_CONTEXT_H1", "HELD_CONTEXT_H8"}


def _axis(components, unit, sources, scope):
    return {"value": sum(components.values()), "unit": unit, "direction": "lower_better",
            "components": components, "source_fields": sources, "missing_components": [],
            "complete": True, "scope": scope}


def derive_inventory_axes(raw, supplementary_work):
    """Require the frozen mode's entire typed model/state component schema.

    This does not infer C allocation or total live-buffer/RAM completeness.
    Frontend state counts reserved logical capacity, including its warmup ring.
    """
    mode, memory = raw.get("mode"), raw.get("logical_memory")
    if mode not in _MODES or not isinstance(memory, dict):
        raise ValueError("v5 requires a known mode and its typed logical memory")
    cheap = mode not in {"FULL", "BEST_STATIC", "CONTEXT_ONLY_FULL", "PRESTIMULUS_FULL"}
    full = mode not in {"CHEAP", "CONTEXT_ONLY"}
    gate = mode in {"LOCAL_EXIT", "DIRECT_CONTEXT_H1", "HELD_CONTEXT_H8"}
    context = mode in {"DIRECT_CONTEXT_H1", "HELD_CONTEXT_H8"}
    local = mode in {"LOCAL_EXIT", "LOCAL_CACHE"}
    expected_mult = {"cheap": 9 if cheap else 0, "full": (1 if mode == "BEST_STATIC" else 9) if full else 0,
                     "gate": 9 if gate else 0, "belief": 9 if context else 0, "policy": 9 if local else 0}
    if memory.get("multiplicities") != expected_mult:
        raise ValueError("v5 model/state multiplicities differ from frozen mode")
    parameters = {}
    if cheap: parameters["cheap"] = {"W_i8": 320, "bias_i32": 40}
    if full: parameters["full"] = {"W1_i8": 1024, "b1_i32": 128, "W2_i8": 320, "b2_i32": 40, "hidden_multiplier_q30_i32": 4}
    if gate: parameters["gate"] = {"weights_i8": 30, "bias_i32": 4, "fit_logit_max_abs_accumulator_i32": 4}
    if set(memory.get("model_static", {})) != set(parameters):
        raise ValueError("v5 frozen model kinds are missing or extraneous")
    for name, expected in parameters.items():
        if memory["model_static"][name]["node_runtime_parameters"]["components"] != expected:
            raise ValueError("v5 model parameters violate frozen32/32/10 shapes")
    kernels = {}
    if cheap: kernels["cheap_incremental"] = 72
    if full: kernels["full_incremental"] = 232
    policy = ({"last_full_input_i8": 32, "last_full_output_i32": 40, "valid_u8": 1} if mode == "LOCAL_CACHE"
              else {"last_full_tick_u32": 4} if mode == "LOCAL_EXIT" else {})
    if memory.get("kernel_persistent_state") != kernels or memory.get("policy_state") != policy:
        raise ValueError("v5 persistent component schema differs from frozen mode")
    for name, size in (("cheap", 72), ("full", 232)):
        counter = raw["kernel_counters"][name]
        if expected_mult[name]:
            if set(counter) != set(_COUNTER_KEYS) or counter["persistent_state_bytes"] != size*expected_mult[name]:
                raise ValueError("v5 allocated kernel state differs from counters or frozen mode")
        elif counter:
            raise ValueError("v5 inactive kernel retains counters")
    receiver = ReceiverCache.state_accounting()
    model_components = {"node_parameter_payload": memory["model_static_bytes_total"],
                        "gate_threshold_copies": memory["runtime_configuration_bytes_total"],
                        "receiver_branch_scales": receiver["static_model_metadata_bytes"]}
    sources = ["logical_memory.model_static_bytes_total", "logical_memory.runtime_configuration_bytes_total",
               "ReceiverCache.state_accounting.static_model_metadata_bytes"]
    if mode == "LOCAL_CACHE":
        if supplementary_work is None:
            raise ValueError("v5 cache configuration requires executed policy work")
        model_components["cache_threshold_i32_copies"] = 4*9
        sources.append("supplementary_policy_work.configuration.cache_l1_threshold_i32 (int32 per node)")
    if mode == "BEST_STATIC":
        model_components["gateway_static_selection_u8"] = 1
        sources.append("selected_static_node (gateway uint8 configuration)")
    model_axis = _axis(model_components, "typed_runtime_model_and_decision_configuration_bytes", sources,
                       "Logical data parameters/configuration; excludes program constants, code, shared export metadata, ABI and physical RAM")
    frontend = raw.get("frontend_record")
    buffers = raw.get("runtime_buffer_record")
    if not isinstance(frontend, dict) or not isinstance(buffers, dict):
        raise ValueError("v5 state capacity requires bound frontend and buffer records")
    retained = max((row["end_live_components"]["receiver_prediction"] + row["end_live_components"]["pending_feedback_payload"]
                    for row in buffers["per_tick"]), default=0)
    state_components = {"node_kernel_policy_belief": memory["persistent_state_bytes_total"],
                        "receiver_cache_and_clock": receiver["array_bytes"]+receiver["control_guard_bytes"],
                        "frontend_reserved_capacity": frontend["totals"]["logical_state_bytes"],
                        "retained_intertick_payload_capacity": retained}
    state_axis = _axis(state_components, "declared_logical_persistent_capacity_bytes",
                       ["logical_memory.persistent_state_bytes_total", "ReceiverCache.state_accounting.array_bytes+control_guard_bytes",
                        "frontend_record.totals.logical_state_bytes", "runtime_buffer_record.per_tick.end_live_components"],
                       "Typed reserved state capacity plus maximum retained intertick payload; component capacity sum is not an observed simultaneous peak or physical memory")
    return {"model_bytes": model_axis, "persistent_state_bytes": state_axis}
