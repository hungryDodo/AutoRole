"""Logical primitive and typed-memory accounting for frozen gas policies.

This is deliberately an operation schema, not a CPU instruction or physical
memory model.  Validation scans and Python/NumPy implementation work are out
of scope.  Models are represented by their deployment types; the reference
kernels may retain widened private copies, which are not charged here.
"""
from __future__ import annotations

from collections.abc import Mapping, MutableMapping
import numbers

import numpy as np


def add(counter: MutableMapping[str, int] | None, **increments: int) -> None:
    """Add nonnegative, typed logical primitives to an optional counter map."""
    if counter is None:
        return
    for name, value in increments.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 0:
            raise ValueError("logical primitive increments must be nonnegative")
        previous = counter.get(name, 0)
        if (isinstance(previous, (bool, np.bool_)) or not isinstance(previous, numbers.Integral)
                or previous < 0):
            raise ValueError("existing logical primitive counts must be nonnegative integers")
        counter[name] = previous + value


def empty_policy_counters() -> dict[str, int]:
    """Return the stable, zero-filled policy primitive schema."""
    return {name: 0 for name in (
        "gate_feature_logit_multiplications", "gate_feature_logit_divisions",
        "gate_feature_logit_roundings", "gate_feature_logit_clamp_comparisons",
        "gate_feature_probability_multiplications", "gate_feature_probability_divisions",
        "gate_feature_probability_roundings", "gate_feature_probability_adds",
        "gate_feature_age_multiplications", "gate_feature_age_divisions",
        "gate_feature_age_roundings", "gate_feature_age_clamp_comparisons",
        "gate_feature_identity_comparisons", "gate_feature_identity_writes",
        "gate_macs", "gate_bias_adds", "gate_strict_threshold_comparisons",
        "local_cache_l1_subtracts", "local_cache_l1_abs_sign_comparisons", "local_cache_l1_reduction_adds",
        "local_cache_state_read_bytes",
        "local_cache_state_write_bytes", "local_cache_refreshes",
        "local_cache_threshold_comparisons",
        "local_exit_tick_state_read_bytes", "local_exit_tick_state_write_bytes",
    )}


def _array_bytes(model: Mapping[str, object], name: str, dtype: np.dtype) -> int:
    return int(np.asarray(model[name], dtype=dtype).nbytes)


def model_static_bytes(model: Mapping[str, object], kind: str) -> dict[str, object]:
    """Classify local integer payload separately from export/receiver metadata.

    This is a typed artifact/accounting record, not an assertion about C
    allocation, ``sizeof`` or physical RAM.  Shapes remain compile-time
    constants.  ``node_runtime_parameters`` contains exactly values consumed
    by local integer execution; float scales and validation-only fields remain
    visible in ``export_host_receiver_metadata`` instead of being hidden in a
    node-runtime total.
    """
    if kind == "cheap":
        runtime = {"W_i8": _array_bytes(model, "W", np.int8),
                   "bias_i32": _array_bytes(model, "bias", np.int32)}
        metadata = {"input_scale_f64": 8, "weight_scale_f64": 8}
        runtime_consumers = {
            "W_i8": ["int8_incremental.IncrementalAffine.infer._weights", "int8_head.c:MODEL_WEIGHTS"],
            "bias_i32": ["int8_incremental.IncrementalAffine.infer._bias", "int8_head.c:MODEL_BIAS"],
        }
        metadata_consumers = {
            "input_scale_f64": ["gas_policy._rollout_policy_rows:cheap_scale", "int8_linear.dequantize_logits"],
            "weight_scale_f64": ["gas_policy._rollout_policy_rows:cheap_scale", "int8_linear.dequantize_logits"],
        }
    elif kind == "full":
        runtime = {"W1_i8": _array_bytes(model, "W1", np.int8),
                   "b1_i32": _array_bytes(model, "b1", np.int32),
                   "W2_i8": _array_bytes(model, "W2", np.int8),
                   "b2_i32": _array_bytes(model, "b2", np.int32),
                   "hidden_multiplier_q30_i32": 4}
        metadata = {"w1_scale_f64": 8, "output_scale_f64": 8}
        runtime_consumers = {
            "W1_i8": ["int8_incremental.IncrementalMLP.infer._w1", "int8_mlp.c:MODEL_W1"],
            "b1_i32": ["int8_incremental.IncrementalMLP.infer._b1", "int8_mlp.c:MODEL_B1"],
            "W2_i8": ["int8_incremental.IncrementalMLP.infer._w2", "int8_mlp.c:MODEL_W2"],
            "b2_i32": ["int8_incremental.IncrementalMLP.infer._b2", "int8_mlp.c:MODEL_B2"],
            "hidden_multiplier_q30_i32": ["int8_incremental.IncrementalMLP.infer._multiplier", "int8_mlp.c:MODEL_HIDDEN_MULTIPLIER_Q30"],
        }
        metadata_consumers = {
            "w1_scale_f64": ["int8_mlp._validate", "gas_training.loss_gradient"],
            "output_scale_f64": ["gas_policy._rollout_policy_rows:full_scale", "int8_mlp.dequantize_mlp_logits"],
        }
    elif kind == "gate":
        runtime = {"weights_i8": _array_bytes(model, "weights", np.int8),
                   "bias_i32": 4, "fit_logit_max_abs_accumulator_i32": 4}
        metadata = {"input_scale_f64": 8, "weight_scale_f64": 8, "output_scale_f64": 8}
        if "accumulator_bound" in model:
            metadata["accumulator_bound_i32"] = 4
        runtime_consumers = {
            "weights_i8": ["gas_gate.gate_action", "gas_gate.c:gas_gate_accumulate"],
            "bias_i32": ["gas_gate.gate_action", "gas_gate.c:gas_gate_accumulate"],
            "fit_logit_max_abs_accumulator_i32": ["gas_gate.encode_features", "gas_gate.c:gas_gate_feature_codes"],
        }
        metadata_consumers = {
            "input_scale_f64": ["gas_gate.export_gate:export provenance convention"],
            "weight_scale_f64": ["gas_gate.export_gate"],
            "output_scale_f64": ["gas_gate._model validation"],
        }
        if "accumulator_bound_i32" in metadata:
            metadata_consumers["accumulator_bound_i32"] = ["gas_gate._model validation"]
    else:
        raise ValueError("unknown gas model kind")
    components = {**runtime, **metadata}
    return {
        "node_runtime_parameters": {
            "components": runtime,
            "total_bytes": sum(runtime.values()),
            "consumer_symbols": runtime_consumers,
            "classification": "local integer runtime parameter payload",
        },
        "export_host_receiver_metadata": {
            "components": metadata,
            "total_bytes": sum(metadata.values()),
            "consumer_symbols": metadata_consumers,
            "classification": "export, host validation/dequantization, or receiver metadata",
        },
        "components": components,
        "total_bytes": sum(components.values()),
        "node_runtime_total_bytes": sum(runtime.values()),
    }


def logical_memory_record(*, cheap_model: Mapping[str, object], full_model: Mapping[str, object],
                          gate_model: Mapping[str, object] | None, needs_cheap: bool,
                          needs_full: bool, mode: str) -> dict[str, object]:
    """Per-node logical model/state record for a rollout mode.

    Belief state is the canonical UINT8[10], generation UINT32, valid UINT8,
    last-decision-tick UINT32 representation. Cache and local-exit state are
    separately allocated only by the modes that consume them.
    """
    models: dict[str, object] = {}
    kernel_state: dict[str, int] = {}
    if needs_cheap:
        models["cheap"] = model_static_bytes(cheap_model, "cheap")
        kernel_state["cheap_incremental"] = 32 + 4 * 10
    if needs_full:
        models["full"] = model_static_bytes(full_model, "full")
        hidden = int(full_model["hidden"])
        kernel_state["full_incremental"] = 32 + 5 * hidden + 4 * 10
    if gate_model is not None:
        models["gate"] = model_static_bytes(gate_model, "gate")
    policy_state: dict[str, int] = {}
    if mode == "LOCAL_CACHE":
        policy_state = {"last_full_input_i8": 32, "last_full_output_i32": 40,
                        "valid_u8": 1}
    elif mode == "LOCAL_EXIT":
        policy_state = {"last_full_tick_u32": 4}
    full_nodes = 1 if mode == "BEST_STATIC" and needs_full else 9 if needs_full else 0
    cheap_nodes = 9 if needs_cheap else 0
    gate_nodes = 9 if gate_model is not None else 0
    policy_nodes = 9 if policy_state else 0
    belief_nodes = 9 if mode in {"DIRECT_CONTEXT_H1", "HELD_CONTEXT_H8"} else 0
    multiplicities = {"cheap": cheap_nodes, "full": full_nodes, "gate": gate_nodes,
                      "belief": belief_nodes, "policy": policy_nodes}
    model_total = sum(models[name]["node_runtime_total_bytes"] * multiplicities[name]
                      for name in models)
    metadata_shared = sum(record["export_host_receiver_metadata"]["total_bytes"] for record in models.values())
    metadata_if_copied = sum(models[name]["export_host_receiver_metadata"]["total_bytes"] * multiplicities[name] for name in models)
    artifact_shared = sum(record["total_bytes"] for record in models.values())
    state_total = (kernel_state.get("cheap_incremental", 0) * cheap_nodes
                   + kernel_state.get("full_incremental", 0) * full_nodes
                   + 19 * belief_nodes + sum(policy_state.values()) * policy_nodes)
    per_active_template = sum(kernel_state.values()) + (19 if belief_nodes else 0) + sum(policy_state.values())
    runtime_configuration = ({"gate_strict_threshold_i32": 4} if gate_model is not None else {})
    return {"scope": "typed logical parameter/state record; excludes compiled allocation, sizeof and physical RAM",
            "model_static": models,
            "multiplicities": multiplicities,
            "model_static_bytes_total": model_total,
            "shared_model_metadata_bytes_total": metadata_shared,
            "metadata_bytes_if_copied_per_node": metadata_if_copied,
            "logical_artifact_payload_bytes_shared": artifact_shared,
            "ownership_domains": {"model_static_bytes_total": "node-runtime parameter payload summed over deployed node copies",
                                  "shared_model_metadata_bytes_total": "one active-model metadata bank; not node execution storage",
                                  "metadata_bytes_if_copied_per_node": "hypothetical full-export copies; excluded from runtime payload",
                                  "logical_artifact_payload_bytes_shared": "one typed model payload per active kind; not serialized file size"},
            "runtime_configuration": runtime_configuration,
            "runtime_configuration_bytes_per_node": sum(runtime_configuration.values()),
            "runtime_configuration_bytes_total": sum(runtime_configuration.values()) * gate_nodes,
            "runtime_configuration_ownership": "one strict-threshold parameter per gate node; not measured ABI storage",
            "kernel_persistent_state": kernel_state,
            "belief_state": ({"probability_codes_u8": 10, "generation_tick_u32": 4,
                              "valid_u8": 1, "last_decision_tick_u32": 4} if belief_nodes else {}),
            "policy_state": policy_state,
            "gate_transient_scratch": {"feature_codes_i8": 30, "accumulator_i32": 4} if gate_model is not None else {},
            "persistent_state_bytes": per_active_template,
            "persistent_state_bytes_scope": "per_active_template_node",
            "persistent_state_bytes_total": state_total}


__all__ = ["add", "empty_policy_counters", "logical_memory_record", "model_static_bytes"]
