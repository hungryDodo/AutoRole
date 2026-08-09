"""Fail-closed lineage checks for reconstruction CTDE parents and reports."""

from __future__ import annotations

from collections.abc import Mapping


def validate_reconstruction_ctde_parent(
    checkpoint: Mapping,
    *,
    processed_fingerprint: str,
    seed: int,
) -> tuple[dict, Mapping]:
    if checkpoint.get("stage") != "multitask_qat":
        raise ValueError("reconstruction CTDE parent must be a multitask_qat checkpoint")
    if checkpoint.get("deployable_reconstruction_head") is not True:
        raise ValueError("reconstruction CTDE requires the deployable task head")
    if checkpoint.get("data_fingerprint") != processed_fingerprint:
        raise ValueError("reconstruction CTDE checkpoint/data fingerprints differ")
    if int(checkpoint.get("seed", -1)) != int(seed):
        raise ValueError("reconstruction CTDE checkpoint seed differs from run seed")
    cfg = checkpoint.get("cfg")
    state = checkpoint.get("model")
    if not isinstance(cfg, dict) or not isinstance(state, Mapping):
        raise ValueError("reconstruction CTDE checkpoint is missing cfg/model")
    model = cfg.get("model", {})
    quantization = model.get("quantization", {})
    if quantization.get("mode") != "qat_q7":
        raise ValueError("reconstruction CTDE requires a qat_q7 checkpoint")
    if int(quantization.get("task_output_scale_log2", 0)) != 1:
        raise ValueError("reconstruction CTDE requires task-output scale v3/log2=1")
    if int(model.get("sensor_dim", 0)) != 1 or int(model.get("task_dim", 0)) != 1:
        raise ValueError("reconstruction CTDE currently requires scalar sensor/task heads")
    if cfg.get("roles", {}).get("mode") != "continuous":
        raise ValueError("reconstruction CTDE parent must use continuous roles")
    weights = checkpoint.get("task_weights")
    if not isinstance(weights, Mapping) or float(weights.get("reconstruction", 0.0)) <= 0:
        raise ValueError("reconstruction CTDE parent lacks reconstruction optimization evidence")
    if any(float(weights.get(name, 0.0)) != 0.0 for name in ("forecast", "aggregation", "event")):
        raise ValueError("reconstruction CTDE parent mixes unsupported task losses")
    return cfg, state


def compact_reconstruction_ctde_result(result: Mapping) -> dict:
    forbidden = {"policy", "critic"}
    return {key: value for key, value in result.items() if key not in forbidden}


__all__ = ["compact_reconstruction_ctde_result", "validate_reconstruction_ctde_parent"]
