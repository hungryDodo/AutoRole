"""Configuration, objective, and reporting contracts for temporal pretraining."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from autorole.data.types import SensorGraphData
from autorole.models.sensor_quantization import build_affine_q7_sensor_contract
from autorole.train.checkpoints import config_fingerprint


DEFAULT_TASK_WEIGHTS = {
    "reconstruction": 1.0,
    "forecast": 1.0,
    "aggregation": 0.5,
    "event": 1.0,
}


class TemporalPretrainHeads(nn.Module):
    def __init__(self, hidden_dim: int, sensor_dim: int):
        super().__init__()
        self.reconstruction = nn.Linear(hidden_dim, sensor_dim)
        self.forecast = nn.Linear(hidden_dim, sensor_dim)
        self.aggregation = nn.Linear(hidden_dim, sensor_dim)


def prepare_multitask_config(
    cfg: dict, data: SensorGraphData, quantization_mode: str
) -> dict:
    if quantization_mode not in {"float", "qat_q7"}:
        raise ValueError("multi-task quantization mode must be float or qat_q7")
    output = deepcopy(cfg)
    output.setdefault("data", {})["num_nodes"] = len(data.node_ids)
    output.setdefault("model", {})["sensor_dim"] = int(data.x.shape[-1])
    output["model"]["task_dim"] = 2
    quantization = output["model"].setdefault("quantization", {})
    quantization["mode"] = quantization_mode
    quantization["enabled"] = quantization_mode == "qat_q7"
    if quantization_mode == "qat_q7":
        quantization["int_bits"] = 8
        quantization["sensor_input"] = build_affine_q7_sensor_contract(data)
    else:
        quantization.pop("sensor_input", None)
    output.setdefault("roles", {})["mode"] = "continuous"
    node_limit = max(len(data.node_ids) - 1, 1)
    output.setdefault("graph", {})["max_neighbors"] = min(
        int(output["graph"].get("max_neighbors", node_limit)), node_limit
    )
    output.setdefault("hardware", {})["max_mailbox_neighbors"] = min(
        int(output["hardware"].get("max_mailbox_neighbors", node_limit)), node_limit
    )
    return output


def resolve_task_weights(task_weights: Mapping[str, float]) -> dict[str, float]:
    expected = set(DEFAULT_TASK_WEIGHTS)
    if not isinstance(task_weights, Mapping) or set(task_weights).difference(expected):
        raise ValueError("task weights contain unsupported objectives")
    weights = {
        **DEFAULT_TASK_WEIGHTS,
        **{key: float(value) for key, value in task_weights.items()},
    }
    values = np.asarray([weights[name] for name in sorted(expected)], dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or not np.any(values > 0):
        raise ValueError("task weights must be finite, non-negative, and not all zero")
    return weights


def masked_mse(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    denominator = mask.sum()
    if float(denominator.detach().cpu()) == 0.0:
        return prediction.sum() * 0.0
    return ((prediction - target).square() * mask).sum() / denominator


def masked_event_loss(
    logits: torch.Tensor,
    target: torch.Tensor | None,
    mask: torch.Tensor | None,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if target is None or mask is None or float(mask.sum().detach().cpu()) == 0.0:
        return logits.sum() * 0.0
    losses = F.cross_entropy(
        logits.reshape(-1, 2),
        target.reshape(-1),
        weight=class_weights,
        reduction="none",
    )
    flat_mask = mask.reshape(-1)
    return (losses * flat_mask).sum() / flat_mask.sum()


def multitask_dry_run_report(model, heads, task, cfg, steps: int) -> dict:
    return {
        "claim_scope": "multitask_interface_smoke_not_convergence_or_topology_fidelity",
        "dry_run": True,
        "steps": int(steps),
        "nodes": int(task.input.shape[1]),
        "channels": int(task.input.shape[2]),
        "cell_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "auxiliary_parameters": sum(
            parameter.numel() for parameter in heads.parameters()
        ),
        "task_elements": {
            "reconstruction": int(task.reconstruction_mask[:steps].sum()),
            "forecast": int(task.forecast_mask[:steps].sum()),
            "aggregation": int(task.aggregation_mask[:steps].sum()),
            "event": (
                0 if task.event_mask is None else int(task.event_mask[:steps].sum())
            ),
        },
        "task_provenance": task.provenance,
        "config_fingerprint": config_fingerprint(cfg),
    }


__all__ = [
    "DEFAULT_TASK_WEIGHTS",
    "TemporalPretrainHeads",
    "masked_event_loss",
    "masked_mse",
    "multitask_dry_run_report",
    "prepare_multitask_config",
    "resolve_task_weights",
]
