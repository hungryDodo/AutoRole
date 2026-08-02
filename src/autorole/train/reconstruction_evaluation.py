"""Validation-only paired message ablation for masked reconstruction checkpoints."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from autorole.data.types import SensorGraphData
from autorole.graph.regimes import topology_sha256
from autorole.graph.topology import edge_index_to_topology
from autorole.hardware.capacity_estimates import quantization_contract
from autorole.models.cell import AutoRoleCell
from autorole.tasks.temporal_multitask import build_temporal_multitask
from autorole.train.multitask_pretrain import TemporalPretrainHeads
from autorole.train.routing import policy_topology_from_config, route_neighbor_messages


def _update_range_profile(profile: dict, name: str, values) -> None:
    array = np.asarray(
        values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values,
        dtype=np.float64,
    )
    if not array.size:
        return
    low, high = -1.0, 127.0 / 128.0
    row = profile.setdefault(
        name,
        {
            "elements": 0,
            "outside_q7": 0,
            "at_or_outside_q7_boundary": 0,
            "min": float("inf"),
            "max": float("-inf"),
        },
    )
    row["elements"] += int(array.size)
    row["outside_q7"] += int(np.count_nonzero((array < low) | (array > high)))
    row["at_or_outside_q7_boundary"] += int(
        np.count_nonzero((array <= low) | (array >= high))
    )
    row["min"] = min(row["min"], float(np.min(array)))
    row["max"] = max(row["max"], float(np.max(array)))


def _finalize_range_profile(profile: dict) -> dict:
    output = {}
    for name, raw in sorted(profile.items()):
        row = dict(raw)
        row["outside_q7_fraction"] = row["outside_q7"] / row["elements"]
        row["at_or_outside_q7_boundary_fraction"] = (
            row["at_or_outside_q7_boundary"] / row["elements"]
        )
        output[name] = row
    return {
        "q7_representable_range": [-1.0, 127.0 / 128.0],
        "tensors": output,
    }


def _topology(data: SensorGraphData, cfg: dict):
    slots = int(cfg["hardware"]["max_mailbox_neighbors"])
    if data.edge_index is not None and np.asarray(data.edge_index).size:
        return edge_index_to_topology(
            data.edge_index,
            len(data.node_ids),
            slots,
            data.edge_weight,
        ), str(data.metadata.get("graph_provenance", "dataset_edge_index"))
    return policy_topology_from_config(data, cfg), "config_policy_topology"


def _metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    residual = np.asarray(prediction, dtype=np.float64) - np.asarray(
        target, dtype=np.float64
    )
    mse = float(np.mean(np.square(residual)))
    variance = float(np.var(target))
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1.0 - mse / variance) if variance > 0.0 else 0.0,
    }


@torch.no_grad()
def _evaluate_path(
    model: AutoRoleCell,
    heads: TemporalPretrainHeads,
    task,
    data: SensorGraphData,
    cfg: dict,
    topology,
    *,
    steps: int,
    device: torch.device,
    use_messages: bool,
    deployable_head: bool,
) -> dict:
    node_count = len(data.node_ids)
    hidden_dim = int(cfg["model"]["hidden_dim"])
    message_dim = int(cfg["model"]["message_dim"])
    slots = int(cfg["hardware"]["max_mailbox_neighbors"])
    meta_dim = int(cfg["model"].get("meta_dim", 4))
    hidden = torch.zeros(1, node_count, hidden_dim, device=device)
    messages = torch.zeros(1, node_count, slots, message_dim, device=device)
    metadata = torch.zeros(1, node_count, slots, meta_dim, device=device)
    values = torch.as_tensor(task.input[:steps], dtype=torch.float32, device=device)
    masks = torch.as_tensor(task.input_mask[:steps], dtype=torch.float32, device=device)
    targets = np.asarray(task.reconstruction_target[:steps], dtype=np.float32)
    selected = np.asarray(task.reconstruction_mask[:steps] > 0)
    source = np.asarray(task.source_indices[:steps], dtype=np.int64)
    reset_indices = set(int(value) for value in data.metadata.get("sequence_reset_indices", [0]))
    predictions = []
    expected = []
    nodes = []
    range_profile = {}
    model.reset_head_execution_schedule()
    for offset in range(steps):
        if offset and (
            int(source[offset]) != int(source[offset - 1]) + 1
            or int(source[offset]) in reset_indices
        ):
            hidden.zero_()
            messages.zero_()
            metadata.zero_()
            model.reset_head_execution_schedule()
        hidden, role, outgoing, task_output = model.forward_step(
            values[offset : offset + 1],
            masks[offset : offset + 1],
            hidden,
            messages,
            metadata,
        )
        reconstruction = (
            task_output if deployable_head else heads.reconstruction(hidden)
        )[0].cpu().numpy()
        _update_range_profile(range_profile, "sensor_input", values[offset])
        _update_range_profile(range_profile, "hidden", hidden)
        _update_range_profile(range_profile, "role_latent", role)
        _update_range_profile(range_profile, "outgoing_message", outgoing)
        task_storage = task_output / model.task_output_scale
        _update_range_profile(range_profile, "task_output_storage", task_storage)
        active = selected[offset]
        if np.any(active):
            _update_range_profile(
                range_profile,
                (
                    "masked_task_output_storage"
                    if deployable_head
                    else "masked_auxiliary_reconstruction"
                ),
                (
                    reconstruction[active] / model.task_output_scale
                    if deployable_head
                    else reconstruction[active]
                ),
            )
            row_nodes, _ = np.nonzero(active)
            predictions.append(reconstruction[active])
            expected.append(targets[offset][active])
            nodes.append(row_nodes)
        if use_messages:
            messages, metadata = route_neighbor_messages(
                outgoing, data, slots, meta_dim, topology
            )
        else:
            messages.zero_()
            metadata.zero_()
    if not predictions:
        raise ValueError("reconstruction evaluation selected no masked targets")
    prediction = np.concatenate(predictions)
    target = np.concatenate(expected)
    node_ids = np.concatenate(nodes)
    per_node = []
    for node in sorted(set(node_ids.tolist())):
        mask = node_ids == node
        per_node.append(
            {
                "node": int(node),
                "node_id": str(data.node_ids[node]),
                "samples": int(mask.sum()),
                **_metrics(prediction[mask], target[mask]),
            }
        )
    return {
        "messages": "enabled" if use_messages else "forced_local_only",
        "samples": int(len(target)),
        "metrics": _metrics(prediction, target),
        "nodes": per_node,
        "numeric_range_profile": _finalize_range_profile(range_profile),
    }


def evaluate_masked_reconstruction(
    data: SensorGraphData,
    checkpoint: Mapping,
    *,
    max_steps: int | None = None,
    mask_ratio: float = 0.25,
    block_length: int = 8,
    mask_channels: tuple[int, ...] | None = None,
    seed: int = 100_023,
    device: str = "cpu",
) -> dict:
    """Compare message-enabled and local-only paths on validation only."""

    if checkpoint.get("stage") not in {
        "multitask_pretrain",
        "neighbor_recovery_finetune",
        "multitask_qat",
        "multitask_ptq",
    }:
        raise ValueError("reconstruction evaluation requires a multi-task checkpoint")
    cfg = checkpoint.get("cfg")
    state = checkpoint.get("model")
    auxiliary = checkpoint.get("auxiliary_heads")
    if not isinstance(cfg, dict) or not isinstance(state, Mapping):
        raise ValueError("reconstruction checkpoint is missing cfg/model")
    if not isinstance(auxiliary, Mapping):
        raise ValueError("reconstruction checkpoint is missing auxiliary heads")
    torch_device = torch.device(device)
    model = AutoRoleCell(cfg).to(torch_device)
    model.load_state_dict(state, strict=True)
    heads = TemporalPretrainHeads(
        int(cfg["model"]["hidden_dim"]), int(cfg["model"]["sensor_dim"])
    ).to(torch_device)
    heads.load_state_dict(auxiliary, strict=True)
    model.eval()
    heads.eval()
    topology, provenance = _topology(data, cfg)
    task = build_temporal_multitask(
        data,
        split="val",
        topology=topology,
        topology_provenance=provenance,
        mask_ratio=mask_ratio,
        mask_mode="node_block",
        block_length=block_length,
        forecast_horizon=1,
        mask_channels=mask_channels,
        seed=seed,
    )
    steps = len(task.source_indices) if max_steps is None else min(
        int(max_steps), len(task.source_indices)
    )
    if steps <= 1:
        raise ValueError("reconstruction evaluation requires at least two steps")
    deployable_head = bool(checkpoint.get("deployable_reconstruction_head", False))
    if deployable_head and int(cfg["model"]["task_dim"]) != int(
        cfg["model"]["sensor_dim"]
    ):
        raise ValueError("deployable reconstruction task head has incompatible dimensions")
    full = _evaluate_path(
        model,
        heads,
        task,
        data,
        cfg,
        topology,
        steps=steps,
        device=torch_device,
        use_messages=True,
        deployable_head=deployable_head,
    )
    local = _evaluate_path(
        model,
        heads,
        task,
        data,
        cfg,
        topology,
        steps=steps,
        device=torch_device,
        use_messages=False,
        deployable_head=deployable_head,
    )
    if full["samples"] != local["samples"]:
        raise RuntimeError("message ablations evaluated different target counts")
    local_rmse = float(local["metrics"]["rmse"])
    reduction = (
        (local_rmse - float(full["metrics"]["rmse"])) / local_rmse
        if local_rmse > 0.0
        else 0.0
    )
    return {
        "schema": "autorole.masked-reconstruction-evaluation.v1",
        "quantization_contract": quantization_contract(cfg),
        "task_output_scale_log2": model.task_output_scale_log2,
        "task_output_storage_scale": model.task_output_scale / 128.0,
        "split": "val",
        "held_out_test_consulted": False,
        "steps": int(steps),
        "seed": int(seed),
        "mask_ratio": float(mask_ratio),
        "mask_mode": "node_block",
        "block_length": int(block_length),
        "mask_channels": list(task.provenance["mask_channels"]),
        "topology_provenance": provenance,
        "topology_sha256": topology_sha256(topology),
        "reconstruction_decoder": (
            "model.task_head" if deployable_head else "host_auxiliary_head"
        ),
        "full_messages": full,
        "local_only": local,
        "message_vs_local_rmse_reduction": float(reduction),
        "message_path_improves": full["metrics"]["rmse"] < local_rmse,
    }


__all__ = ["evaluate_masked_reconstruction"]
