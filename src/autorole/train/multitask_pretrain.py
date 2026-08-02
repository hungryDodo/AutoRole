"""BERT-like temporal pretraining smoke for the shared local AutoRole cell."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Mapping

import json
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from autorole.data.types import SensorGraphData
from autorole.graph.regimes import topology_sha256
from autorole.graph.topology import edge_index_to_topology
from autorole.models.cell import AutoRoleCell
from autorole.tasks.temporal_multitask import (
    build_temporal_multitask,
    neighbor_aggregation_targets,
)
from autorole.train.checkpoints import (
    config_fingerprint,
    processed_fingerprint,
    sha256_file,
    split_fingerprint,
)
from autorole.train.pretrain_parent import (
    build_pretrain_source_contract,
    build_training_view_evidence,
    pretrain_checkpoint_contract_fields,
    provenance_sha256,
    validate_pretrain_source_contract_integrity,
)
from autorole.train.routing import policy_topology_from_config, route_neighbor_messages
from autorole.train.replay_topology import ReplayTopologySpec, resolve_replay_topologies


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


def _prepared_config(cfg: dict, data: SensorGraphData) -> dict:
    output = deepcopy(cfg)
    output.setdefault("data", {})["num_nodes"] = len(data.node_ids)
    output.setdefault("model", {})["sensor_dim"] = int(data.x.shape[-1])
    output["model"]["task_dim"] = 2
    output["model"].setdefault("quantization", {})["mode"] = "float"
    output.setdefault("roles", {})["mode"] = "continuous"
    node_limit = max(len(data.node_ids) - 1, 1)
    output.setdefault("graph", {})["max_neighbors"] = min(
        int(output["graph"].get("max_neighbors", node_limit)), node_limit
    )
    output.setdefault("hardware", {})["max_mailbox_neighbors"] = min(
        int(output["hardware"].get("max_mailbox_neighbors", node_limit)), node_limit
    )
    return output


def _resolved_topology(data: SensorGraphData, cfg: dict):
    topology = policy_topology_from_config(data, cfg)
    graph = cfg.get("graph", {})
    if topology is not None:
        kind = str(graph.get("policy_topology"))
        seed = int(graph.get("policy_topology_seed", cfg.get("seed", 0)))
        return topology, f"seeded_virtual:{kind}:seed={seed}"
    if data.edge_index is None:
        return None, None
    slots = int(cfg["hardware"]["max_mailbox_neighbors"])
    topology = edge_index_to_topology(
        data.edge_index, len(data.node_ids), slots, data.edge_weight
    )
    return topology, str(data.metadata.get("graph_provenance", "dataset_edge_index"))


def _topology_schedule(
    data: SensorGraphData,
    cfg: dict,
    spec: ReplayTopologySpec | None,
    *,
    seed: int,
    epochs: int,
):
    if spec is None:
        topology, provenance = _resolved_topology(data, cfg)
        return [topology] * epochs, provenance, None
    physical, regime = resolve_replay_topologies(data, cfg, spec)
    if regime is None:
        selections = [physical] * epochs
        manifests = [
            {
                "epoch": epoch,
                "origin": "seeded_static",
                "family": spec.static_family,
                "graph_hash": topology_sha256(physical),
            }
            for epoch in range(epochs)
        ]
    else:
        sampled = [
            regime.sample(seed * 1_000_000 + epoch, split="train")
            for epoch in range(epochs)
        ]
        selections = [selection.topology for selection in sampled]
        manifests = [selection.manifest() for selection in sampled]
    schedule = {
        "schema": "autorole.pretrain-topology-schedule.v1",
        "split": "train",
        "unit": "whole_epoch_single_graph",
        "spec": spec.as_dict(),
        "epochs": manifests,
    }
    provenance = f"training_topology_schedule:{spec.mode}:seed={spec.topology_seed}"
    return selections, provenance, schedule


def _masked_mse(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    denominator = mask.sum()
    if float(denominator.detach().cpu()) == 0.0:
        return prediction.sum() * 0.0
    return ((prediction - target).square() * mask).sum() / denominator


def _masked_event_loss(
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


def _dry_run_report(model, heads, task, cfg, steps: int) -> dict:
    return {
        "claim_scope": "multitask_interface_smoke_not_convergence_or_topology_fidelity",
        "dry_run": True,
        "steps": int(steps),
        "nodes": int(task.input.shape[1]),
        "channels": int(task.input.shape[2]),
        "cell_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "auxiliary_parameters": sum(parameter.numel() for parameter in heads.parameters()),
        "task_elements": {
            "reconstruction": int(task.reconstruction_mask[:steps].sum()),
            "forecast": int(task.forecast_mask[:steps].sum()),
            "aggregation": int(task.aggregation_mask[:steps].sum()),
            "event": 0 if task.event_mask is None else int(task.event_mask[:steps].sum()),
        },
        "task_provenance": task.provenance,
        "config_fingerprint": config_fingerprint(cfg),
    }


def train_multitask_pretrain(
    data: SensorGraphData,
    cfg: dict,
    *,
    processed: str | Path,
    out_dir: str | Path,
    seed: int = 0,
    epochs: int = 1,
    max_steps: int | None = None,
    sequence_chunk: int = 16,
    mask_ratio: float = 0.15,
    mask_mode: str = "temporal_block",
    block_length: int = 4,
    forecast_horizon: int = 1,
    mask_channels: tuple[int, ...] | None = None,
    task_weights: Mapping[str, float] = DEFAULT_TASK_WEIGHTS,
    event_class_balance: bool = False,
    initial_checkpoint: str | Path | None = None,
    training_topology_spec: ReplayTopologySpec | None = None,
    source_contract: Mapping[str, object] | None = None,
    device: str = "cpu",
    dry_run: bool = False,
) -> dict:
    """Train a small local multi-task stage and persist an explicitly exploratory checkpoint."""

    if epochs <= 0 or sequence_chunk <= 0:
        raise ValueError("epochs and sequence chunk must be positive")
    torch.manual_seed(int(seed))
    cfg = _prepared_config(cfg, data)
    cfg["seed"] = int(seed)
    epoch_topologies, topology_provenance, topology_schedule = _topology_schedule(
        data,
        cfg,
        training_topology_spec,
        seed=seed,
        epochs=int(epochs),
    )
    topology = epoch_topologies[0]
    task = build_temporal_multitask(
        data,
        split="train",
        topology=topology,
        topology_provenance=topology_provenance,
        mask_ratio=mask_ratio,
        mask_mode=mask_mode,
        block_length=block_length,
        forecast_horizon=forecast_horizon,
        mask_channels=mask_channels,
        seed=seed,
    )
    steps = (
        len(task.source_indices)
        if max_steps is None
        else min(int(max_steps), len(task.source_indices))
    )
    if steps <= 1:
        raise ValueError("multi-task pretraining needs at least two train steps")
    data_id = processed_fingerprint(processed)
    if source_contract is None:
        source_contract = build_pretrain_source_contract(
            data,
            processed,
            split="train",
            source_indices=task.source_indices[:steps],
            view_kind="dataset_native",
            view_provenance={
                "node_construction": data.metadata.get(
                    "node_construction", "dataset_physical_nodes"
                ),
                "graph_provenance": data.metadata.get(
                    "graph_provenance", "dataset_or_absent"
                ),
            },
        )
    source_contract = validate_pretrain_source_contract_integrity(
        source_contract, data_fingerprint=data_id
    )
    if int(source_contract["source_indices_count"]) != steps:
        raise ValueError(
            "pretraining source contract must identify exactly the trained temporal steps"
        )
    actual_view = build_training_view_evidence(data, task.source_indices[:steps])
    if source_contract["training_view"] != actual_view:
        raise ValueError("pretraining training view data fingerprint differs from its source contract")
    expected_tasks = set(DEFAULT_TASK_WEIGHTS)
    if not isinstance(task_weights, Mapping) or set(task_weights).difference(expected_tasks):
        raise ValueError("task weights contain unsupported objectives")
    weights = {
        **DEFAULT_TASK_WEIGHTS,
        **{key: float(value) for key, value in task_weights.items()},
    }
    weight_values = np.asarray([weights[name] for name in sorted(expected_tasks)], dtype=float)
    if (
        not np.isfinite(weight_values).all()
        or np.any(weight_values < 0)
        or not np.any(weight_values > 0)
    ):
        raise ValueError("task weights must be finite, non-negative, and not all zero")
    model = AutoRoleCell(cfg).to(device)
    heads = TemporalPretrainHeads(
        int(cfg["model"]["hidden_dim"]), int(cfg["model"]["sensor_dim"])
    ).to(device)
    parent_evidence = None
    if initial_checkpoint is not None:
        parent_path = Path(initial_checkpoint)
        parent = torch.load(parent_path, map_location=device, weights_only=False)
        if parent.get("stage") not in {
            "student",
            "multitask_pretrain",
            "neighbor_recovery_finetune",
        }:
            raise ValueError("neighbor fine-tune parent has an unsupported stage")
        if parent.get("data_fingerprint") != data_id:
            raise ValueError("neighbor fine-tune parent uses different processed data")
        if parent.get("split_id") != source_contract["split_id"]:
            raise ValueError("neighbor fine-tune parent uses a different train split")
        if not isinstance(parent.get("model"), Mapping):
            raise ValueError("neighbor fine-tune parent is missing model state")
        model.load_state_dict(parent["model"], strict=True)
        parent_evidence = {
            "checkpoint": str(parent_path),
            "checkpoint_sha256": sha256_file(parent_path),
            "stage": str(parent["stage"]),
        }
    if dry_run:
        return {
            **_dry_run_report(model, heads, task, cfg, steps),
            "stage": (
                "multitask_pretrain"
                if parent_evidence is None
                else "neighbor_recovery_finetune"
            ),
            "initialization_parent": parent_evidence,
            "event_class_balance": bool(event_class_balance),
            "training_topology_schedule": topology_schedule,
            "training_topology_schedule_sha256": (
                None
                if topology_schedule is None
                else provenance_sha256(topology_schedule)
            ),
            "source_contract": {
                "contract_sha256": source_contract["contract_sha256"],
                "split_id": source_contract["split_id"],
                "view_kind": source_contract["view_kind"],
                "source_indices_count": source_contract["source_indices_count"],
            },
        }

    arrays = {
        "input": task.input[:steps],
        "input_mask": task.input_mask[:steps],
        "reconstruction_target": task.reconstruction_target[:steps],
        "reconstruction_mask": task.reconstruction_mask[:steps],
        "forecast_target": task.forecast_target[:steps],
        "forecast_mask": task.forecast_mask[:steps],
        "aggregation_target": task.aggregation_target[:steps],
        "aggregation_mask": task.aggregation_mask[:steps],
    }
    tensors = {
        name: torch.as_tensor(value, dtype=torch.float32, device=device)
        for name, value in arrays.items()
    }
    event_target = (
        None
        if task.event_target is None
        else torch.as_tensor(task.event_target[:steps], dtype=torch.long, device=device)
    )
    event_mask = (
        None
        if task.event_mask is None
        else torch.as_tensor(task.event_mask[:steps], dtype=torch.float32, device=device)
    )
    event_class_weights = None
    if event_class_balance and event_target is not None and event_mask is not None:
        selected = event_target[event_mask > 0]
        counts = torch.bincount(selected, minlength=2).to(dtype=torch.float32)
        if torch.any(counts == 0):
            raise ValueError("event class balancing requires both train classes")
        event_class_weights = counts.sum() / (2.0 * counts)
    optimizer = torch.optim.Adam(
        [*model.parameters(), *heads.parameters()],
        lr=float(cfg.get("training", {}).get("learning_rate", 1e-3)),
    )
    node_count = len(data.node_ids)
    hidden_dim = int(cfg["model"]["hidden_dim"])
    message_dim = int(cfg["model"]["message_dim"])
    slots = int(cfg["hardware"]["max_mailbox_neighbors"])
    meta_dim = int(cfg["model"].get("meta_dim", 4))
    reset_indices = set(int(index) for index in data.metadata.get("sequence_reset_indices", [0]))
    source = task.source_indices[:steps]
    history = []
    for epoch in range(int(epochs)):
        epoch_topology = epoch_topologies[epoch]
        if topology_schedule is not None:
            aggregation_target, aggregation_mask = neighbor_aggregation_targets(
                arrays["reconstruction_target"],
                np.asarray(data.mask[source], dtype=np.float32),
                epoch_topology,
            )
            tensors["aggregation_target"] = torch.as_tensor(
                aggregation_target, dtype=torch.float32, device=device
            )
            tensors["aggregation_mask"] = torch.as_tensor(
                aggregation_mask, dtype=torch.float32, device=device
            )
        hidden = torch.zeros(1, node_count, hidden_dim, device=device)
        messages = torch.zeros(1, node_count, slots, message_dim, device=device)
        metadata = torch.zeros(1, node_count, slots, meta_dim, device=device)
        totals = {name: 0.0 for name in (*DEFAULT_TASK_WEIGHTS, "loss")}
        chunks = 0
        for start in range(0, steps, sequence_chunk):
            stop = min(start + sequence_chunk, steps)
            hidden, messages, metadata = hidden.detach(), messages.detach(), metadata.detach()
            chunk_losses = {name: torch.zeros((), device=device) for name in DEFAULT_TASK_WEIGHTS}
            optimizer.zero_grad()
            for offset in range(start, stop):
                if offset and (
                    int(source[offset]) != int(source[offset - 1]) + 1
                    or int(source[offset]) in reset_indices
                ):
                    hidden = torch.zeros_like(hidden)
                    messages = torch.zeros_like(messages)
                    metadata = torch.zeros_like(metadata)
                hidden, _, outgoing, event_logits = model.forward_step(
                    tensors["input"][offset : offset + 1],
                    tensors["input_mask"][offset : offset + 1],
                    hidden,
                    messages,
                    metadata,
                )
                chunk_losses["reconstruction"] += _masked_mse(
                    heads.reconstruction(hidden),
                    tensors["reconstruction_target"][offset : offset + 1],
                    tensors["reconstruction_mask"][offset : offset + 1],
                )
                chunk_losses["forecast"] += _masked_mse(
                    heads.forecast(hidden),
                    tensors["forecast_target"][offset : offset + 1],
                    tensors["forecast_mask"][offset : offset + 1],
                )
                chunk_losses["aggregation"] += _masked_mse(
                    heads.aggregation(hidden),
                    tensors["aggregation_target"][offset : offset + 1],
                    tensors["aggregation_mask"][offset : offset + 1],
                )
                chunk_losses["event"] += _masked_event_loss(
                    event_logits,
                    None if event_target is None else event_target[offset : offset + 1],
                    None if event_mask is None else event_mask[offset : offset + 1],
                    event_class_weights,
                )
                messages, metadata = route_neighbor_messages(
                    outgoing, data, slots, meta_dim, epoch_topology
                )
            divisor = max(stop - start, 1)
            components = {name: value / divisor for name, value in chunk_losses.items()}
            loss = sum(weights[name] * components[name] for name in DEFAULT_TASK_WEIGHTS)
            loss.backward()
            optimizer.step()
            for name, value in components.items():
                totals[name] += float(value.detach().cpu())
            totals["loss"] += float(loss.detach().cpu())
            chunks += 1
        history.append(
            {"epoch": epoch, **{name: value / max(chunks, 1) for name, value in totals.items()}}
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage = (
        "multitask_pretrain"
        if parent_evidence is None
        else "neighbor_recovery_finetune"
    )
    checkpoint = out_dir / f"{stage}.pt"
    payload = {
        "stage": stage,
        "claim_scope": (
            "exploratory_pretraining_not_downstream_or_deployment_quality"
            if parent_evidence is None
            else "exploratory_neighbor_recovery_finetune_not_deployment_quality"
        ),
        "model": model.state_dict(),
        "auxiliary_heads": heads.state_dict(),
        "cfg": cfg,
        "seed": int(seed),
        "data_fingerprint": data_id,
        "split_id": source_contract["split_id"],
        "view_split_id": split_fingerprint(data.split.train),
        "task_provenance": task.provenance,
        "task_weights": weights,
        "event_class_weights": (
            None
            if event_class_weights is None
            else event_class_weights.detach().cpu().tolist()
        ),
        "initialization_parent": parent_evidence,
        "training_topology_schedule": topology_schedule,
        "training_topology_schedule_sha256": (
            None if topology_schedule is None else provenance_sha256(topology_schedule)
        ),
        "source_indices": list(source_contract["source_indices"]),
        "view_source_indices": source.tolist(),
        "history": history,
    }
    if parent_evidence is None:
        payload.update(
            pretrain_checkpoint_contract_fields(
                model_state=payload["model"],
                cfg=cfg,
                source_contract=source_contract,
                task_provenance=task.provenance,
                training_topology_schedule=topology_schedule,
            )
        )
    else:
        payload["checkpoint_schema"] = "autorole.neighbor-recovery-finetune.v1"
    torch.save(payload, checkpoint)
    report = {
        **_dry_run_report(model, heads, task, cfg, steps),
        "dry_run": False,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "stage": stage,
        "initialization_parent": parent_evidence,
        "training_topology_schedule": topology_schedule,
        "training_topology_schedule_sha256": payload[
            "training_topology_schedule_sha256"
        ],
        "event_class_weights": payload["event_class_weights"],
        "history": history,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


__all__ = ["DEFAULT_TASK_WEIGHTS", "TemporalPretrainHeads", "train_multitask_pretrain"]
