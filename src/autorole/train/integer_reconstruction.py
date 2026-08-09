"""Validation-only integer replay for deployable reconstruction checkpoints."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from autorole.data.types import SensorGraphData
from autorole.export.integer_reference import IntegerAutoRoleReference
from autorole.graph.regimes import topology_sha256
from autorole.graph.topology import edge_index_to_topology
from autorole.models.cell import AutoRoleCell
from autorole.models.quant import quantize_array_q7, round_half_away_from_zero
from autorole.tasks.temporal_multitask import build_temporal_multitask
from autorole.train.reconstruction_evaluation import _metrics
from autorole.train.routing import policy_topology_from_config, route_neighbor_messages


def _topology(data: SensorGraphData, cfg: dict):
    slots = int(cfg["hardware"]["max_mailbox_neighbors"])
    if data.edge_index is not None and np.asarray(data.edge_index).size:
        return edge_index_to_topology(
            data.edge_index, len(data.node_ids), slots, data.edge_weight
        ), str(data.metadata.get("graph_provenance", "dataset_edge_index"))
    return policy_topology_from_config(data, cfg), "config_policy_topology"


def _q8(values: torch.Tensor) -> np.ndarray:
    scaled = round_half_away_from_zero(values.detach().cpu().numpy() * 255.0)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _integer_slots(reference, states, topology):
    node_slots = [reference.empty_slots() for _ in states]
    if topology is None:
        return node_slots
    for destination, sources in enumerate(topology.neighbors):
        slot_index = 0
        for source in sources:
            if int(source) < 0:
                continue
            slot = node_slots[destination][slot_index]
            slot.valid = True
            slot.payload[:] = states[int(source)].outgoing
            slot_index += 1
    return node_slots


def _assert_exact(
    reference_states,
    hidden: torch.Tensor,
    role: torch.Tensor,
    outgoing: torch.Tensor,
    task_output: torch.Tensor,
    action: torch.Tensor,
    step: int,
    task_output_scale: float,
) -> None:
    expected = {
        "hidden": np.stack([state.hidden for state in reference_states]),
        "role": np.stack([state.role_latent for state in reference_states]),
        "message": np.stack([state.outgoing for state in reference_states]),
        "task": np.stack([state.task_logits for state in reference_states]),
        "action": np.stack([state.action.gates for state in reference_states]),
    }
    actual = {
        "hidden": quantize_array_q7(hidden[0].detach().cpu().numpy())[0],
        "role": quantize_array_q7(role[0].detach().cpu().numpy())[0],
        "message": quantize_array_q7(outgoing[0].detach().cpu().numpy())[0],
        "task": quantize_array_q7(
            task_output[0].detach().cpu().numpy() / float(task_output_scale)
        )[0],
        "action": _q8(action[0]),
    }
    for name in expected:
        if not np.array_equal(actual[name], expected[name]):
            delta = np.max(
                np.abs(actual[name].astype(np.int16) - expected[name].astype(np.int16))
            )
            raise RuntimeError(
                f"QAT/integer reconstruction diverged at step {step} for {name} by {int(delta)} LSB"
            )


def _trace_record(
    *,
    step: int,
    source_index: int,
    reset: bool,
    sensor_q7: np.ndarray,
    sensor_mask: np.ndarray,
    slots,
    state,
    previous_action: np.ndarray | None,
) -> dict:
    action = state.action.gates.astype(np.int16)
    switch_l1 = (
        0
        if reset or previous_action is None
        else int(np.abs(action - previous_action.astype(np.int16)).sum())
    )
    return {
        "step": int(step),
        "source_index": int(source_index),
        "sensor_q7": sensor_q7.astype(np.int8).astype(int).tolist(),
        "sensor_mask": sensor_mask.astype(np.uint8).astype(int).tolist(),
        "mailbox_slots": [
            {
                "valid": bool(slot.valid),
                "age": int(slot.age),
                "payload_q7": slot.payload.astype(np.int8).astype(int).tolist(),
            }
            for slot in slots
        ],
        "hidden_q7": state.hidden.astype(np.int8).astype(int).tolist(),
        "role_latent_q7": state.role_latent.astype(np.int8).astype(int).tolist(),
        "action_q8": state.action.gates.astype(np.uint8).astype(int).tolist(),
        "outgoing_q7": state.outgoing.astype(np.int8).astype(int).tolist(),
        "task_q7": state.task_logits.astype(np.int8).astype(int).tolist(),
        "legacy_argmax_role": int(state.role),
        "message_head_credit_q8": int(state.message_head_credit_q8),
        "task_head_credit_q8": int(state.task_head_credit_q8),
        "message_head_active": bool(state.message_head_active),
        "task_head_active": bool(state.task_head_active),
        "role_update_event": True,
        "role_switch_l1_q8": switch_l1,
        "state_reset_event": bool(reset),
        "message_head_execute_event": bool(state.message_head_active),
        "task_head_execute_event": bool(state.task_head_active),
        "mailbox_valid_count": sum(bool(slot.valid) for slot in slots),
    }


@torch.no_grad()
def _evaluate_path(
    data: SensorGraphData,
    cfg: dict,
    model: AutoRoleCell,
    reference: IntegerAutoRoleReference,
    task,
    topology,
    *,
    steps: int,
    use_messages: bool,
    device: torch.device,
    trace_node: int | None = None,
) -> dict:
    node_count = len(data.node_ids)
    slots = int(cfg["hardware"]["max_mailbox_neighbors"])
    meta_dim = int(cfg["model"].get("meta_dim", 4))
    hidden = torch.zeros(1, node_count, reference.hidden_dim, device=device)
    messages = torch.zeros(
        1, node_count, slots, reference.message_dim, device=device
    )
    metadata = torch.zeros(1, node_count, slots, meta_dim, device=device)
    states = [reference.initial_state() for _ in range(node_count)]
    integer_slots = [reference.empty_slots() for _ in range(node_count)]
    source = np.asarray(task.source_indices[:steps], dtype=np.int64)
    reset_indices = set(
        int(value) for value in data.metadata.get("sequence_reset_indices", [0])
    )
    predictions = []
    targets = []
    selected = np.asarray(task.reconstruction_mask[:steps] > 0)
    inputs = np.asarray(task.input[:steps], dtype=np.float32)
    input_mask = np.asarray(task.input_mask[:steps] > 0)
    expected = np.asarray(task.reconstruction_target[:steps], dtype=np.float32)
    trajectory_records = []
    previous_trace_action = None
    model.reset_head_execution_schedule()
    reference.reset_head_execution_counters()
    reference.reset_numeric_profile()
    for offset in range(steps):
        reset = offset == 0 or (
            offset > 0
            and (
            int(source[offset]) != int(source[offset - 1]) + 1
            or int(source[offset]) in reset_indices
            )
        )
        if offset and reset:
            hidden.zero_()
            messages.zero_()
            metadata.zero_()
            states = [reference.initial_state() for _ in range(node_count)]
            integer_slots = [reference.empty_slots() for _ in range(node_count)]
            model.reset_head_execution_schedule()
            previous_trace_action = None
        sensor_q7 = quantize_array_q7(inputs[offset])[0]
        trace_slots = None
        if trace_node is not None:
            trace_slots = integer_slots[trace_node]
        states = [
            reference.step(
                states[node],
                sensor_q7[node],
                input_mask[offset, node].astype(np.uint8),
                integer_slots[node],
            )
            for node in range(node_count)
        ]
        sensor = torch.as_tensor(
            sensor_q7.astype(np.float32) / 128.0, device=device
        ).unsqueeze(0)
        mask = torch.as_tensor(
            input_mask[offset].astype(np.float32), device=device
        ).unsqueeze(0)
        hidden, role, outgoing, task_output = model.forward_step(
            sensor, mask, hidden, messages, metadata
        )
        _assert_exact(
            states,
            hidden,
            role,
            outgoing,
            task_output,
            model.decode_role(role).gates,
            offset,
            reference.task_output_scale,
        )
        if trace_node is not None:
            trace_state = states[trace_node]
            trajectory_records.append(
                _trace_record(
                    step=offset,
                    source_index=int(source[offset]),
                    reset=reset,
                    sensor_q7=sensor_q7[trace_node],
                    sensor_mask=input_mask[offset, trace_node],
                    slots=trace_slots,
                    state=trace_state,
                    previous_action=previous_trace_action,
                )
            )
            previous_trace_action = trace_state.action.gates.copy()
        active = selected[offset]
        if np.any(active):
            integer_task = (
                np.stack([state.task_logits for state in states])
                * reference.task_output_scale
                / 128.0
            )
            predictions.append(integer_task[active])
            targets.append(expected[offset][active])
        if use_messages:
            integer_slots = _integer_slots(reference, states, topology)
            messages, metadata = route_neighbor_messages(
                outgoing, data, slots, meta_dim, topology
            )
        else:
            integer_slots = [reference.empty_slots() for _ in range(node_count)]
            messages.zero_()
            metadata.zero_()
    if not predictions:
        raise ValueError("integer reconstruction replay selected no masked targets")
    prediction = np.concatenate(predictions)
    target = np.concatenate(targets)
    result = {
        "messages": "enabled" if use_messages else "forced_local_only",
        "samples": int(len(target)),
        "metrics": _metrics(prediction, target),
        "qat_integer_max_lsb": 0,
        "head_execution": reference.head_execution_counters(),
        "numeric_profile": reference.numeric_profile(),
    }
    if trace_node is not None:
        result["trajectory_records"] = trajectory_records
    return result


def evaluate_integer_masked_reconstruction(
    data: SensorGraphData,
    checkpoint: Mapping,
    header: str,
    *,
    checkpoint_sha256: str,
    processed_fingerprint: str,
    max_steps: int = 256,
    mask_ratio: float = 0.25,
    block_length: int = 8,
    mask_channels: tuple[int, ...] | None = None,
    seed: int = 100_023,
    device: str = "cpu",
    trajectory_node: int | None = None,
) -> dict:
    """Replay paired validation paths through QAT and exact integer implementations."""

    cfg = checkpoint.get("cfg")
    if (
        checkpoint.get("stage") not in {"multitask_qat", "multitask_ptq"}
        or checkpoint.get("deployable_reconstruction_head") is not True
        or not isinstance(cfg, dict)
        or cfg.get("model", {}).get("quantization", {}).get("mode") != "qat_q7"
    ):
        raise ValueError("integer reconstruction requires a deployable Q7 checkpoint")
    torch_device = torch.device(device)
    model = AutoRoleCell(cfg).to(torch_device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    slots = int(cfg["hardware"]["max_mailbox_neighbors"])
    reference = IntegerAutoRoleReference.from_header(header, max_neighbors=slots)
    if trajectory_node is not None:
        if not 0 <= int(trajectory_node) < len(data.node_ids):
            raise ValueError("continuous-role trajectory node is out of range")
        if not reference.continuous_role_message:
            raise ValueError("trajectory export requires a continuous-role Q7 checkpoint")
    expected_stage = str(checkpoint.get("stage"))
    expected_data = str(checkpoint.get("data_fingerprint"))
    for value, name in (
        (checkpoint_sha256, "checkpoint SHA-256"),
        (processed_fingerprint, "processed fingerprint"),
    ):
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value.lower())
        ):
            raise ValueError(f"integer reconstruction has invalid {name}")
    if (
        reference.export_has_trained_checkpoint is not True
        or reference.export_qat_q7 is not True
        or reference.export_checkpoint_sha256 != checkpoint_sha256
        or reference.export_checkpoint_stage != expected_stage
        or reference.export_data_fingerprint != processed_fingerprint
        or expected_data != processed_fingerprint
    ):
        raise ValueError("integer header provenance differs from checkpoint/data evidence")
    if (
        reference.sensor_dim != int(cfg["model"]["sensor_dim"])
        or reference.task_dim != int(cfg["model"]["task_dim"])
        or reference.task_output_scale_log2 != model.task_output_scale_log2
    ):
        raise ValueError("integer header dimensions differ from the Q7 checkpoint")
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
    steps = min(int(max_steps), len(task.source_indices))
    if steps <= 1:
        raise ValueError("integer reconstruction requires at least two validation steps")
    full = _evaluate_path(
        data, cfg, model, reference, task, topology,
        steps=steps, use_messages=True, device=torch_device,
        trace_node=trajectory_node,
    )
    local = _evaluate_path(
        data, cfg, model, reference, task, topology,
        steps=steps, use_messages=False, device=torch_device,
    )
    local_rmse = float(local["metrics"]["rmse"])
    reduction = (
        (local_rmse - float(full["metrics"]["rmse"])) / local_rmse
        if local_rmse > 0.0
        else 0.0
    )
    result = {
        "schema": "autorole.integer-reconstruction-evaluation.v1",
        "quantization_contract": reference.quantization_contract,
        "export_checkpoint_sha256": reference.export_checkpoint_sha256,
        "export_checkpoint_stage": reference.export_checkpoint_stage,
        "export_data_fingerprint": reference.export_data_fingerprint,
        "task_output_scale_log2": reference.task_output_scale_log2,
        "task_output_storage_scale": reference.task_output_scale / 128.0,
        "split": "val",
        "held_out_test_consulted": False,
        "steps": steps,
        "seed": int(seed),
        "mask_ratio": float(mask_ratio),
        "block_length": int(block_length),
        "mask_channels": list(task.provenance["mask_channels"]),
        "topology_provenance": provenance,
        "topology_sha256": topology_sha256(topology),
        "full_messages": full,
        "local_only": local,
        "message_vs_local_rmse_reduction": float(reduction),
        "qat_integer_exact": True,
    }
    if trajectory_node is not None:
        result["trajectory"] = {
            "node_index": int(trajectory_node),
            "node_id": str(data.node_ids[trajectory_node]),
            "records": full.pop("trajectory_records"),
        }
    return result


__all__ = ["evaluate_integer_masked_reconstruction"]
