from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict

import csv
import json
import numpy as np
import subprocess
import torch
import torch.nn.functional as F

from autorole.data.types import load_sensor_graph
from autorole.experiment.manifest import write_run_manifest
from autorole.models.cell import AutoRoleCell
from autorole.models.sensor_quantization import build_affine_q7_sensor_contract
from autorole.models.teacher import CentralizedTeacher
from autorole.tasks.event_injection import inject_event_on_background
from autorole.tasks.masked_reconstruction import make_masked_reconstruction
from autorole.train.checkpoints import (
    chain_fingerprint,
    config_fingerprint,
    load_parent_checkpoint,
    processed_fingerprint,
    save_stage_checkpoint,
    sha256_file,
    split_fingerprint,
)
from autorole.train.checkpoint_selection import ValidationStateSelector
from autorole.train.evaluation import EVALUATION_PROTOCOL, evaluate_model_splits
from autorole.train.losses import (
    conditional_expected_task_loss,
    continuous_action_budget_loss,
    distill_loss,
    event_loss,
)
from autorole.train.precision import resolve_training_precision
from autorole.train.pretrain_parent import initialize_student_from_pretrain_parent
from autorole.train.routing import policy_topology_from_config, route_neighbor_messages
from autorole.train.sampling import training_indices


STAGES = ("teacher", "student", "autorole", "qat")
_route_neighbor_messages = route_neighbor_messages


def _write_metrics(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[3]
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
    except Exception:
        return "unknown"


def stage_config_for_data(cfg: Dict, data, task: str, stage: str) -> Dict:
    """Resolve the exact stage configuration saved in a training checkpoint."""

    output = deepcopy(cfg)
    output.setdefault("data", {})["num_nodes"] = len(data.node_ids)
    output.setdefault("model", {})["sensor_dim"] = int(data.x.shape[-1])
    output["model"]["task_dim"] = (
        int(data.x.shape[-1]) if task == "masked_field_reconstruction" else 2
    )
    # The actor stages share one state-dict contract. Student pretraining exposes
    # the continuous latent but does not apply role-budget/runtime objectives yet.
    if stage in {"student", "autorole", "qat"}:
        output.setdefault("roles", {})["mode"] = "continuous"
    quantization = output["model"].setdefault("quantization", {})
    if stage == "qat":
        quantization["enabled"] = True
        quantization["mode"] = "qat_q7"
        quantization["int_bits"] = 8
        quantization["sensor_input"] = build_affine_q7_sensor_contract(data)
    else:
        quantization["enabled"] = False
        quantization["mode"] = "float"
        quantization.pop("sensor_input", None)
        if output["model"].get("conditional_head_execution", {}).get("mode") == (
            "scheduled_duty_cycle"
        ):
            output["model"]["conditional_head_execution"]["mode"] = "disabled"
    return output


def make_task_arrays(data, cfg: Dict, task: str):
    if task == "masked_field_reconstruction":
        sample = make_masked_reconstruction(
            data,
            mask_ratio=float(cfg.get("experiment", {}).get("mask_ratio", 0.2)),
            seed=int(cfg.get("seed", 0)),
        )
        return (
            sample["input"],
            sample["input_mask"],
            sample["target"],
            sample["target_mask"],
            "regression",
        )
    if task == "event_on_real_background" and "event" not in data.labels:
        data = inject_event_on_background(
            data,
            sigma=float(cfg.get("experiment", {}).get("event_sigma", 3.0)),
            amplitude=float(cfg.get("experiment", {}).get("event_amplitude", 2.0)),
            seed=int(cfg.get("seed", 0)),
        )
    if "event" not in data.labels:
        values = data.x[..., -1]
        labels = (values > values.mean()).astype("int64")
    else:
        labels = data.labels["event"].astype("int64")
    return data.x, data.mask, labels, None, "classification"


def _task_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    target_mask: torch.Tensor | None,
    mode: str,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if mode == "classification":
        return event_loss(prediction, target, class_weights)
    assert target_mask is not None
    denominator = target_mask.sum().clamp_min(1.0)
    return (((prediction - target) ** 2) * target_mask).sum() / denominator


def _distillation_loss(
    student: torch.Tensor, teacher: torch.Tensor, mode: str
) -> torch.Tensor:
    if mode == "classification":
        return distill_loss(student, teacher)
    return F.mse_loss(student, teacher)


def _model_signature(cfg: dict) -> tuple[int, int, int]:
    return (
        int(cfg["data"]["num_nodes"]),
        int(cfg["model"]["sensor_dim"]),
        int(cfg["model"]["task_dim"]),
    )


def train_official_stage(
    stage: str,
    cfg: Dict,
    processed: str,
    out: str,
    *,
    task: str,
    method: str,
    seed: int,
    epochs: int,
    max_steps: int | None,
    device: str,
    run_kind: str = "exploratory",
    paper_eligible: bool = False,
    teacher_checkpoint: str | None = None,
    init_checkpoint: str | None = None,
    pretrain_checkpoint: str | None = None,
    pretrain_checkpoint_sha256: str | None = None,
    checkpoint_selection: str = "final",
) -> list[dict]:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    if int(epochs) <= 0:
        raise ValueError("epochs must be positive")
    pretrain_requested = pretrain_checkpoint is not None or pretrain_checkpoint_sha256 is not None
    if (pretrain_checkpoint is None) != (pretrain_checkpoint_sha256 is None):
        raise ValueError("pretraining initialization requires both checkpoint path and SHA-256")
    if pretrain_requested and stage != "student":
        raise ValueError(
            "multitask pretraining initialization is allowed only for the student stage"
        )
    torch.manual_seed(int(seed))
    data = load_sensor_graph(processed)
    if paper_eligible and data.metadata.get("split_paper_eligible") is False:
        raise ValueError(
            "processed split is exploratory; complete the declared multi-fold protocol "
            "before marking a run paper-eligible"
        )
    cfg = stage_config_for_data(cfg, data, task, stage)
    cfg["seed"] = int(seed)
    data_id = processed_fingerprint(processed)
    split_id = split_fingerprint(data.split.train)
    chain_id = chain_fingerprint(cfg, task=task, seed=seed)
    x_np, mask_np, target_np, target_mask_np, mode = make_task_arrays(data, cfg, task)
    training_cfg = cfg.get("training", {})
    sequence_chunk = int(training_cfg.get("sequence_chunk", 16))
    train_indices = training_indices(
        data,
        max_steps,
        target_np if mode == "classification" else None,
        sequence_chunk,
        float(training_cfg.get("min_positive_chunk_fraction", 0.25)),
    )
    selected = train_indices.numpy()
    batch_size = int(training_cfg.get("batch_size", 8))
    learning_rate = float(
        training_cfg.get("stage_learning_rates", {}).get(
            stage, training_cfg.get("learning_rate", 1e-3)
        )
    )
    raw_max_grad_norm = training_cfg.get("max_grad_norm")
    max_grad_norm = (
        None if raw_max_grad_norm is None else float(raw_max_grad_norm)
    )
    if max_grad_norm is not None and (
        not np.isfinite(max_grad_norm) or max_grad_norm <= 0.0
    ):
        raise ValueError("training.max_grad_norm must be finite and positive")
    precision = resolve_training_precision(cfg, device)
    scaler = precision.scaler()

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = torch.tensor(x_np[selected], dtype=torch.float32, device=device)
    mask = torch.tensor(mask_np[selected], dtype=torch.float32, device=device)
    if mode == "classification":
        target = torch.tensor(target_np[selected], dtype=torch.long, device=device)
        target_mask = None
        counts = torch.bincount(target.reshape(-1), minlength=2).to(torch.float32)
        if bool((counts == 0).any()):
            raise ValueError("classification train split must contain both classes")
        class_weights = counts.sum() / (2.0 * counts)
    else:
        target = torch.tensor(target_np[selected], dtype=torch.float32, device=device)
        target_mask = torch.tensor(target_mask_np[selected], dtype=torch.float32, device=device)
        class_weights = None
    step_count = int(x.shape[0])

    parent_path: Path | None = None
    parent_sha256: str | None = None
    teacher: CentralizedTeacher | None = None
    initialization_parent: dict | None = None
    rows: list[dict] = []
    if stage == "teacher":
        model: torch.nn.Module = CentralizedTeacher(cfg).to(device)
        checkpoint_name = "teacher.pt"
    elif stage == "student":
        parent, parent_sha256, parent_path = load_parent_checkpoint(
            teacher_checkpoint,
            expected_stage="teacher",
            data_fingerprint=data_id,
            split_id=split_id,
            chain_id=chain_id,
            device=device,
        )
        if _model_signature(parent["cfg"]) != _model_signature(cfg):
            raise ValueError("teacher checkpoint model/data signature is incompatible")
        teacher = CentralizedTeacher(parent["cfg"]).to(device)
        teacher.load_state_dict(parent["model"], strict=True)
        teacher.eval()
        teacher.requires_grad_(False)
        model = AutoRoleCell(cfg).to(device)
        if pretrain_checkpoint is not None and pretrain_checkpoint_sha256 is not None:
            initialization_parent = initialize_student_from_pretrain_parent(
                model,
                cfg,
                pretrain_checkpoint,
                expected_sha256=pretrain_checkpoint_sha256,
                data_fingerprint=data_id,
                split_id=split_id,
                train_indices=data.split.train,
                seed=seed,
                device=device,
            )
        checkpoint_name = "student.pt"
    else:
        expected_parent = "student" if stage == "autorole" else "autorole"
        parent, parent_sha256, parent_path = load_parent_checkpoint(
            init_checkpoint,
            expected_stage=expected_parent,
            data_fingerprint=data_id,
            split_id=split_id,
            chain_id=chain_id,
            device=device,
        )
        if _model_signature(parent["cfg"]) != _model_signature(cfg):
            raise ValueError("actor parent checkpoint model/data signature is incompatible")
        model = AutoRoleCell(cfg).to(device)
        model.load_state_dict(parent["model"], strict=True)
        checkpoint_name = "autorole.pt" if stage == "autorole" else "qat.pt"

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    selector = ValidationStateSelector.create(checkpoint_selection, mode)
    evaluation_limit = None
    if run_kind != "official":
        evaluation_limit = int(
            cfg.get("evaluation", {}).get("max_steps_per_split", 512)
        )
    evaluation_class_weights = (
        None if class_weights is None else class_weights.detach().cpu().numpy()
    )

    def observe_validation(epoch: int) -> None:
        if not selector.enabled:
            return
        validation = evaluate_model_splits(
            model,
            stage=stage,
            data=data,
            cfg=cfg,
            x=x_np,
            mask=mask_np,
            target=target_np,
            target_mask=target_mask_np,
            mode=mode,
            device=device,
            class_weights=evaluation_class_weights,
            max_steps_per_split=evaluation_limit,
            split_names=("val",),
        )["val"]
        value = float(validation[selector.metric])
        rows[-1][f"selection_val_{selector.metric}"] = value
        rows[-1]["selection_best"] = selector.consider(model, epoch, value)

    if stage == "teacher":
        for epoch in range(int(epochs)):
            task_total = 0.0
            batches = 0
            for start in range(0, step_count, batch_size):
                end = min(start + batch_size, step_count)
                with precision.autocast():
                    prediction = model(x[start:end])
                    loss = _task_loss(
                        prediction,
                        target[start:end],
                        None if target_mask is None else target_mask[start:end],
                        mode,
                        class_weights,
                    )
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                if max_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                task_total += float(loss.detach().cpu())
                batches += 1
            rows.append(
                {
                    "epoch": epoch,
                    "loss": task_total / max(batches, 1),
                    "task_loss": task_total / max(batches, 1),
                    "distill_loss": 0.0,
                    "role_loss": 0.0,
                    "steps": step_count,
                }
            )
            observe_validation(epoch)
    else:
        node_count = len(data.node_ids)
        slots = int(
            cfg.get("hardware", {}).get(
                "max_mailbox_neighbors", cfg.get("graph", {}).get("max_neighbors", 4)
            )
        )
        hidden_dim = int(cfg["model"]["hidden_dim"])
        meta_dim = int(cfg["model"].get("meta_dim", 4))
        distill_weight = float(
            cfg.get("training", {}).get("loss_weights", {}).get("distill", 0.5)
        )
        role_weight = float(
            cfg.get("training", {}).get("loss_weights", {}).get("role_budget", 0.05)
        )
        sequence_resets = {
            int(index)
            for index in data.metadata.get("sequence_reset_indices", [0])
        }
        policy_topology = policy_topology_from_config(data, cfg)
        conditional_heads = model.conditional_head_execution.enabled
        abstain_penalty = float(
            cfg.get("environment", {}).get("task_abstain_penalty", 1.0)
        )
        for epoch in range(int(epochs)):
            hidden = torch.zeros(1, node_count, hidden_dim, device=device)
            messages = torch.zeros(
                1, node_count, slots, int(cfg["model"]["message_dim"]), device=device
            )
            metadata = torch.zeros(1, node_count, slots, meta_dim, device=device)
            totals = {"task": 0.0, "distill": 0.0, "role": 0.0, "loss": 0.0}
            chunks = 0
            for start in range(0, step_count, sequence_chunk):
                end = min(start + sequence_chunk, step_count)
                hidden = hidden.detach()
                messages = messages.detach()
                optimizer.zero_grad()
                with precision.autocast():
                    task_sum = torch.zeros((), device=device)
                    distill_sum = torch.zeros((), device=device)
                    role_sum = torch.zeros((), device=device)
                    for time_index in range(start, end):
                        if time_index and (
                            selected[time_index] != selected[time_index - 1] + 1
                            or int(selected[time_index]) in sequence_resets
                        ):
                            hidden = torch.zeros_like(hidden)
                            messages = torch.zeros_like(messages)
                            metadata = torch.zeros_like(metadata)
                        hidden, role_signal, outgoing, prediction = model.forward_step(
                            x[time_index : time_index + 1],
                            mask[time_index : time_index + 1],
                            hidden,
                            messages,
                            metadata,
                        )
                        role_action = model.decode_role(role_signal)
                        if conditional_heads:
                            task_sum = task_sum + conditional_expected_task_loss(
                                prediction,
                                target[time_index : time_index + 1],
                                role_action.task,
                                mode=mode,
                                abstain_penalty=abstain_penalty,
                                target_mask=(
                                    None
                                    if target_mask is None
                                    else target_mask[time_index : time_index + 1]
                                ),
                                class_weights=class_weights,
                            )
                        else:
                            task_sum = task_sum + _task_loss(
                                prediction,
                                target[time_index : time_index + 1],
                                None
                                if target_mask is None
                                else target_mask[time_index : time_index + 1],
                                mode,
                                class_weights,
                            )
                        if teacher is not None:
                            with torch.no_grad():
                                teacher_prediction = teacher(x[time_index : time_index + 1])
                            distill_sum = distill_sum + _distillation_loss(
                                prediction, teacher_prediction, mode
                            )
                        if stage in {"autorole", "qat"}:
                            role_sum = role_sum + continuous_action_budget_loss(
                                role_action.gates
                            )
                        routed_outgoing = (
                            outgoing * role_action.message.unsqueeze(-1)
                            if conditional_heads
                            else outgoing
                        )
                        messages, metadata = route_neighbor_messages(
                            routed_outgoing, data, slots, meta_dim, policy_topology
                        )
                    divisor = max(end - start, 1)
                    task_component = task_sum / divisor
                    distill_component = distill_sum / divisor
                    role_component = role_sum / divisor
                    loss = (
                        task_component
                        + distill_weight * distill_component
                        + role_weight * role_component
                    )
                scaler.scale(loss).backward()
                if max_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                totals["task"] += float(task_component.detach().cpu())
                totals["distill"] += float(distill_component.detach().cpu())
                totals["role"] += float(role_component.detach().cpu())
                totals["loss"] += float(loss.detach().cpu())
                chunks += 1
            rows.append(
                {
                    "epoch": epoch,
                    "loss": totals["loss"] / max(chunks, 1),
                    "task_loss": totals["task"] / max(chunks, 1),
                    "distill_loss": totals["distill"] / max(chunks, 1),
                    "role_loss": totals["role"] / max(chunks, 1),
                    "steps": step_count,
                }
            )
            observe_validation(epoch)

    selector.restore(model)
    selection_metadata = selector.metadata(int(epochs) - 1)
    evaluation = evaluate_model_splits(
        model,
        stage=stage,
        data=data,
        cfg=cfg,
        x=x_np,
        mask=mask_np,
        target=target_np,
        target_mask=target_mask_np,
        mode=mode,
        device=device,
        class_weights=evaluation_class_weights,
        max_steps_per_split=evaluation_limit,
    )
    evaluation_path = out_dir / "evaluation.json"
    evaluation_path.write_text(
        json.dumps(evaluation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    checkpoint_path = out_dir / checkpoint_name
    checkpoint_sha256 = save_stage_checkpoint(
        checkpoint_path,
        model=model,
        cfg=cfg,
        stage=stage,
        data_fingerprint=data_id,
        split_id=split_id,
        chain_id=chain_id,
        task=task,
        seed=seed,
        parent_checkpoint=str(parent_path) if parent_path is not None else None,
        parent_sha256=parent_sha256,
        initialization_parent=initialization_parent,
        checkpoint_selection=selection_metadata,
    )
    metrics_path = out_dir / "metrics.csv"
    _write_metrics(metrics_path, rows)
    write_run_manifest(
        out_dir,
        {
            "run_kind": run_kind,
            "paper_eligible": bool(paper_eligible and run_kind == "official"),
            "stage": stage,
            "method": method,
            "task": task,
            "seed": int(seed),
            "processed": str(processed),
            "data_fingerprint": data_id,
            "split_id": split_id,
            "chain_id": chain_id,
            "train_steps": step_count,
            "parent_checkpoint": str(parent_path) if parent_path is not None else None,
            "parent_sha256": parent_sha256,
            "initialization_parent": initialization_parent,
            "metrics": str(metrics_path),
            "evaluation": str(evaluation_path),
            "evaluation_protocol": EVALUATION_PROTOCOL,
            "evaluation_sha256": sha256_file(evaluation_path),
            "evaluation_checkpoint_sha256": checkpoint_sha256,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "config_fingerprint": config_fingerprint(cfg),
            "dataset": data.metadata.get("dataset"),
            "epochs": int(epochs),
            "max_steps_requested": (
                None if max_steps is None else int(max_steps)
            ),
            "learning_rate": learning_rate,
            "max_grad_norm": max_grad_norm,
            "checkpoint_selection": selection_metadata,
            "device": str(device),
            "precision_requested": precision.requested,
            "precision_effective": precision.effective,
            "loss_mode": mode,
            "class_weights": (
                None
                if class_weights is None
                else class_weights.detach().cpu().tolist()
            ),
            "git_commit": _git_commit(),
        },
    )
    return rows


__all__ = [
    "STAGES",
    "make_task_arrays",
    "stage_config_for_data",
    "train_official_stage",
]
