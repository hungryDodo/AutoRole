from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from autorole.data.synthetic import generate_synthetic_batch
from autorole.export.int8_export import export_model_header
from autorole.export.integer_reference import IntegerAutoRoleReference
from autorole.models.cell import AutoRoleCell
from autorole.models.quant import (
    firmware_mailbox_metadata,
    quantize_array_q7,
    task_output_scale_log2_from_config,
)


def _runtime_inputs(cfg: Dict, nodes: int, device: torch.device):
    slots = int(cfg.get("hardware", {}).get("max_mailbox_neighbors", 6))
    valid_slots = min(int(cfg.get("graph", {}).get("max_neighbors", 4)), slots)
    messages = torch.zeros(1, nodes, slots, cfg["model"]["message_dim"], device=device)
    metadata = firmware_mailbox_metadata(
        1,
        nodes,
        slots,
        cfg["model"].get("meta_dim", 4),
        valid_slots=valid_slots,
        device=device,
    )
    return messages, metadata, slots, valid_slots


def _fit(
    model: AutoRoleCell,
    cfg: Dict,
    x: torch.Tensor,
    mask: torch.Tensor,
    labels: torch.Tensor,
    epochs: int,
    *,
    teacher_logits: torch.Tensor | None = None,
    distill_weight: float = 0.0,
) -> None:
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(cfg.get("training", {}).get("learning_rate", 1e-3))
    )
    chunk = int(cfg.get("training", {}).get("sequence_chunk", 16))
    nodes = x.shape[1]
    messages, metadata, _, _ = _runtime_inputs(cfg, nodes, x.device)
    model.train()
    for _ in range(int(epochs)):
        hidden = torch.zeros(1, nodes, model.hidden_dim, device=x.device)
        for start in range(0, x.shape[0], chunk):
            optimizer.zero_grad()
            hidden = hidden.detach()
            end = min(start + chunk, x.shape[0])
            loss = torch.zeros((), device=x.device)
            for step in range(start, end):
                hidden, _, _, task = model.forward_step(
                    x[step : step + 1],
                    mask[step : step + 1],
                    hidden,
                    messages,
                    metadata,
                )
                loss = loss + F.cross_entropy(
                    task.reshape(-1, task.shape[-1]), labels[step].reshape(-1)
                )
                if teacher_logits is not None and distill_weight > 0:
                    temperature = 2.0
                    student_log_prob = F.log_softmax(task / temperature, dim=-1)
                    teacher_prob = F.softmax(
                        teacher_logits[step : step + 1] / temperature, dim=-1
                    )
                    loss = loss + float(distill_weight) * F.kl_div(
                        student_log_prob,
                        teacher_prob,
                        reduction="batchmean",
                    ) * (temperature**2)
            loss = loss / max(end - start, 1)
            loss.backward()
            optimizer.step()


def _evaluate(
    model: AutoRoleCell,
    cfg: Dict,
    x: torch.Tensor,
    mask: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[dict[str, float], torch.Tensor]:
    nodes = x.shape[1]
    messages, metadata, _, _ = _runtime_inputs(cfg, nodes, x.device)
    hidden = torch.zeros(1, nodes, model.hidden_dim, device=x.device)
    outputs = []
    model.eval()
    with torch.no_grad():
        for step in range(x.shape[0]):
            hidden, _, _, task = model.forward_step(
                x[step : step + 1],
                mask[step : step + 1],
                hidden,
                messages,
                metadata,
            )
            outputs.append(task)
    logits = torch.cat(outputs, dim=0)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
    accuracy = (logits.argmax(dim=-1) == labels).float().mean()
    return {"loss": float(loss.cpu()), "accuracy": float(accuracy.cpu())}, logits


def _evaluate_exported_integer(
    cfg: Dict,
    model: AutoRoleCell,
    x: torch.Tensor,
    mask: torch.Tensor,
    labels: torch.Tensor,
    qat_logits: torch.Tensor,
) -> dict[str, float]:
    nodes = x.shape[1]
    _, _, slot_count, valid_slots = _runtime_inputs(cfg, nodes, torch.device("cpu"))
    with TemporaryDirectory(prefix="autorole-qat-recovery-") as directory:
        directory = Path(directory)
        checkpoint = directory / "qat.pt"
        header = directory / "weights_autorole.h"
        torch.save({"model": model.state_dict(), "cfg": cfg}, checkpoint)
        export_model_header(cfg, checkpoint, header)
        reference = IntegerAutoRoleReference.from_header(header, max_neighbors=slot_count)
        states = [reference.initial_state() for _ in range(nodes)]
        node_slots = []
        for _ in range(nodes):
            slots = reference.empty_slots()
            for index in range(valid_slots):
                slots[index].valid = True
            node_slots.append(slots)

        integer_logits = np.zeros(
            (x.shape[0], nodes, reference.task_dim), dtype=np.int8
        )
        x_np = x.detach().cpu().numpy()
        mask_np = mask.detach().cpu().numpy()
        for step in range(x.shape[0]):
            for node in range(nodes):
                sensor, _ = quantize_array_q7(x_np[step, node])
                states[node] = reference.step(
                    states[node],
                    sensor,
                    (mask_np[step, node] > 0).astype(np.uint8),
                    node_slots[node],
                )
                integer_logits[step, node] = states[node].task_logits

    qat_int, _ = quantize_array_q7(qat_logits.detach().cpu().numpy())
    if not np.array_equal(qat_int, integer_logits):
        difference = int(np.max(np.abs(qat_int.astype(np.int16) - integer_logits.astype(np.int16))))
        raise RuntimeError(f"QAT and exported integer evaluation diverged by {difference} LSB")
    logits = torch.tensor(integer_logits.astype(np.float32) / 128.0)
    labels_cpu = labels.detach().cpu()
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels_cpu.reshape(-1))
    accuracy = (logits.argmax(dim=-1) == labels_cpu).float().mean()
    return {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "max_qat_integer_lsb": 0,
    }


def run_quantization_recovery(
    cfg: Dict,
    *,
    float_epochs: int = 20,
    qat_epochs: int = 20,
    device: str = "cpu",
    qat_learning_rate: float | None = 3e-4,
    qat_distill_weight: float = 0.0,
) -> dict:
    if task_output_scale_log2_from_config(cfg) != 0:
        raise ValueError(
            "quantization recovery supports only fixed-Q7 task output; use the "
            "matched reconstruction task-scale pipeline for v3"
        )
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    batch = generate_synthetic_batch(cfg, rng=seed)
    split = max(1, min(batch.x.shape[0] - 1, int(batch.x.shape[0] * 0.7)))
    target_device = torch.device(device)
    x = torch.tensor(batch.x, dtype=torch.float32, device=target_device)
    mask = torch.tensor(batch.mask, dtype=torch.float32, device=target_device)
    labels = torch.tensor(batch.event_region, dtype=torch.long, device=target_device)

    float_cfg = deepcopy(cfg)
    float_cfg.setdefault("roles", {})["mode"] = "continuous"
    float_cfg.setdefault("model", {}).setdefault("quantization", {})["mode"] = "float"
    float_model = AutoRoleCell(float_cfg).to(target_device)
    _fit(float_model, float_cfg, x[:split], mask[:split], labels[:split], float_epochs)
    float_metrics, _ = _evaluate(
        float_model, float_cfg, x[split:], mask[split:], labels[split:]
    )
    _, teacher_train_logits = _evaluate(
        float_model, float_cfg, x[:split], mask[:split], labels[:split]
    )

    qat_cfg = deepcopy(float_cfg)
    qat_cfg["model"]["quantization"]["mode"] = "qat_q7"
    if qat_learning_rate is not None:
        qat_cfg.setdefault("training", {})["learning_rate"] = float(qat_learning_rate)
    qat_model = AutoRoleCell(qat_cfg).to(target_device)
    qat_model.load_state_dict(float_model.state_dict(), strict=True)
    ptq_metrics, _ = _evaluate(qat_model, qat_cfg, x[split:], mask[split:], labels[split:])
    _fit(
        qat_model,
        qat_cfg,
        x[:split],
        mask[:split],
        labels[:split],
        qat_epochs,
        teacher_logits=teacher_train_logits,
        distill_weight=qat_distill_weight,
    )
    qat_metrics, qat_logits = _evaluate(
        qat_model, qat_cfg, x[split:], mask[split:], labels[split:]
    )
    integer_metrics = _evaluate_exported_integer(
        qat_cfg,
        qat_model,
        x[split:],
        mask[split:],
        labels[split:],
        qat_logits,
    )

    initial_gap = float_metrics["accuracy"] - ptq_metrics["accuracy"]
    recovered = qat_metrics["accuracy"] - ptq_metrics["accuracy"]
    recovery_fraction = recovered / initial_gap if initial_gap > 0 else 1.0
    initial_loss_gap = ptq_metrics["loss"] - float_metrics["loss"]
    recovered_loss = ptq_metrics["loss"] - qat_metrics["loss"]
    loss_recovery_fraction = recovered_loss / initial_loss_gap if initial_loss_gap > 0 else 1.0
    return {
        "seed": seed,
        "device": str(target_device),
        "train_steps": split,
        "validation_steps": batch.x.shape[0] - split,
        "float_epochs": int(float_epochs),
        "qat_epochs": int(qat_epochs),
        "qat_learning_rate": float(qat_cfg["training"]["learning_rate"]),
        "qat_distill_weight": float(qat_distill_weight),
        "total_float_epochs": int(float_epochs),
        "total_qat_pipeline_epochs": int(float_epochs + qat_epochs),
        "float": float_metrics,
        "post_training_quantized_before_qat": ptq_metrics,
        "qat_q7": qat_metrics,
        "exported_integer": integer_metrics,
        "accuracy_gap_before_qat": initial_gap,
        "accuracy_recovered_by_qat": recovered,
        "recovery_fraction": recovery_fraction,
        "loss_gap_before_qat": initial_loss_gap,
        "loss_recovered_by_qat": recovered_loss,
        "loss_recovery_fraction": loss_recovery_fraction,
        "limitations": [
            "synthetic local-event smoke is not a paper-quality accuracy result",
            "matched real-dataset seeds and communication/fault evaluation remain required",
        ],
    }


__all__ = ["run_quantization_recovery"]
