from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from autorole.metrics import binary_metrics, mae, per_channel_mae, rmse
from autorole.train.routing import policy_topology_from_config, route_neighbor_messages


EVALUATION_PROTOCOL = "causal_recurrent_evaluation_v2"


def _selected_indices(
    indices: np.ndarray,
    max_steps: int | None,
    classification_target: np.ndarray | None = None,
) -> tuple[np.ndarray, bool, str]:
    values = np.asarray(indices, dtype=np.int64)
    positive_candidates = negative_candidates = None
    if classification_target is not None:
        rows = np.asarray(classification_target)[values].reshape(len(values), -1)
        positive_candidates = values[np.any(rows != 0, axis=1)]
        negative_candidates = values[np.any(rows == 0, axis=1)]
        if not len(positive_candidates) or not len(negative_candidates):
            raise ValueError("classification split must contain positive and negative targets")
    if max_steps is None or values.size <= max_steps:
        return values, False, "all_split_steps"
    if max_steps <= 0:
        raise ValueError("evaluation max_steps must be positive")
    boundaries = np.flatnonzero(np.r_[True, np.diff(values) != 1, True])
    segments = [values[start:stop] for start, stop in zip(boundaries[:-1], boundaries[1:])]
    if classification_target is not None:
        assert positive_candidates is not None and negative_candidates is not None
        if max_steps < 2 and not np.intersect1d(
            positive_candidates, negative_candidates
        ).size:
            raise ValueError("classification evaluation needs at least two sampled steps")

        target_array = np.asarray(classification_target)
        best: tuple[tuple[float, float, int], np.ndarray] | None = None
        for segment in segments:
            if len(segment) < max_steps:
                continue
            row_positive = (target_array[segment] != 0).reshape(len(segment), -1).sum(axis=1)
            prefix = np.r_[0, np.cumsum(row_positive, dtype=np.int64)]
            counts = prefix[max_steps:] - prefix[:-max_steps]
            total = max_steps * target_array[segment].reshape(len(segment), -1).shape[1]
            valid = np.flatnonzero((counts > 0) & (counts < total))
            if not len(valid):
                continue
            centre = (len(segment) - max_steps) / 2.0
            scores = np.abs(counts[valid] / total - 0.5)
            order = np.lexsort((valid, np.abs(valid - centre), scores))
            start = int(valid[int(order[0])])
            window = segment[start : start + max_steps]
            key = (float(scores[int(order[0])]), abs(start - centre), int(window[0]))
            if best is None or key < best[0]:
                best = key, window
        if best is None:
            raise ValueError(
                "classification evaluation needs one contiguous sampled window "
                "containing both classes"
            )
        return best[1], True, "class_balanced_contiguous_causal_window"
    longest = max(segments, key=lambda segment: (len(segment), -int(segment[0])))
    if len(longest) < max_steps:
        raise ValueError("evaluation needs a contiguous segment at least max_steps long")
    start = (len(longest) - max_steps) // 2
    return (
        longest[start : start + max_steps],
        True,
        "centered_contiguous_causal_window",
    )


@torch.no_grad()
def _teacher_predictions(
    model: torch.nn.Module,
    x: np.ndarray,
    indices: np.ndarray,
    device: str,
    batch_size: int,
) -> np.ndarray:
    predictions = []
    for start in range(0, len(indices), batch_size):
        selected = indices[start : start + batch_size]
        batch = torch.as_tensor(x[selected], dtype=torch.float32, device=device)
        predictions.append(model(batch).detach().cpu().numpy())
    return np.concatenate(predictions, axis=0)


@torch.no_grad()
def _actor_predictions(
    model: torch.nn.Module,
    data,
    cfg: dict,
    x: np.ndarray,
    mask: np.ndarray,
    indices: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    node_count = len(data.node_ids)
    hidden_dim = int(cfg["model"]["hidden_dim"])
    message_dim = int(cfg["model"]["message_dim"])
    meta_dim = int(cfg["model"].get("meta_dim", 4))
    slots = int(
        cfg.get("hardware", {}).get(
            "max_mailbox_neighbors", cfg.get("graph", {}).get("max_neighbors", 4)
        )
    )
    hidden = torch.zeros(1, node_count, hidden_dim, device=device)
    messages = torch.zeros(1, node_count, slots, message_dim, device=device)
    metadata = torch.zeros(1, node_count, slots, meta_dim, device=device)
    policy_topology = policy_topology_from_config(data, cfg)
    predictions = []
    task_validity = []
    message_validity = []
    previous: int | None = None
    sequence_resets = {
        int(index) for index in data.metadata.get("sequence_reset_indices", [0])
    }
    if hasattr(model, "reset_head_execution_schedule"):
        model.reset_head_execution_schedule()
    for raw_index in indices:
        index = int(raw_index)
        if previous is None or index != previous + 1 or index in sequence_resets:
            hidden.zero_()
            messages.zero_()
            metadata.zero_()
            if hasattr(model, "reset_head_execution_schedule"):
                model.reset_head_execution_schedule()
        sensor = torch.as_tensor(x[index : index + 1], dtype=torch.float32, device=device)
        sensor_mask = torch.as_tensor(
            mask[index : index + 1], dtype=torch.float32, device=device
        )
        hidden, _, outgoing, prediction = model.forward_step(
            sensor, sensor_mask, hidden, messages, metadata
        )
        validity = model.head_execution_validity()
        message_active = validity.get(
            "message_head",
            torch.ones(outgoing.shape[:-1], dtype=torch.bool, device=outgoing.device),
        )
        task_active = validity.get(
            "task_head",
            torch.ones(
                prediction.shape[:-1], dtype=torch.bool, device=prediction.device
            ),
        )
        messages, metadata = route_neighbor_messages(
            outgoing,
            data,
            slots,
            meta_dim,
            policy_topology,
            sender_active=message_active,
        )
        predictions.append(prediction.squeeze(0).detach().cpu().numpy())
        task_validity.append(task_active.squeeze(0).detach().cpu().numpy())
        message_validity.append(message_active.squeeze(0).detach().cpu().numpy())
        previous = index
    return (
        np.stack(predictions),
        np.stack(task_validity).astype(bool),
        np.stack(message_validity).astype(bool),
    )


def _classification_metrics(
    logits: np.ndarray,
    target: np.ndarray,
    class_weights: np.ndarray | None,
    active: np.ndarray,
    abstain_penalty: float,
) -> dict[str, Any]:
    active = np.asarray(active, dtype=bool)
    target = np.asarray(target)
    if active.shape != target.shape:
        raise ValueError("task validity must match classification targets")
    active_logits = np.asarray(logits)[active]
    active_target = target[active]
    if not active.size or not active.any():
        raise ValueError("conditional evaluation has no active task predictions")
    if not np.any(active_target != 0) or not np.any(active_target == 0):
        raise ValueError("active task predictions must cover both target classes")
    logits_tensor = torch.as_tensor(active_logits, dtype=torch.float32)
    target_tensor = torch.as_tensor(active_target, dtype=torch.long)
    weights = (
        None
        if class_weights is None
        else torch.as_tensor(class_weights, dtype=torch.float32)
    )
    active_loss = F.cross_entropy(
        logits_tensor.reshape(-1, logits_tensor.shape[-1]),
        target_tensor.reshape(-1),
        weight=weights,
    )
    probability = torch.softmax(logits_tensor, dim=-1)[..., 1].numpy()
    selective = binary_metrics(probability, active_target)
    coverage = float(np.mean(active))
    adjusted = {name: float(value) * coverage for name, value in selective.items()}
    metrics = dict(adjusted)
    metrics.update(
        {f"coverage_adjusted_{name}": value for name, value in adjusted.items()}
    )
    metrics.update({f"selective_{name}": value for name, value in selective.items()})
    metrics["loss"] = float(
        coverage * float(active_loss) + (1.0 - coverage) * abstain_penalty
    )
    positive = int(np.count_nonzero(target))
    total = int(np.asarray(target).size)
    negative = total - positive
    if not positive or not negative:
        raise ValueError("classification evaluation requires both target classes")
    positive_rate = float(positive / total)
    metrics.update(
        positive=positive,
        negative=negative,
        total=total,
        positive_rate=positive_rate,
        random_auprc_baseline=positive_rate,
        majority_accuracy_baseline=max(positive_rate, 1.0 - positive_rate),
        task_coverage=coverage,
        task_active_elements=int(np.count_nonzero(active)),
        task_abstained_elements=int(active.size - np.count_nonzero(active)),
        task_abstain_penalty=float(abstain_penalty),
    )
    return metrics


def select_f1_threshold(probability: np.ndarray, target: np.ndarray) -> float:
    scores = np.asarray(probability, dtype=np.float64).reshape(-1)
    labels = np.asarray(target, dtype=bool).reshape(-1)
    finite = np.isfinite(scores)
    scores, labels = scores[finite], labels[finite]
    if not len(scores) or not labels.any() or labels.all():
        raise ValueError("threshold selection requires finite examples from both classes")
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    true_positive = np.cumsum(sorted_labels)
    group_ends = np.flatnonzero(
        np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    )
    tp = true_positive[group_ends].astype(np.float64)
    predicted = group_ends.astype(np.float64) + 1.0
    precision = tp / predicted
    recall = tp / float(labels.sum())
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.flatnonzero(f1 == f1.max())[0])
    return float(sorted_scores[group_ends[best]])


def _regression_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    target_mask: np.ndarray,
    channel_names: list[str],
    active: np.ndarray,
    abstain_penalty: float,
) -> dict[str, Any]:
    active = np.asarray(active, dtype=bool)
    if active.shape != target_mask.shape[:-1]:
        raise ValueError("task validity must match regression node axes")
    effective_mask = np.asarray(target_mask) * active[..., None]
    active_elements = int(effective_mask.sum())
    total_elements = int(np.asarray(target_mask).sum())
    if active_elements <= 0 or total_elements <= 0:
        raise ValueError("regression evaluation needs active target elements")
    selective_mae = mae(prediction, target, effective_mask)
    selective_rmse = rmse(prediction, target, effective_mask)
    coverage = active_elements / total_elements
    per_channel = per_channel_mae(prediction, target, effective_mask)
    return {
        "mae": coverage * selective_mae + (1.0 - coverage) * abstain_penalty,
        "rmse": float(
            np.sqrt(
                coverage * selective_rmse**2
                + (1.0 - coverage) * abstain_penalty**2
            )
        ),
        "selective_mae": selective_mae,
        "selective_rmse": selective_rmse,
        "per_channel_mae": {
            channel_names[int(index)]: value
            for index, value in per_channel.items()
        },
        "target_elements": total_elements,
        "task_active_elements": active_elements,
        "task_abstained_elements": total_elements - active_elements,
        "task_coverage": coverage,
        "task_abstain_penalty": float(abstain_penalty),
    }


def evaluate_model_splits(
    model: torch.nn.Module,
    *,
    stage: str,
    data,
    cfg: dict,
    x: np.ndarray,
    mask: np.ndarray,
    target: np.ndarray,
    target_mask: np.ndarray | None,
    mode: str,
    device: str,
    class_weights: np.ndarray | None = None,
    max_steps_per_split: int | None = None,
    calibration_threshold: float | None = None,
    split_names: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, dict[str, Any]]:
    if data.split is None:
        raise ValueError("evaluation requires dataset splits")
    was_training = model.training
    model.eval()
    output: dict[str, dict[str, Any]] = {}
    probabilities: dict[str, np.ndarray] = {}
    targets: dict[str, np.ndarray] = {}
    abstain_penalty = float(
        cfg.get("environment", {}).get("task_abstain_penalty", 1.0)
    )
    if abstain_penalty < 0:
        raise ValueError("task abstention penalty must be non-negative")
    try:
        for split_name in split_names:
            if split_name not in {"train", "val", "test"}:
                raise ValueError(f"unsupported evaluation split: {split_name}")
            indices, truncated, selection_policy = _selected_indices(
                getattr(data.split, split_name),
                max_steps_per_split,
                target if mode == "classification" else None,
            )
            if not len(indices):
                raise ValueError(f"evaluation split {split_name} is empty")
            if stage == "teacher":
                prediction = _teacher_predictions(
                    model,
                    x,
                    indices,
                    device,
                    int(cfg.get("training", {}).get("batch_size", 8)),
                )
                task_active = np.ones(np.asarray(target)[indices].shape[:2], dtype=bool)
                message_active = task_active.copy()
            else:
                prediction, task_active, message_active = _actor_predictions(
                    model, data, cfg, x, mask, indices, device
                )
            if mode == "classification":
                metrics = _classification_metrics(
                    prediction,
                    target[indices],
                    class_weights,
                    task_active,
                    abstain_penalty,
                )
                all_probability = torch.softmax(
                    torch.as_tensor(prediction), dim=-1
                )[..., 1].numpy()
                probabilities[split_name] = all_probability[task_active]
                targets[split_name] = np.asarray(target)[indices][task_active]
            else:
                assert target_mask is not None
                metrics = _regression_metrics(
                    prediction,
                    target[indices],
                    target_mask[indices],
                    data.channel_names,
                    task_active,
                    abstain_penalty,
                )
            output[split_name] = {
                **metrics,
                "evaluation_protocol": EVALUATION_PROTOCOL,
                "recurrent_state_protocol": (
                    "causal_order_reset_on_index_gap_or_sequence_reset"
                ),
                "message_head_coverage": float(np.mean(message_active)),
                "message_head_active_elements": int(np.count_nonzero(message_active)),
                "message_head_total_elements": int(message_active.size),
                "steps": int(len(indices)),
                "truncated": truncated,
                "selection_policy": selection_policy,
            }
            if stage != "teacher":
                hidden_dim = int(cfg["model"]["hidden_dim"])
                role_count = int(cfg["model"]["role_count"])
                message_dim = int(cfg["model"]["message_dim"])
                task_dim = int(cfg["model"]["task_dim"])
                message_macs = message_dim * (hidden_dim + role_count)
                task_macs = task_dim * hidden_dim
                output[split_name].update(
                    {
                        "message_head_macs": message_macs,
                        "task_head_macs": task_macs,
                        "mean_head_macs_saved": (
                            message_macs * (1.0 - float(np.mean(message_active)))
                            + task_macs * (1.0 - float(np.mean(task_active)))
                        ),
                    }
                )
        if mode == "classification":
            threshold = (
                select_f1_threshold(probabilities["val"], targets["val"])
                if calibration_threshold is None
                else float(calibration_threshold)
            )
            if not 0.0 <= threshold <= 1.0:
                raise ValueError("calibration threshold must be in [0, 1]")
            for split_name in split_names:
                calibrated = binary_metrics(
                    probabilities[split_name], targets[split_name], threshold=threshold
                )
                coverage = float(output[split_name]["task_coverage"])
                output[split_name].update(
                    {
                        f"calibrated_{name}": value * coverage
                        for name, value in calibrated.items()
                        if name in {"accuracy", "precision", "recall", "f1", "iou"}
                    }
                )
                output[split_name].update(
                    {
                        f"calibrated_coverage_adjusted_{name}": value * coverage
                        for name, value in calibrated.items()
                        if name in {"accuracy", "precision", "recall", "f1", "iou"}
                    }
                )
                output[split_name].update(
                    {
                        f"calibrated_selective_{name}": value
                        for name, value in calibrated.items()
                        if name in {"accuracy", "precision", "recall", "f1", "iou"}
                    }
                )
                output[split_name]["validation_selected_threshold"] = threshold
    finally:
        model.train(was_training)
    return output


__all__ = [
    "EVALUATION_PROTOCOL",
    "evaluate_model_splits",
    "select_f1_threshold",
]
