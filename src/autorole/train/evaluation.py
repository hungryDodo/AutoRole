from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from autorole.metrics import binary_metrics, mae, per_channel_mae, rmse
from autorole.train.routing import policy_topology_from_config, route_neighbor_messages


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
    if classification_target is not None:
        assert positive_candidates is not None and negative_candidates is not None
        if max_steps < 2 and not np.intersect1d(
            positive_candidates, negative_candidates
        ).size:
            raise ValueError("classification evaluation needs at least two sampled steps")

        def spaced(candidates: np.ndarray, count: int) -> np.ndarray:
            if count >= len(candidates):
                return candidates
            positions = np.linspace(0, len(candidates) - 1, num=count, dtype=np.int64)
            return candidates[positions]

        negative_count = max_steps // 2
        positive_count = max_steps - negative_count
        selected = np.unique(
            np.concatenate(
                [
                    spaced(negative_candidates, negative_count),
                    spaced(positive_candidates, positive_count),
                ]
            )
        )
        if len(selected) < max_steps:
            remaining = values[~np.isin(values, selected)]
            selected = np.unique(
                np.concatenate([selected, spaced(remaining, max_steps - len(selected))])
            )
        selected = np.sort(selected)[:max_steps]
        sampled = np.asarray(classification_target)[selected]
        if not np.any(sampled != 0) or not np.any(sampled == 0):
            raise ValueError("stratified evaluation failed to retain both classes")
        return selected, True, "binary_support_stratified_time"
    positions = np.linspace(0, values.size - 1, num=max_steps, dtype=np.int64)
    return values[positions], True, "evenly_spaced_time"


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
) -> np.ndarray:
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
    previous: int | None = None
    sequence_resets = {
        int(index) for index in data.metadata.get("sequence_reset_indices", [0])
    }
    for raw_index in indices:
        index = int(raw_index)
        if previous is None or index != previous + 1 or index in sequence_resets:
            hidden.zero_()
            messages.zero_()
            metadata.zero_()
        sensor = torch.as_tensor(x[index : index + 1], dtype=torch.float32, device=device)
        sensor_mask = torch.as_tensor(
            mask[index : index + 1], dtype=torch.float32, device=device
        )
        hidden, _, outgoing, prediction = model.forward_step(
            sensor, sensor_mask, hidden, messages, metadata
        )
        messages, metadata = route_neighbor_messages(
            outgoing, data, slots, meta_dim, policy_topology
        )
        predictions.append(prediction.squeeze(0).detach().cpu().numpy())
        previous = index
    return np.stack(predictions)


def _classification_metrics(
    logits: np.ndarray, target: np.ndarray, class_weights: np.ndarray | None
) -> dict[str, Any]:
    logits_tensor = torch.as_tensor(logits, dtype=torch.float32)
    target_tensor = torch.as_tensor(target, dtype=torch.long)
    weights = (
        None
        if class_weights is None
        else torch.as_tensor(class_weights, dtype=torch.float32)
    )
    loss = F.cross_entropy(
        logits_tensor.reshape(-1, logits_tensor.shape[-1]),
        target_tensor.reshape(-1),
        weight=weights,
    )
    probability = torch.softmax(logits_tensor, dim=-1)[..., 1].numpy()
    metrics = binary_metrics(probability, target)
    metrics["loss"] = float(loss)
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
) -> dict[str, Any]:
    per_channel = per_channel_mae(prediction, target, target_mask)
    return {
        "mae": mae(prediction, target, target_mask),
        "rmse": rmse(prediction, target, target_mask),
        "per_channel_mae": {
            channel_names[int(index)]: value
            for index, value in per_channel.items()
        },
        "target_elements": int(np.asarray(target_mask).sum()),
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
            else:
                prediction = _actor_predictions(
                    model, data, cfg, x, mask, indices, device
                )
            if mode == "classification":
                metrics = _classification_metrics(
                    prediction, target[indices], class_weights
                )
                probabilities[split_name] = torch.softmax(
                    torch.as_tensor(prediction), dim=-1
                )[..., 1].numpy()
                targets[split_name] = np.asarray(target)[indices]
            else:
                assert target_mask is not None
                metrics = _regression_metrics(
                    prediction,
                    target[indices],
                    target_mask[indices],
                    data.channel_names,
                )
            output[split_name] = {
                **metrics,
                "steps": int(len(indices)),
                "truncated": truncated,
                "selection_policy": selection_policy,
            }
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
                output[split_name].update(
                    {
                        f"calibrated_{name}": value
                        for name, value in calibrated.items()
                        if name in {"accuracy", "precision", "recall", "f1", "iou"}
                    }
                )
                output[split_name]["validation_selected_threshold"] = threshold
    finally:
        model.train(was_training)
    return output


__all__ = ["evaluate_model_splits", "select_f1_threshold"]
