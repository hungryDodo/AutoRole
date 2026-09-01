"""Deterministic, train-scaled Task-B fault screen; no closed-loop control."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np

from autorole.data.types import SensorGraphData, validated_split_info


FAULT_TYPES = ("bias", "stuck", "gain", "drift", "noise", "unavailable")


def _seed(*parts: object) -> int:
    payload = "\x1f".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int(labels.sum())
    if positives == 0:
        raise ValueError("fault screen has no positive labels")
    order = np.argsort(-scores, kind="stable")
    ranked = labels[order].astype(bool)
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float(precision[ranked].sum() / positives)


def _train_threshold(data: SensorGraphData, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    normalized = data.normalized_copy()
    x, mask = normalized.x.astype(np.float64), normalized.mask.astype(bool)
    count = mask[indices].sum(axis=0)
    mean = np.divide(
        (x[indices] * mask[indices]).sum(axis=0),
        count,
        out=np.zeros(x.shape[1:], dtype=np.float64),
        where=count > 0,
    )
    residual = np.where(mask[indices], np.abs(x[indices] - mean), np.nan)
    node_score = np.nanmax(residual, axis=2)
    finite = node_score[np.isfinite(node_score)]
    return x, mask, float(np.quantile(finite, 0.99))


def run_task_b_fault_screen(
    dataset_id: str,
    data: SensorGraphData,
    *,
    max_steps: int = 768,
    interval_steps: int = 24,
    seed: int = 20260901,
) -> dict[str, Any]:
    """Inject six declared families and compare local versus causal peer residuals."""

    split = validated_split_info(data.split, len(data.x))
    if len(split.test) < len(FAULT_TYPES) * interval_steps + 2:
        raise ValueError("Task B test split is too short")
    indices = split.test[: min(len(split.test), max_steps)]
    x, mask, threshold = _train_threshold(data, split.train)
    clean = x[indices].copy(); clean_mask = mask[indices].copy()
    corrupt = clean.copy(); corrupt_mask = clean_mask.copy()
    labels = np.zeros((len(indices), x.shape[1]), dtype=bool)
    intervals: list[dict[str, Any]] = []
    rng = np.random.default_rng(_seed(seed, dataset_id))
    spacing = max(interval_steps + 1, len(indices) // (len(FAULT_TYPES) + 1))
    for fault_index, fault in enumerate(FAULT_TYPES):
        start = min(len(indices) - interval_steps, spacing * (fault_index + 1) - interval_steps // 2)
        stop = start + interval_steps
        node = fault_index % x.shape[1]
        channel = fault_index % x.shape[2]
        labels[start:stop, node] = True
        base = corrupt[start:stop, node, channel]
        if fault == "bias":
            corrupt[start:stop, node, channel] = base + 2.0
        elif fault == "stuck":
            corrupt[start:stop, node, channel] = base[0]
        elif fault == "gain":
            corrupt[start:stop, node, channel] = base * 1.8
        elif fault == "drift":
            corrupt[start:stop, node, channel] = base + np.linspace(0, 3.0, interval_steps)
        elif fault == "noise":
            corrupt[start:stop, node, channel] = base + rng.normal(0, 2.0, interval_steps)
        else:
            corrupt_mask[start:stop, node, :] = False
        intervals.append(
            {
                "fault": fault,
                "node": node,
                "channel": channel,
                "start": start,
                "stop": stop,
                "severity_train_std": 2.0 if fault in {"bias", "noise"} else None,
            }
        )
    train = split.train
    train_values = x[train]; train_mask = mask[train]
    count = train_mask.sum(axis=0)
    node_mean = np.divide(
        (train_values * train_mask).sum(axis=0),
        count,
        out=np.zeros(x.shape[1:], dtype=np.float64),
        where=count > 0,
    )
    local_scores = np.zeros_like(labels, dtype=np.float64)
    causal_scores = np.zeros_like(labels, dtype=np.float64)
    previous = clean[0].copy(); previous_mask = clean_mask[0].copy()
    distance = None
    if data.coords is not None:
        distance = np.linalg.norm(
            data.coords[:, None, :2].astype(np.float64)
            - data.coords[None, :, :2].astype(np.float64),
            axis=-1,
        )
    for ordinal in range(len(indices)):
        for node in range(x.shape[1]):
            available = corrupt_mask[ordinal, node]
            if not np.any(available):
                local_scores[ordinal, node] = threshold * 2
                causal_scores[ordinal, node] = threshold * 2
                continue
            local_scores[ordinal, node] = float(
                np.max(np.abs(corrupt[ordinal, node, available] - node_mean[node, available]))
            )
            peers = np.arange(x.shape[1]) != node
            if distance is not None:
                nearest = np.argsort(distance[node], kind="stable")[1 : min(5, x.shape[1])]
                peers = np.zeros(x.shape[1], dtype=bool); peers[nearest] = True
            valid_peer = peers[:, None] & previous_mask
            peer_count = valid_peer.sum(axis=0)
            peer_mean = np.divide(
                (previous * valid_peer).sum(axis=0),
                peer_count,
                out=node_mean[node].copy(),
                where=peer_count > 0,
            )
            causal_scores[ordinal, node] = float(
                np.max(np.abs(corrupt[ordinal, node, available] - peer_mean[available]))
            )
        previous = corrupt[ordinal].copy(); previous_mask = corrupt_mask[ordinal].copy()

    def metrics(scores: np.ndarray) -> dict[str, Any]:
        delays = []
        for row in intervals:
            detected = np.flatnonzero(scores[row["start"] : row["stop"], row["node"]] >= threshold)
            delays.append(int(detected[0]) if len(detected) else interval_steps + 1)
        return {
            "auprc": _average_precision(labels.ravel(), scores.ravel()),
            "threshold_train_99pct": threshold,
            "mean_detection_delay_windows": float(np.mean(delays)),
            "censored_intervals": int(np.sum(np.asarray(delays) > interval_steps)),
            "interval_delays": delays,
        }

    return {
        "schema": "autorole.p1_task_b_fault_screen",
        "schema_version": 1,
        "dataset_id": dataset_id,
        "steps": len(indices),
        "full_node_step_denominator": int(labels.size),
        "fault_node_steps": int(labels.sum()),
        "fault_generation": intervals,
        "local_train_residual": metrics(local_scores),
        "causal_peer_previous_step_residual": metrics(causal_scores),
        "claim_boundary": "offline train-scaled diagnostic only; no fault-aware control or recovery claim",
    }


__all__ = ["FAULT_TYPES", "run_task_b_fault_screen"]
