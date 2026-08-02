from __future__ import annotations

import numpy as np

from autorole.data.types import SensorGraphData
from autorole.metrics import mae, rmse
from autorole.tasks.event_detection import (
    centralized_spatial_event_score,
    event_detection_metrics,
    local_event_score,
)
from autorole.tasks.masked_reconstruction import make_masked_reconstruction


def _neighbors(data: SensorGraphData) -> list[list[int]]:
    out = [[] for _ in data.node_ids]
    if data.edge_index is not None:
        for source, destination in data.edge_index.T:
            out[int(destination)].append(int(source))
    return out


def graph_interpolation(data: SensorGraphData) -> np.ndarray:
    pred = data.x.copy()
    neigh = _neighbors(data)
    for n, ids in enumerate(neigh):
        if not ids:
            continue
        neighbor_mean = data.x[:, ids, :].mean(axis=1)
        missing = data.mask[:, n, :] <= 0
        pred[:, n, :] = np.where(missing, neighbor_mean, pred[:, n, :])
    return pred


def temporal_only(data: SensorGraphData) -> np.ndarray:
    pred = data.x.copy()
    for t in range(1, data.x.shape[0]):
        missing = data.mask[t] <= 0
        pred[t] = np.where(missing, pred[t - 1], pred[t])
    return pred


def gossip_consensus(values: np.ndarray, data: SensorGraphData, rounds: int = 2) -> np.ndarray:
    out = values.astype(np.float32).copy()
    neigh = _neighbors(data)
    for _ in range(rounds):
        nxt = out.copy()
        for n, ids in enumerate(neigh):
            if ids:
                nxt[:, n] = 0.5 * out[:, n] + 0.5 * out[:, ids].mean(axis=1)
        out = nxt
    return out


def evaluate_baselines(data: SensorGraphData, task: str = "masked_reconstruction", max_batches: int | None = None) -> dict:
    t = min(data.x.shape[0], int(max_batches or data.x.shape[0]))
    sub = SensorGraphData(
        x=data.x[:t],
        mask=data.mask[:t],
        timestamps=data.timestamps[:t],
        node_ids=data.node_ids,
        channel_names=data.channel_names,
        coords=data.coords,
        edge_index=data.edge_index,
        edge_weight=data.edge_weight,
        labels={k: v[:t] for k, v in data.labels.items() if hasattr(v, "__getitem__")},
        metadata=data.metadata,
    )
    results: dict[str, dict] = {}
    if task in {"masked_reconstruction", "reconstruction"}:
        sample = make_masked_reconstruction(sub, mask_ratio=0.2, seed=0)
        masked = SensorGraphData(
            x=sample["input"],
            mask=sample["input_mask"],
            timestamps=sub.timestamps,
            node_ids=sub.node_ids,
            channel_names=sub.channel_names,
            coords=sub.coords,
            edge_index=sub.edge_index,
            edge_weight=sub.edge_weight,
            metadata=sub.metadata,
        )
        target = sample["target"]
        task_mask = sample["target_mask"]
        interp = graph_interpolation(masked)
        temp = temporal_only(masked)
        results["graph_interpolation"] = {
            "mae": mae(interp, target, task_mask),
            "rmse": rmse(interp, target, task_mask),
        }
        results["temporal_only"] = {
            "mae": mae(temp, target, task_mask),
            "rmse": rmse(temp, target, task_mask),
        }
        results["local_only"] = {
            "mae": mae(masked.x, target, task_mask),
            "rmse": rmse(masked.x, target, task_mask),
        }
    else:
        labels = sub.labels.get("event")
        score = local_event_score(sub.x)
        if labels is not None:
            results["local_only"] = event_detection_metrics(score, labels)
            results["gossip_consensus"] = event_detection_metrics(gossip_consensus(score, sub), labels)
            results["centralized_spatial"] = event_detection_metrics(
                centralized_spatial_event_score(sub.x), labels
            )
    n = len(sub.node_ids)
    rng = np.random.default_rng(0)
    results["fixed_duty_cycle"] = {"awake_ratio": float(((np.arange(n) % 4) != 0).mean())}
    results["random_roles"] = {"awake_ratio": float((rng.integers(0, 5, size=n) != 0).mean())}
    results["autorole_no_roles"] = {"awake_ratio": 1.0}
    results["centralized_oracle"] = {"note": "smoke upper bound placeholder", "nodes": n}
    return results
