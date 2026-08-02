"""Train-only causal regression probe for incremental neighbor information."""

from __future__ import annotations

from statistics import fmean

import numpy as np

from autorole.data.types import SensorGraphData, validated_split_info
from autorole.data.virtual_views import causal_time_groups


def _incoming_sources(data: SensorGraphData) -> list[np.ndarray]:
    if data.edge_index is None or not np.asarray(data.edge_index).size:
        raise ValueError("neighbor regression requires a non-empty directed graph")
    incoming = [[] for _ in data.node_ids]
    for source, destination in np.asarray(data.edge_index, dtype=np.int64).T:
        if not 0 <= source < len(incoming) or not 0 <= destination < len(incoming):
            raise ValueError("neighbor regression graph contains an invalid node")
        incoming[int(destination)].append(int(source))
    if not any(incoming):
        raise ValueError("neighbor regression graph has no incoming sources")
    return [np.asarray(sources, dtype=np.int64) for sources in incoming]


def _causal_arrays(
    data: SensorGraphData,
    indices: np.ndarray,
    channel: int,
    incoming: list[np.ndarray],
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(data.x[..., channel], dtype=np.float64)
    observed = np.asarray(data.mask[..., channel] > 0)
    selected = np.asarray(indices, dtype=np.int64)
    membership = np.zeros(data.x.shape[0], dtype=bool)
    membership[selected] = True
    safe = (selected > 0) & membership[np.maximum(selected - 1, 0)]
    safe &= groups[selected] == groups[np.maximum(selected - 1, 0)]
    target = np.full((len(selected), len(incoming)), np.nan, dtype=np.float64)
    local_history = np.full_like(target, np.nan)
    neighbor_history = np.full_like(target, np.nan)
    safe_rows = np.flatnonzero(safe)
    current = selected[safe_rows]
    previous = current - 1
    for destination, sources in enumerate(incoming):
        if not len(sources):
            continue
        target_valid = observed[current, destination]
        local_valid = observed[previous, destination]
        source_valid = observed[previous[:, None], sources[None, :]]
        source_count = source_valid.sum(axis=1)
        common = target_valid & local_valid & (source_count > 0)
        rows = safe_rows[common]
        target[rows, destination] = values[current[common], destination]
        local_history[rows, destination] = values[previous[common], destination]
        neighbor_values = values[previous[:, None], sources[None, :]]
        neighbor_mean = np.divide(
            np.where(source_valid, neighbor_values, 0.0).sum(axis=1),
            source_count,
            out=np.zeros(len(previous), dtype=np.float64),
            where=source_count > 0,
        )
        neighbor_history[rows, destination] = neighbor_mean[common]
    return target, local_history, neighbor_history


def _fit(features: np.ndarray, target: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(features)), features])
    coefficients, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    if not np.isfinite(coefficients).all():
        raise ValueError("neighbor regression produced non-finite coefficients")
    return coefficients


def _predict(features: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(features)), features]) @ coefficients


def _metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    residual = np.asarray(prediction) - np.asarray(target)
    mse = float(np.mean(np.square(residual)))
    variance = float(np.var(target))
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1.0 - mse / variance) if variance > 0.0 else 0.0,
    }


def audit_causal_neighbor_regression(
    data: SensorGraphData,
    *,
    channel: int = 0,
    min_train_samples: int = 32,
    min_val_samples: int = 16,
    min_incremental_rmse_reduction: float = 0.01,
    min_improved_node_fraction: float = 2 / 3,
) -> dict:
    """Fit on train and test neighbor value beyond local history on validation."""

    if data.split is None:
        raise ValueError("neighbor regression requires train/val/test splits")
    if channel < 0:
        channel += int(data.x.shape[2])
    if not 0 <= channel < data.x.shape[2]:
        raise ValueError("neighbor regression channel is out of range")
    if min_train_samples <= 2 or min_val_samples <= 0:
        raise ValueError("neighbor regression sample thresholds are invalid")
    if not 0.0 <= min_incremental_rmse_reduction < 1.0:
        raise ValueError("incremental RMSE threshold must be in [0, 1)")
    if not 0.0 < min_improved_node_fraction <= 1.0:
        raise ValueError("improved-node fraction threshold must be in (0, 1]")
    split = validated_split_info(data.split, data.x.shape[0])
    groups = causal_time_groups(data)
    incoming = _incoming_sources(data)
    train = _causal_arrays(data, split.train, channel, incoming, groups)
    validation = _causal_arrays(data, split.val, channel, incoming, groups)
    rows = []
    aggregate = {name: [] for name in ("target", "mean", "local", "neighbor", "combined")}
    for node in range(len(data.node_ids)):
        train_target, train_local, train_neighbor = (values[:, node] for values in train)
        val_target, val_local, val_neighbor = (values[:, node] for values in validation)
        train_valid = np.isfinite(train_target + train_local + train_neighbor)
        val_valid = np.isfinite(val_target + val_local + val_neighbor)
        if train_valid.sum() < min_train_samples or val_valid.sum() < min_val_samples:
            continue
        train_y = train_target[train_valid]
        train_local_x = train_local[train_valid, None]
        train_neighbor_x = train_neighbor[train_valid, None]
        local_coefficients = _fit(train_local_x, train_y)
        neighbor_coefficients = _fit(train_neighbor_x, train_y)
        combined_coefficients = _fit(
            np.column_stack([train_local_x, train_neighbor_x]), train_y
        )
        val_y = val_target[val_valid]
        val_local_x = val_local[val_valid, None]
        val_neighbor_x = val_neighbor[val_valid, None]
        predictions = {
            "mean": np.full(len(val_y), float(np.mean(train_y))),
            "local": _predict(val_local_x, local_coefficients),
            "neighbor": _predict(val_neighbor_x, neighbor_coefficients),
            "combined": _predict(
                np.column_stack([val_local_x, val_neighbor_x]),
                combined_coefficients,
            ),
        }
        metrics = {name: _metrics(value, val_y) for name, value in predictions.items()}
        local_rmse = metrics["local"]["rmse"]
        reduction = (
            (local_rmse - metrics["combined"]["rmse"]) / local_rmse
            if local_rmse > 0.0
            else 0.0
        )
        rows.append(
            {
                "node": node,
                "node_id": str(data.node_ids[node]),
                "train_samples": int(train_valid.sum()),
                "validation_samples": int(val_valid.sum()),
                "local_coefficients": local_coefficients.tolist(),
                "neighbor_coefficients": neighbor_coefficients.tolist(),
                "combined_coefficients": combined_coefficients.tolist(),
                "metrics": metrics,
                "combined_vs_local_rmse_reduction": float(reduction),
                "neighbor_increment_improves": metrics["combined"]["rmse"] < local_rmse,
            }
        )
        aggregate["target"].append(val_y)
        for name, prediction in predictions.items():
            aggregate[name].append(prediction)
    if not rows:
        raise ValueError("no node meets neighbor regression sample thresholds")
    targets = np.concatenate(aggregate["target"])
    aggregate_metrics = {
        name: _metrics(np.concatenate(aggregate[name]), targets)
        for name in ("mean", "local", "neighbor", "combined")
    }
    local_rmse = aggregate_metrics["local"]["rmse"]
    reduction = (
        (local_rmse - aggregate_metrics["combined"]["rmse"]) / local_rmse
        if local_rmse > 0.0
        else 0.0
    )
    improved_fraction = fmean(row["neighbor_increment_improves"] for row in rows)
    passed = (
        reduction >= min_incremental_rmse_reduction
        and improved_fraction >= min_improved_node_fraction
    )
    return {
        "schema": "autorole.causal-neighbor-regression.v1",
        "fit_split": "train",
        "evaluation_split": "val",
        "held_out_test_consulted": False,
        "channel": int(channel),
        "channel_name": str(data.channel_names[channel]),
        "feature_contract": (
            "previous_local_value_plus_previous_incoming_neighbor_mean_only"
        ),
        "target_contract": "current_local_value_hidden_from_predictors",
        "graph_provenance": data.metadata.get("graph_provenance"),
        "topology_claim": data.metadata.get("topology_claim"),
        "evaluated_nodes": len(rows),
        "excluded_nodes_without_samples": [
            node for node in range(len(data.node_ids)) if node not in {row["node"] for row in rows}
        ],
        "validation_samples": int(len(targets)),
        "aggregate_metrics": aggregate_metrics,
        "combined_vs_local_rmse_reduction": float(reduction),
        "improved_node_fraction": float(improved_fraction),
        "decision": {
            "passes_incremental_neighbor_gate": bool(passed),
            "min_incremental_rmse_reduction": float(min_incremental_rmse_reduction),
            "min_improved_node_fraction": float(min_improved_node_fraction),
            "action": (
                "allow_bounded_neighbor_reconstruction_training"
                if passed
                else "stop_or_redesign_virtual_propagation"
            ),
        },
        "nodes": rows,
    }


__all__ = ["audit_causal_neighbor_regression"]
