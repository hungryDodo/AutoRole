"""Train/validation-only probes for deployable event-input invariances."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from autorole.data.types import SensorGraphData
from autorole.metrics import binary_metrics


def _event_channel(data: SensorGraphData, requested: int | None) -> int:
    channels = int(data.x.shape[-1])
    value = requested
    if value is None:
        injection = data.metadata.get("event_injection", {})
        value = injection.get("channel") if isinstance(injection, dict) else None
    if value is None:
        raise ValueError("event channel is absent from provenance; provide it explicitly")
    value = int(value)
    if value < 0:
        value += channels
    if value < 0 or value >= channels:
        raise ValueError("event channel is out of range")
    return value


def _score_metrics(score: np.ndarray, target: np.ndarray, observed: np.ndarray) -> dict:
    def summarize(values: np.ndarray, labels: np.ndarray) -> dict:
        labels = np.asarray(labels, dtype=np.float32)
        if not labels.size or not labels.any() or labels.all():
            return {
                "elements": int(labels.size),
                "positive_rate": float(labels.mean()) if labels.size else None,
                "auprc": None,
                "auroc": None,
            }
        metrics = binary_metrics(values, labels)
        return {
            "elements": int(labels.size),
            "positive_rate": float(labels.mean()),
            "auprc": float(metrics["auprc"]),
            "auroc": float(metrics["auroc"]),
        }

    observed = np.asarray(observed, dtype=bool)
    return {
        "all_targets": summarize(score, target),
        "observed_signal_only": summarize(score[observed], target[observed]),
        "signal_observation_rate": float(observed.mean()),
    }


def _causal_local(
    values: np.ndarray,
    observed: np.ndarray,
    indices: np.ndarray,
    resets: set[int],
    *,
    alpha: float | None,
) -> np.ndarray:
    score = np.zeros_like(values, dtype=np.float32)
    state = np.zeros(values.shape[1], dtype=np.float32)
    initialized = np.zeros(values.shape[1], dtype=bool)
    previous = None
    for offset, raw_index in enumerate(indices):
        index = int(raw_index)
        if previous is None or index != previous + 1 or index in resets:
            state.fill(0.0)
            initialized.fill(False)
        valid = observed[offset]
        active = valid & initialized
        score[offset, active] = values[offset, active] - state[active]
        if alpha is None:
            state[valid] = values[offset, valid]
        else:
            fresh = valid & ~initialized
            state[fresh] = values[offset, fresh]
            active = valid & initialized
            state[active] = (
                (1.0 - alpha) * state[active] + alpha * values[offset, active]
            )
        initialized[valid] = True
        previous = index
    return score


def _one_hop_scores(
    values: np.ndarray, observed: np.ndarray, edge_index: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    node_count = values.shape[1]
    incoming = [[] for _ in range(node_count)]
    for source, destination in np.asarray(edge_index, dtype=np.int64).T:
        incoming[int(destination)].append(int(source))
    neighbor_mean = np.zeros_like(values, dtype=np.float32)
    residual = np.zeros_like(values, dtype=np.float32)
    for destination, sources in enumerate(incoming):
        if not sources:
            continue
        selected = np.asarray(sources, dtype=np.int64)
        valid = observed[:, selected]
        count = valid.sum(axis=1)
        mean = np.divide(
            np.where(valid, values[:, selected], 0.0).sum(axis=1),
            count,
            out=np.zeros(values.shape[0], dtype=np.float32),
            where=count > 0,
        )
        neighbor_mean[:, destination] = mean
        usable = observed[:, destination] & (count > 0)
        residual[usable, destination] = values[usable, destination] - mean[usable]
    return neighbor_mean, residual


def audit_event_feature_invariance(
    data: SensorGraphData,
    *,
    channel: int | None = None,
    ema_alphas: Iterable[float] = (0.001, 0.01, 0.05, 0.2),
) -> dict:
    """Compare local/one-hop probes without consulting the held-out test split."""

    if data.split is None or "event" not in data.labels:
        raise ValueError("event probes require explicit splits and an event label")
    selected_channel = _event_channel(data, channel)
    alphas = tuple(float(value) for value in ema_alphas)
    if not alphas or len(set(alphas)) != len(alphas) or any(
        not 0.0 < value <= 1.0 for value in alphas
    ):
        raise ValueError("EMA alphas must be unique values in (0, 1]")
    indices_by_split = {
        name: np.asarray(getattr(data.split, name), dtype=np.int64)
        for name in ("train", "val")
    }
    if any(indices.ndim != 1 or not indices.size for indices in indices_by_split.values()):
        raise ValueError("event probes require non-empty train and validation splits")
    labels = np.asarray(data.labels["event"], dtype=np.float32)
    if labels.shape != data.x.shape[:2]:
        raise ValueError("event labels must have shape [time, nodes]")
    resets = {int(value) for value in data.metadata.get("sequence_reset_indices", ())}
    train = indices_by_split["train"]
    train_values = np.asarray(data.x[train, :, selected_channel], dtype=np.float32)
    train_observed = np.asarray(data.mask[train, :, selected_channel] > 0)
    count = train_observed.sum(axis=0)
    train_node_mean = np.divide(
        np.where(train_observed, train_values, 0.0).sum(axis=0),
        count,
        out=np.zeros(data.x.shape[1], dtype=np.float32),
        where=count > 0,
    )
    candidates: dict[str, dict] = {}

    def add(name: str, scope: str, scores: dict[str, np.ndarray]) -> None:
        candidates[name] = {
            "information_scope": scope,
            **{
                split: _score_metrics(
                    score,
                    labels[indices_by_split[split]],
                    data.mask[indices_by_split[split], :, selected_channel] > 0,
                )
                for split, score in scores.items()
            },
        }

    split_values = {}
    split_observed = {}
    for name, indices in indices_by_split.items():
        split_values[name] = np.asarray(
            data.x[indices, :, selected_channel], dtype=np.float32
        )
        split_observed[name] = np.asarray(
            data.mask[indices, :, selected_channel] > 0
        )
    add(
        "local_absolute",
        "local_current",
        {
            name: np.where(split_observed[name], values, 0.0)
            for name, values in split_values.items()
        },
    )
    add(
        "local_train_node_center",
        "local_current_plus_train_fitted_node_constant",
        {
            name: np.where(split_observed[name], values - train_node_mean, 0.0)
            for name, values in split_values.items()
        },
    )
    for alpha in alphas:
        add(
            f"local_ema_residual_{alpha:g}",
            "local_causal_history",
            {
                name: _causal_local(
                    split_values[name],
                    split_observed[name],
                    indices,
                    resets,
                    alpha=alpha,
                )
                for name, indices in indices_by_split.items()
            },
        )
    add(
        "local_last_delta",
        "local_causal_history",
        {
            name: _causal_local(
                split_values[name], split_observed[name], indices, resets, alpha=None
            )
            for name, indices in indices_by_split.items()
        },
    )
    if data.edge_index is not None and np.asarray(data.edge_index).size:
        hop = {
            name: _one_hop_scores(
                split_values[name], split_observed[name], data.edge_index
            )
            for name in indices_by_split
        }
        add("one_hop_mean", "one_hop_current", {name: row[0] for name, row in hop.items()})
        add(
            "one_hop_residual",
            "local_plus_one_hop_current",
            {name: row[1] for name, row in hop.items()},
        )
    common_residual = {}
    for name, values in split_values.items():
        observed = split_observed[name]
        count = observed.sum(axis=1)
        mean = np.divide(
            np.where(observed, values, 0.0).sum(axis=1),
            count,
            out=np.zeros(values.shape[0], dtype=np.float32),
            where=count > 0,
        )
        common_residual[name] = np.where(observed, values - mean[:, None], 0.0)
    add("centralized_all_node_residual", "centralized_current_oracle", common_residual)
    return {
        "schema": "autorole.event-feature-invariance.v1",
        "split_scope": ["train", "val"],
        "held_out_test_consulted": False,
        "event_channel": selected_channel,
        "event_channel_name": str(data.channel_names[selected_channel]),
        "event_channel_provenance": data.metadata.get("event_injection"),
        "candidates": candidates,
    }


__all__ = ["audit_event_feature_invariance"]
