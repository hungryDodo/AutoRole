"""Validation-only signal holdout probe for neighbor-dependent event tasks."""

from __future__ import annotations

from statistics import fmean, pstdev
from typing import Iterable

import numpy as np

from autorole.data.types import SensorGraphData
from autorole.metrics import binary_metrics


def _event_channel(data: SensorGraphData, requested: int | None) -> int:
    if requested is not None:
        channel = int(requested)
        if channel < 0:
            channel += int(data.x.shape[-1])
        if channel < 0 or channel >= data.x.shape[-1]:
            raise ValueError("requested holdout channel is out of range")
        return channel
    injection = data.metadata.get("event_injection")
    if not isinstance(injection, dict) or "channel" not in injection:
        raise ValueError("neighbor holdout requires event-channel provenance")
    channel = int(injection["channel"])
    if channel < 0:
        channel += int(data.x.shape[-1])
    if channel < 0 or channel >= data.x.shape[-1]:
        raise ValueError("event-channel provenance is out of range")
    return channel


def _incoming_sources(data: SensorGraphData) -> list[np.ndarray]:
    if data.edge_index is None or not np.asarray(data.edge_index).size:
        raise ValueError("neighbor holdout requires a non-empty directed graph")
    incoming = [[] for _ in data.node_ids]
    for source, destination in np.asarray(data.edge_index, dtype=np.int64).T:
        incoming[int(destination)].append(int(source))
    if any(not sources for sources in incoming):
        raise ValueError("every held-out node must have at least one incoming neighbor")
    return [np.asarray(sources, dtype=np.int64) for sources in incoming]


def _summary(values: list[float]) -> dict[str, float]:
    return {"mean": fmean(values), "std": pstdev(values)}


def _ap_gain(auprc: float, prevalence: float) -> tuple[float, float]:
    """Return absolute and chance-to-perfect normalized AP gain."""

    gain = float(auprc - prevalence)
    remaining = 1.0 - float(prevalence)
    normalized = gain / remaining if remaining > 0.0 else 0.0
    return gain, normalized


def audit_neighbor_signal_holdout(
    data: SensorGraphData,
    *,
    fractions: Iterable[float] = (0.25, 0.5),
    seeds: Iterable[int] = (7, 13, 23),
    horizon: int = 8,
    channel: int | None = None,
) -> dict:
    """Rotate hidden local channels and score one-hop recovery on validation only."""

    if data.split is None or "event" not in data.labels:
        raise ValueError("neighbor holdout requires splits and event labels")
    indices = np.asarray(data.split.val, dtype=np.int64)
    if indices.ndim != 1 or not indices.size:
        raise ValueError("neighbor holdout requires a non-empty validation split")
    if horizon <= 0:
        raise ValueError("neighbor holdout horizon must be positive")
    selected_fractions = tuple(float(value) for value in fractions)
    selected_seeds = tuple(int(value) for value in seeds)
    if (
        not selected_fractions
        or len(set(selected_fractions)) != len(selected_fractions)
        or any(not 0.0 < value < 1.0 for value in selected_fractions)
    ):
        raise ValueError("holdout fractions must be unique values in (0, 1)")
    if not selected_seeds or len(set(selected_seeds)) != len(selected_seeds):
        raise ValueError("holdout seeds must be non-empty and unique")
    channel = _event_channel(data, channel)
    incoming = _incoming_sources(data)
    values = np.asarray(data.x[indices, :, channel], dtype=np.float32)
    observed = np.asarray(data.mask[indices, :, channel] > 0)
    target = np.asarray(data.labels["event"][indices], dtype=np.float32)
    if target.shape != values.shape:
        raise ValueError("event labels must have shape [time, nodes]")
    node_count = values.shape[1]
    runs = []
    for fraction in selected_fractions:
        held_count = max(1, int(round(node_count * fraction)))
        for seed in selected_seeds:
            scores = []
            targets = []
            covered = []
            causal_scores = []
            causal_covered = []
            held_node_counts = np.zeros(node_count, dtype=np.int64)
            for block, start in enumerate(range(0, len(indices), horizon)):
                stop = min(start + horizon, len(indices))
                rng = np.random.default_rng(np.random.SeedSequence([seed, block]))
                held = np.sort(rng.choice(node_count, held_count, replace=False))
                held_node_counts[held] += stop - start
                available = observed[start:stop].copy()
                available[:, held] = False
                neighbor_score = np.zeros((stop - start, node_count), dtype=np.float32)
                neighbor_covered = np.zeros((stop - start, node_count), dtype=bool)
                delayed_score = np.zeros_like(neighbor_score)
                delayed_covered = np.zeros_like(neighbor_covered)
                for destination, sources in enumerate(incoming):
                    valid = available[:, sources]
                    count = valid.sum(axis=1)
                    neighbor_score[:, destination] = np.divide(
                        np.where(valid, values[start:stop, sources], 0.0).sum(axis=1),
                        count,
                        out=np.zeros(stop - start, dtype=np.float32),
                        where=count > 0,
                    )
                    neighbor_covered[:, destination] = count > 0
                    delayed_valid = available[:-1, sources]
                    delayed_count = delayed_valid.sum(axis=1)
                    delayed_score[1:, destination] = np.divide(
                        np.where(
                            delayed_valid,
                            values[start : stop - 1, sources],
                            0.0,
                        ).sum(axis=1),
                        delayed_count,
                        out=np.zeros(stop - start - 1, dtype=np.float32),
                        where=delayed_count > 0,
                    )
                    delayed_covered[1:, destination] = delayed_count > 0
                scores.append(neighbor_score[:, held].reshape(-1))
                targets.append(target[start:stop, held].reshape(-1))
                covered.append(neighbor_covered[:, held].reshape(-1))
                causal_scores.append(delayed_score[:, held].reshape(-1))
                causal_covered.append(delayed_covered[:, held].reshape(-1))
            score = np.concatenate(scores)
            labels = np.concatenate(targets)
            coverage = np.concatenate(covered)
            causal_score = np.concatenate(causal_scores)
            causal_coverage = np.concatenate(causal_covered)
            if not labels.any() or labels.all():
                raise ValueError("holdout schedule must contain both event classes")
            one_hop = binary_metrics(score, labels)
            covered_metrics = binary_metrics(score[coverage], labels[coverage])
            causal_metrics = binary_metrics(causal_score, labels)
            local_hidden = binary_metrics(np.zeros_like(score), labels)
            prevalence = float(local_hidden["auprc"])
            one_hop_gain, one_hop_normalized_gain = _ap_gain(
                float(one_hop["auprc"]), prevalence
            )
            causal_gain, causal_normalized_gain = _ap_gain(
                float(causal_metrics["auprc"]), prevalence
            )
            runs.append(
                {
                    "fraction": fraction,
                    "seed": seed,
                    "held_nodes_per_episode": held_count,
                    "elements": int(labels.size),
                    "positive_rate": float(labels.mean()),
                    "neighbor_coverage": float(coverage.mean()),
                    "causal_neighbor_coverage": float(causal_coverage.mean()),
                    "held_node_exposure_min": int(held_node_counts.min()),
                    "held_node_exposure_max": int(held_node_counts.max()),
                    "local_hidden_auprc": float(local_hidden["auprc"]),
                    "one_hop_auprc": float(one_hop["auprc"]),
                    "one_hop_auprc_gain": one_hop_gain,
                    "one_hop_normalized_auprc_gain": one_hop_normalized_gain,
                    "one_hop_covered_auprc": float(covered_metrics["auprc"]),
                    "causal_one_hop_auprc": float(causal_metrics["auprc"]),
                    "causal_one_hop_auprc_gain": causal_gain,
                    "causal_one_hop_normalized_auprc_gain": causal_normalized_gain,
                }
            )
    aggregates = []
    for fraction in selected_fractions:
        selected = [row for row in runs if row["fraction"] == fraction]
        aggregates.append(
            {
                "fraction": fraction,
                "seeds": [row["seed"] for row in selected],
                **{
                    key: _summary([row[key] for row in selected])
                    for key in (
                        "positive_rate",
                        "neighbor_coverage",
                        "causal_neighbor_coverage",
                        "local_hidden_auprc",
                        "one_hop_auprc",
                        "one_hop_auprc_gain",
                        "one_hop_normalized_auprc_gain",
                        "one_hop_covered_auprc",
                        "causal_one_hop_auprc",
                        "causal_one_hop_auprc_gain",
                        "causal_one_hop_normalized_auprc_gain",
                    )
                },
            }
        )
    return {
        "schema": "autorole.neighbor-signal-holdout.v1",
        "split": "val",
        "held_out_test_consulted": False,
        "holdout_schedule": "seeded_node_subset_rotated_every_episode",
        "horizon": int(horizon),
        "event_channel": channel,
        "event_channel_name": str(data.channel_names[channel]),
        "local_information": "held_signal_is_zero_and_unobserved",
        "neighbor_information": "current_observed_incoming_source_mean",
        "causal_neighbor_information": (
            "previous_step_observed_incoming_source_mean_with_zero_episode_start"
        ),
        "aggregates": aggregates,
        "runs": runs,
    }


__all__ = ["audit_neighbor_signal_holdout"]
