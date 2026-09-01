"""Leakage-safe compact profiles and bounded fixed probes for P1."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from autorole.data.flocklab_link_quality import FlockLabLinkProfile
from autorole.data.types import SensorGraphData, validated_split_info


def _digest_indices(values: np.ndarray) -> str:
    array = np.asarray(values, dtype="<i8")
    return hashlib.sha256(array.tobytes()).hexdigest()


def _sample(indices: np.ndarray, limit: int = 4096) -> np.ndarray:
    if len(indices) <= limit:
        return indices
    positions = np.linspace(0, len(indices) - 1, limit, dtype=np.int64)
    return indices[positions]


def _masked_values(data: SensorGraphData, indices: np.ndarray, channel: int) -> np.ndarray:
    values = data.x[indices, :, channel]
    observed = data.mask[indices, :, channel].astype(bool)
    return values[observed].astype(np.float64)


def _stats(values: np.ndarray) -> tuple[float | None, float | None]:
    if not len(values):
        return None, None
    return float(np.mean(values)), float(np.std(values))


def _lag_one(data: SensorGraphData, channel: int) -> float | None:
    reset = set(int(value) for value in data.metadata.get("sequence_reset_indices", [0]))
    correlations: list[float] = []
    for node in range(data.x.shape[1]):
        valid = (
            data.mask[:-1, node, channel].astype(bool)
            & data.mask[1:, node, channel].astype(bool)
        )
        for value in reset:
            if value > 0 and value - 1 < len(valid):
                valid[value - 1] = False
        left, right = data.x[:-1, node, channel][valid], data.x[1:, node, channel][valid]
        if len(left) >= 3 and np.std(left) > 0 and np.std(right) > 0:
            correlations.append(float(np.corrcoef(left, right)[0, 1]))
    return float(np.mean(correlations)) if correlations else None


def _spatial_correlation(data: SensorGraphData, indices: np.ndarray, channel: int) -> dict[str, Any]:
    sample = _sample(indices)
    values = data.x[sample, :, channel].astype(np.float64)
    observed = data.mask[sample, :, channel].astype(bool)
    pair_corr: list[float] = []
    pair_distance: list[float] = []
    for left in range(values.shape[1]):
        for right in range(left + 1, values.shape[1]):
            valid = observed[:, left] & observed[:, right]
            if valid.sum() < 3:
                continue
            lhs, rhs = values[valid, left], values[valid, right]
            if np.std(lhs) == 0 or np.std(rhs) == 0:
                continue
            pair_corr.append(float(np.corrcoef(lhs, rhs)[0, 1]))
            if data.coords is not None:
                pair_distance.append(
                    float(np.linalg.norm(data.coords[left, :2] - data.coords[right, :2]))
                )
    result: dict[str, Any] = {
        "pair_count": len(pair_corr),
        "mean_correlation": float(np.mean(pair_corr)) if pair_corr else None,
        "mean_absolute_correlation": float(np.mean(np.abs(pair_corr))) if pair_corr else None,
    }
    if pair_distance and np.std(pair_distance) > 0 and np.std(pair_corr) > 0:
        result["distance_vs_correlation"] = float(
            np.corrcoef(pair_distance, pair_corr)[0, 1]
        )
    else:
        result["distance_vs_correlation"] = None
    return result


def profile_sensor_graph(dataset_id: str, data: SensorGraphData) -> dict[str, Any]:
    split = validated_split_info(data.split, len(data.x))
    if data.normalization is None:
        data.fit_normalization(method="q7_robust_symmetric")
    channels: list[dict[str, Any]] = []
    for channel, name in enumerate(data.channel_names):
        train_mean, train_std = _stats(_masked_values(data, split.train, channel))
        val_mean, val_std = _stats(_masked_values(data, split.val, channel))
        test_mean, test_std = _stats(_masked_values(data, split.test, channel))
        channels.append(
            {
                "channel": name,
                "observed_fraction": float(np.mean(data.mask[:, :, channel])),
                "train_mean": train_mean,
                "train_std": train_std,
                "val_mean": val_mean,
                "val_std": val_std,
                "test_mean": test_mean,
                "test_std": test_std,
                "test_mean_shift_train_std": (
                    abs(float(test_mean) - float(train_mean)) / max(float(train_std), 1e-12)
                    if None not in (test_mean, train_mean, train_std)
                    else None
                ),
                "lag1_correlation": _lag_one(data, channel),
                "spatial": _spatial_correlation(data, split.train, channel),
            }
        )
    label_summary: dict[str, Any] = {}
    for name, values in data.labels.items():
        array = np.asarray(values)
        if array.ndim == 1 and len(array) == len(data.x) and (
            np.issubdtype(array.dtype, np.integer) or len(np.unique(array)) <= 50
        ):
            unique, counts = np.unique(array, return_counts=True)
            label_summary[name] = {
                str(value.item() if hasattr(value, "item") else value): int(count)
                for value, count in zip(unique, counts, strict=True)
            }
    return {
        "schema": "autorole.p1_dataset_profile",
        "schema_version": 1,
        "dataset_id": dataset_id,
        "shape": list(data.x.shape),
        "node_count": len(data.node_ids),
        "channel_count": len(data.channel_names),
        "observed_fraction": float(np.mean(data.mask)),
        "coordinate_presence": data.coords is not None,
        "graph_semantics": data.metadata.get("topology_claim", data.metadata.get("graph_provenance")),
        "split": {
            name: {"count": int(len(getattr(split, name))), "sha256": _digest_indices(getattr(split, name))}
            for name in ("train", "val", "test")
        },
        "normalization": dict(data.normalization.contract),
        "source": data.metadata.get("source", {}),
        "sequence_reset_indices": list(data.metadata.get("sequence_reset_indices", [0])),
        "channels": channels,
        "labels": label_summary,
        "claim_boundary": {
            "g_sense": "native coordinates/body positions only where declared",
            "g_radio": "absent unless the source directly measures links",
            "g_interact": "absent in raw data",
        },
    }


def profile_flocklab(data: FlockLabLinkProfile) -> dict[str, Any]:
    groups: list[dict[str, Any]] = []
    for month in sorted(set(data.month.tolist())):
        for platform in sorted(set(data.platform[data.month == month].tolist())):
            select = (data.month == month) & (data.platform == platform)
            prr = data.prr[select]
            groups.append(
                {
                    "month": month,
                    "platform": platform,
                    "rows": int(select.sum()),
                    "mean_prr": float(np.mean(prr)),
                    "zero_prr_fraction": float(np.mean(prr == 0)),
                    "perfect_prr_fraction": float(np.mean(prr == 1)),
                }
            )
    lookup = {
        (int(test), str(platform), int(channel), int(power), int(receiver), int(sender)): float(prr)
        for test, platform, channel, power, sender, receiver, prr in zip(
            data.test_number,
            data.platform,
            data.rf_channel,
            data.tx_power_dbm,
            data.sender_id,
            data.receiver_id,
            data.prr,
            strict=True,
        )
    }
    asymmetry = []
    for test, platform, channel, power, sender, receiver, prr in zip(
        data.test_number,
        data.platform,
        data.rf_channel,
        data.tx_power_dbm,
        data.sender_id,
        data.receiver_id,
        data.prr,
        strict=True,
    ):
        reverse = lookup.get((int(test), str(platform), int(channel), int(power), int(sender), int(receiver)))
        if reverse is not None and int(sender) < int(receiver):
            asymmetry.append(abs(float(prr) - reverse))
    return {
        "schema": "autorole.p1_link_profile",
        "schema_version": 1,
        "dataset_id": "flocklab_link_quality",
        "rows": len(data.prr),
        "mean_prr": float(np.mean(data.prr)),
        "prr_std": float(np.std(data.prr)),
        "directed_reverse_pairs": len(asymmetry),
        "mean_absolute_asymmetry": float(np.mean(asymmetry)) if asymmetry else None,
        "groups": groups,
        "metadata": data.metadata,
        "claim_boundary": "real FlockLab directed link variability; not nRF52840 BLE or energy evidence",
    }


def _window_rows(
    data: SensorGraphData, window: int, label_name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if label_name not in data.labels:
        raise ValueError("fixed probe requires an activity label")
    reset = list(data.metadata.get("sequence_reset_indices", [0])) + [len(data.x)]
    split_owner = np.full(len(data.x), -1, dtype=np.int8)
    split = validated_split_info(data.split, len(data.x))
    for owner, indices in enumerate((split.train, split.val, split.test)):
        split_owner[indices] = owner
    features, labels, owners = [], [], []
    for start, stop in zip(reset[:-1], reset[1:], strict=True):
        for left in range(int(start), int(stop) - window + 1, window):
            right = left + window
            if split_owner[left] < 0 or not np.all(split_owner[left:right] == split_owner[left]):
                continue
            values = data.x[left:right]
            observed = data.mask[left:right].astype(bool)
            count = observed.sum(axis=0)
            mean = np.divide((values * observed).sum(axis=0), count, out=np.zeros_like(count, dtype=np.float64), where=count > 0)
            variance = np.divide(
                (((values - mean) ** 2) * observed).sum(axis=0),
                count,
                out=np.zeros_like(count, dtype=np.float64),
                where=count > 0,
            )
            feature = np.concatenate((mean.ravel(), np.sqrt(variance).ravel(), (count / window).ravel()))
            raw_labels = np.asarray(data.labels[label_name])[left:right].astype(np.int64)
            unique, counts = np.unique(raw_labels, return_counts=True)
            features.append(feature)
            labels.append(int(unique[np.argmax(counts)]))
            owners.append(int(split_owner[left]))
    return np.asarray(features), np.asarray(labels), np.asarray(owners)


def fixed_linear_probe(
    data: SensorGraphData,
    *,
    window: int = 32,
    ridge: float = 1e-2,
    label_name: str | None = None,
) -> dict[str, Any]:
    selected_label = label_name or (
        "activity" if "activity" in data.labels else "Locomotion"
    )
    features, labels, owners = _window_rows(data, window, selected_label)
    train, val, test = (owners == value for value in range(3))
    if min(train.sum(), val.sum(), test.sum()) == 0:
        raise ValueError("fixed probe has an empty split")
    mean, std = features[train].mean(axis=0), features[train].std(axis=0) + 1e-6
    normalized = (features - mean) / std
    classes = np.unique(labels[train])
    design = np.column_stack((np.ones(train.sum()), normalized[train]))
    target = (labels[train, None] == classes[None, :]).astype(np.float64)
    penalty = ridge * np.eye(design.shape[1]); penalty[0, 0] = 0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ target)

    def score(select: np.ndarray) -> dict[str, float]:
        predicted = classes[np.argmax(np.column_stack((np.ones(select.sum()), normalized[select])) @ weights, axis=1)]
        actual = labels[select]
        actual_classes = np.unique(actual)
        recalls = [float(np.mean(predicted[actual == value] == value)) for value in actual_classes]
        majority = int(np.max(np.unique(labels[train], return_counts=True)[1])) / int(train.sum())
        train_values, train_counts = np.unique(labels[train], return_counts=True)
        majority_class = train_values[np.argmax(train_counts)]
        majority_macro = (
            1.0 / len(actual_classes) if majority_class in actual_classes else 0.0
        )
        return {
            "accuracy": float(np.mean(predicted == actual)),
            "macro_recall": float(np.mean(recalls)),
            "train_majority_accuracy": majority,
            "train_majority_macro_recall": majority_macro,
        }

    return {
        "schema": "autorole.p1_fixed_linear_probe",
        "target_label": selected_label,
        "window_rows": window,
        "feature_count": int(features.shape[1]),
        "train_windows": int(train.sum()),
        "val_windows": int(val.sum()),
        "test_windows": int(test.sum()),
        "train_classes": classes.tolist(),
        "validation": score(val),
        "test": score(test),
        "claim_boundary": "fixed closed-form ridge probe; not representation training or transfer evidence",
    }


def write_profile(profile: dict[str, Any], output_dir: str | Path) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "profile.json").write_text(
        json.dumps(profile, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    channels = profile.get("channels", [])
    if channels:
        with (destination / "channels.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[key for key in channels[0] if key != "spatial"])
            writer.writeheader()
            writer.writerows({key: value for key, value in row.items() if key != "spatial"} for row in channels)
        names = [row["channel"] for row in channels]
        observed = [row["observed_fraction"] for row in channels]
        shifts = [row["test_mean_shift_train_std"] or 0.0 for row in channels]
        figure, axes = plt.subplots(1, 2, figsize=(8, 3))
        axes[0].bar(names, observed); axes[0].set_title("Observed fraction"); axes[0].tick_params(axis="x", rotation=60)
        axes[1].bar(names, shifts); axes[1].set_title("Test mean shift / train std"); axes[1].tick_params(axis="x", rotation=60)
        figure.tight_layout(); figure.savefig(destination / "profile.svg"); plt.close(figure)
    elif profile.get("groups"):
        groups = profile["groups"]
        labels = [f"{row['month']}\n{row['platform']}" for row in groups]
        values = [row["mean_prr"] for row in groups]
        figure, axis = plt.subplots(figsize=(8, 3))
        axis.bar(labels, values); axis.set_ylim(0, 1); axis.set_ylabel("Mean PRR")
        axis.set_title("Consumed FlockLab link profile")
        figure.tight_layout(); figure.savefig(destination / "profile.svg"); plt.close(figure)


__all__ = ["fixed_linear_probe", "profile_flocklab", "profile_sensor_graph", "write_profile"]
