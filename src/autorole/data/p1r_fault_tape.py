"""Train-calibrated, arm-independent persistent sensor-fault tapes for P1R."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable

import numpy as np


TUNE_FAULT_FAMILIES = ("bias", "stuck", "noise")
PILOT_FAULT_FAMILIES = ("gain", "drift", "unavailable")
ALL_FAULT_FAMILIES = (*TUNE_FAULT_FAMILIES, *PILOT_FAULT_FAMILIES)


def _seed(*parts: object) -> int:
    payload = "\x1f".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


@dataclass(frozen=True)
class FaultInterval:
    interval_id: int
    node: int
    channel: int
    family: str
    start: int
    stop: int
    recovery_stop: int
    severity_train_scale: float | None

    def __post_init__(self) -> None:
        if (
            self.interval_id < 0
            or self.node < 0
            or self.channel < 0
            or self.family not in ALL_FAULT_FAMILIES
            or not (0 <= self.start < self.stop < self.recovery_stop)
        ):
            raise ValueError("fault interval is invalid")
        if self.family == "unavailable":
            if self.severity_train_scale is not None:
                raise ValueError("unavailable fault cannot have a numeric severity")
        elif (
            not isinstance(self.severity_train_scale, float)
            or not np.isfinite(self.severity_train_scale)
            or self.severity_train_scale <= 0
        ):
            raise ValueError("fault severity must be finite and positive")


@dataclass(frozen=True)
class FaultTape:
    clean_values: np.ndarray
    clean_mask: np.ndarray
    corrupt_values: np.ndarray
    corrupt_mask: np.ndarray
    labels: np.ndarray
    intervals: tuple[FaultInterval, ...]
    tape_sha256: str

    def __post_init__(self) -> None:
        if (
            self.clean_values.ndim != 3
            or self.clean_mask.shape != self.clean_values.shape
            or self.corrupt_values.shape != self.clean_values.shape
            or self.corrupt_mask.shape != self.clean_values.shape
            or self.labels.shape != self.clean_values.shape[:2]
        ):
            raise ValueError("fault tape arrays are inconsistent")
        if not np.all(np.isfinite(self.clean_values)) or not np.all(
            np.isfinite(self.corrupt_values)
        ):
            raise ValueError("fault tape values must be finite")
        if len(self.tape_sha256) != 64:
            raise ValueError("fault tape SHA-256 is invalid")
        if any(row.node >= self.clean_values.shape[1] for row in self.intervals):
            raise ValueError("fault interval node is outside tape")
        if any(row.recovery_stop > len(self.clean_values) for row in self.intervals):
            raise ValueError("fault interval exceeds tape")

    @property
    def steps(self) -> int:
        return int(len(self.clean_values))

    @property
    def node_count(self) -> int:
        return int(self.clean_values.shape[1])


def train_location_scale(
    x: np.ndarray, mask: np.ndarray, train: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit finite per-node/channel location and robust scale on train only."""

    observed = np.asarray(mask[train], dtype=bool)
    values = np.asarray(x[train], dtype=np.float64)
    nodes, channels = x.shape[1:]
    location = np.zeros((nodes, channels), dtype=np.float64)
    scale = np.ones((nodes, channels), dtype=np.float64)
    for node in range(nodes):
        for channel in range(channels):
            sample = values[:, node, channel][observed[:, node, channel]]
            if not len(sample):
                continue
            median = float(np.median(sample))
            robust = float(np.median(np.abs(sample - median)) / 0.6744897501960817)
            fallback = float(np.std(sample))
            location[node, channel] = median
            scale[node, channel] = max(robust, fallback * 0.1, 1e-3)
    if not np.all(np.isfinite(location)) or not np.all(np.isfinite(scale)):
        raise ValueError("train fault calibration is non-finite")
    return location, scale


def _tape_digest(
    clean_values: np.ndarray,
    clean_mask: np.ndarray,
    corrupt_values: np.ndarray,
    corrupt_mask: np.ndarray,
    labels: np.ndarray,
    intervals: tuple[FaultInterval, ...],
) -> str:
    digest = hashlib.sha256()
    for array in (clean_values, clean_mask, corrupt_values, corrupt_mask, labels):
        canonical = np.ascontiguousarray(array)
        digest.update(str(canonical.dtype).encode("ascii"))
        digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
        digest.update(canonical.tobytes())
    payload = [row.__dict__ for row in intervals]
    digest.update(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()


def build_persistent_fault_tape(
    clean_values: np.ndarray,
    clean_mask: np.ndarray,
    location: np.ndarray,
    scale: np.ndarray,
    *,
    families: Iterable[str],
    duration_steps: int,
    recovery_steps: int,
    severity_train_scale: float,
    seed: int,
    prefix_steps: int = 8,
) -> FaultTape:
    """Create one non-overlapping interval per node without policy/outcome dependence."""

    clean_values = np.asarray(clean_values, dtype=np.float64)
    clean_mask = np.asarray(clean_mask, dtype=bool)
    families = tuple(families)
    if (
        clean_values.ndim != 3
        or clean_mask.shape != clean_values.shape
        or location.shape != clean_values.shape[1:]
        or scale.shape != clean_values.shape[1:]
        or not families
        or any(family not in ALL_FAULT_FAMILIES for family in families)
        or duration_steps < 2
        or recovery_steps < 1
        or prefix_steps < 1
        or not np.isfinite(severity_train_scale)
        or severity_train_scale <= 0
    ):
        raise ValueError("fault-tape specification is invalid")
    steps, nodes, channels = clean_values.shape
    required = prefix_steps + nodes * (duration_steps + recovery_steps)
    if required > steps:
        raise ValueError(f"fault tape needs {required} steps but only {steps} are available")
    corrupt = clean_values.copy()
    corrupt_mask = clean_mask.copy()
    labels = np.zeros((steps, nodes), dtype=bool)
    intervals: list[FaultInterval] = []
    order = np.random.default_rng(_seed(seed, "node-order")).permutation(nodes)
    for interval_id, node_value in enumerate(order.tolist()):
        node = int(node_value)
        channel = interval_id % channels
        family = families[interval_id % len(families)]
        start = prefix_steps + interval_id * (duration_steps + recovery_steps)
        stop = start + duration_steps
        recovery_stop = stop + recovery_steps
        severity = None if family == "unavailable" else float(severity_train_scale)
        row = FaultInterval(
            interval_id=interval_id,
            node=node,
            channel=channel,
            family=family,
            start=start,
            stop=stop,
            recovery_stop=recovery_stop,
            severity_train_scale=severity,
        )
        intervals.append(row)
        labels[start:stop, node] = True
        active = slice(start, stop)
        base = clean_values[active, node, channel]
        magnitude = severity_train_scale * scale[node, channel]
        if family == "bias":
            corrupt[active, node, channel] = base + magnitude
        elif family == "stuck":
            anchor = clean_values[start, node, channel]
            corrupt[active, node, channel] = anchor
        elif family == "noise":
            noise = np.random.default_rng(_seed(seed, interval_id, "noise")).normal(
                0.0, magnitude, duration_steps
            )
            corrupt[active, node, channel] = base + noise
        elif family == "gain":
            deviation = base - location[node, channel]
            corrupt[active, node, channel] = location[node, channel] + (
                1.0 + 0.5 * severity_train_scale
            ) * deviation
        elif family == "drift":
            corrupt[active, node, channel] = base + np.linspace(
                0.25 * magnitude, magnitude, duration_steps
            )
        elif family == "unavailable":
            corrupt_mask[active, node, :] = False
        else:  # pragma: no cover - guarded above
            raise AssertionError(family)
    immutable = (
        np.asarray(clean_values),
        np.asarray(clean_mask),
        corrupt,
        corrupt_mask,
        labels,
    )
    for array in immutable:
        array.setflags(write=False)
    interval_tuple = tuple(intervals)
    return FaultTape(
        clean_values=immutable[0],
        clean_mask=immutable[1],
        corrupt_values=immutable[2],
        corrupt_mask=immutable[3],
        labels=immutable[4],
        intervals=interval_tuple,
        tape_sha256=_tape_digest(*immutable, interval_tuple),
    )


__all__ = [
    "ALL_FAULT_FAMILIES",
    "FaultInterval",
    "FaultTape",
    "PILOT_FAULT_FAMILIES",
    "TUNE_FAULT_FAMILIES",
    "build_persistent_fault_tape",
    "train_location_scale",
]
