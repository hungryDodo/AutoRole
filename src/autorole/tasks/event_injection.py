from __future__ import annotations

import numpy as np

from autorole.data.types import SensorGraphData


_SPLIT_SEED_CODES = {"train": 0x74726169, "val": 0x76616C, "test": 0x74657374}


def _split_segments(data: SensorGraphData) -> tuple[tuple[str, np.ndarray], ...]:
    if data.split is None:
        raise ValueError("split-independent event injection requires train/val/test indices")
    segments = tuple(
        (name, np.asarray(getattr(data.split, name), dtype=np.int64))
        for name in ("train", "val", "test")
    )
    coverage = np.zeros(data.x.shape[0], dtype=np.uint8)
    for name, indices in segments:
        if indices.ndim != 1 or not indices.size:
            raise ValueError(f"event injection split {name} must be a non-empty vector")
        if np.any(indices < 0) or np.any(indices >= data.x.shape[0]):
            raise ValueError(f"event injection split {name} has out-of-range indices")
        if np.unique(indices).size != indices.size:
            raise ValueError(f"event injection split {name} contains duplicate indices")
        coverage[indices] += 1
    if np.any(coverage != 1):
        raise ValueError("event injection splits must partition every timestep exactly once")
    return segments


def _inject_segment(
    x: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    coords: np.ndarray,
    indices: np.ndarray,
    *,
    sigma: float,
    amplitude: float,
    channel: int,
    rng: np.random.Generator,
) -> None:
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    center = rng.uniform(lo, hi)
    for time_index in indices:
        center = np.clip(center + rng.normal(0, sigma * 0.03, size=2), lo, hi)
        centers[time_index] = center
        distance_sq = np.sum((coords - center) ** 2, axis=1)
        field = amplitude * np.exp(-distance_sq / max(2 * sigma * sigma, 1e-6))
        observed = mask[time_index, :, channel] > 0
        x[time_index, observed, channel] += field[observed].astype(np.float32)
        labels[time_index] = (field > 0.35 * amplitude).astype(np.float32)


def inject_event_on_background(
    data: SensorGraphData,
    sigma: float = 4.0,
    amplitude: float = 2.0,
    channel: int = -1,
    seed: int = 0,
    *,
    split_independent: bool = False,
) -> SensorGraphData:
    if data.coords is None:
        raise ValueError("event injection requires node coordinates")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("event sigma must be finite and positive")
    if not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("event amplitude must be finite and positive")
    if channel < -data.x.shape[2] or channel >= data.x.shape[2]:
        raise ValueError("event channel is out of range")
    x = data.x.copy()
    labels = np.zeros(data.x.shape[:2], dtype=np.float32)
    centers = np.zeros((data.x.shape[0], 2), dtype=np.float32)
    if split_independent:
        segments = _split_segments(data)
    else:
        segments = (("all", np.arange(data.x.shape[0], dtype=np.int64)),)
    seed_material = {}
    for name, indices in segments:
        material = [int(seed)]
        if name != "all":
            material.append(_SPLIT_SEED_CODES[name])
        seed_material[name] = material
        _inject_segment(
            x,
            data.mask,
            labels,
            centers,
            np.asarray(data.coords, dtype=np.float32),
            indices,
            sigma=float(sigma),
            amplitude=float(amplitude),
            channel=int(channel),
            rng=np.random.default_rng(np.random.SeedSequence(material)),
        )
    out = SensorGraphData(
        x=x,
        mask=data.mask.copy(),
        timestamps=data.timestamps,
        node_ids=data.node_ids,
        channel_names=data.channel_names,
        coords=data.coords,
        edge_index=data.edge_index,
        edge_weight=data.edge_weight,
        labels={**data.labels, "event": labels, "event_center": centers},
        metadata={
            **data.metadata,
            "task": "event_on_real_background",
            "event_sigma": float(sigma),
            "event_amplitude": float(amplitude),
            "event_injection": {
                "schema": "autorole.event-injection.v2",
                "seed": int(seed),
                "seed_material": seed_material,
                "split_independent": bool(split_independent),
                "sigma": float(sigma),
                "amplitude": float(amplitude),
                "channel": int(channel),
                "coordinate_source": data.metadata.get(
                    "coordinate_provenance", "SensorGraphData.coords"
                ),
            },
        },
        split=data.split,
        normalization=data.normalization,
    )
    return out
