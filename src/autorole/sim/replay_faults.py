"""Deterministic, split-independent replay sensor-fault contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


_SPLIT_CODES = {"train": 0x74726169, "val": 0x76616C, "test": 0x74657374}


@dataclass(frozen=True)
class SignalHoldoutSpec:
    """Hide one local channel on a rotating node subset for a whole episode."""

    channel: int
    fraction: float = 0.25
    seed: int = 0

    def validate(self, *, channels: int, nodes: int) -> None:
        if self.channel < 0 or self.channel >= channels:
            raise ValueError("signal holdout channel is out of range")
        if not 0.0 < self.fraction < 1.0:
            raise ValueError("signal holdout fraction must be in (0, 1)")
        if self.seed < 0:
            raise ValueError("signal holdout seed must be non-negative")
        if nodes < 2:
            raise ValueError("signal holdout requires at least two nodes")

    def as_dict(self) -> dict:
        return asdict(self)


def apply_signal_holdout(
    x: np.ndarray,
    mask: np.ndarray,
    *,
    split: str,
    episode_seed: int,
    spec: SignalHoldoutSpec,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return copied arrays plus exact held-node provenance."""

    values = np.asarray(x, dtype=np.float32)
    observed = np.asarray(mask, dtype=np.float32)
    if values.ndim != 3 or observed.shape != values.shape:
        raise ValueError("signal holdout expects x/mask with [time, nodes, channels]")
    if split not in _SPLIT_CODES:
        raise ValueError("signal holdout split must be train, val, or test")
    if episode_seed < 0:
        raise ValueError("signal holdout episode seed must be non-negative")
    spec.validate(channels=values.shape[2], nodes=values.shape[1])
    count = min(
        values.shape[1] - 1,
        max(1, int(round(values.shape[1] * spec.fraction))),
    )
    material = [int(spec.seed), _SPLIT_CODES[split], int(episode_seed)]
    rng = np.random.default_rng(np.random.SeedSequence(material))
    held = np.sort(rng.choice(values.shape[1], count, replace=False))
    output = values.copy()
    output_mask = observed.copy()
    output[:, held, spec.channel] = 0.0
    output_mask[:, held, spec.channel] = 0.0
    manifest = {
        "schema": "autorole.signal-holdout.v1",
        "split": split,
        "seed_material": material,
        "channel": int(spec.channel),
        "requested_fraction": float(spec.fraction),
        "realized_fraction": float(count / values.shape[1]),
        "held_node_indices": held.astype(int).tolist(),
        "held_nodes": int(count),
        "episode_steps": int(values.shape[0]),
    }
    return output, output_mask, manifest


__all__ = ["SignalHoldoutSpec", "apply_signal_holdout"]
