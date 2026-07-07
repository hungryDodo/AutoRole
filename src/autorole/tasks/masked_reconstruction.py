from __future__ import annotations

import numpy as np

from autorole.data.types import SensorGraphData
from autorole.metrics import mae, per_channel_mae, rmse


def make_masked_reconstruction(data: SensorGraphData, mask_ratio: float = 0.2, seed: int = 0):
    rng = np.random.default_rng(seed)
    target = data.x.copy()
    observed = data.x.copy()
    valid = data.mask > 0
    task_mask = (rng.random(data.x.shape) < mask_ratio) & valid
    observed[task_mask] = 0.0
    observed_mask = data.mask.copy()
    observed_mask[task_mask] = 0.0
    return {"input": observed, "input_mask": observed_mask, "target": target, "target_mask": task_mask.astype(np.float32)}


def reconstruction_metrics(pred, target, target_mask, channel_names=None) -> dict:
    out = {
        "mae": mae(pred, target, target_mask),
        "rmse": rmse(pred, target, target_mask),
        "missing_mask_only_mae": mae(pred, target, target_mask),
    }
    per = per_channel_mae(pred, target, target_mask)
    if channel_names:
        per = {channel_names[int(k)]: v for k, v in per.items()}
    out["per_channel_mae"] = per
    return out
