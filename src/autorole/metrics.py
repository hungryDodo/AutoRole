from __future__ import annotations

import warnings
import numpy as np


def mae(pred, target, mask=None) -> float:
    err = np.abs(np.asarray(pred) - np.asarray(target))
    if mask is not None:
        err = err[np.asarray(mask).astype(bool)]
    return float(np.mean(err)) if err.size else 0.0


def rmse(pred, target, mask=None) -> float:
    err = (np.asarray(pred) - np.asarray(target)) ** 2
    if mask is not None:
        err = err[np.asarray(mask).astype(bool)]
    return float(np.sqrt(np.mean(err))) if err.size else 0.0


def per_channel_mae(pred, target, mask=None) -> dict[str, float]:
    pred = np.asarray(pred)
    target = np.asarray(target)
    mask_arr = np.ones_like(target, dtype=bool) if mask is None else np.asarray(mask).astype(bool)
    return {str(c): mae(pred[..., c], target[..., c], mask_arr[..., c]) for c in range(target.shape[-1])}


def binary_metrics(pred_prob, target, threshold: float = 0.5) -> dict[str, float]:
    prob = np.asarray(pred_prob, dtype=np.float32)
    y = np.asarray(target).astype(bool)
    pred = prob >= threshold
    tp = float(np.logical_and(pred, y).sum())
    tn = float(np.logical_and(~pred, ~y).sum())
    fp = float(np.logical_and(pred, ~y).sum())
    fn = float(np.logical_and(~pred, y).sum())
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    out = {
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1.0),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    try:
        from sklearn.metrics import roc_auc_score
        if len(np.unique(y)) > 1:
            out["auroc"] = float(roc_auc_score(y.reshape(-1), prob.reshape(-1)))
    except Exception as exc:  # pragma: no cover - optional dependency branch
        warnings.warn(f"AUROC skipped: {exc}")
    union = np.logical_or(pred, y).sum()
    out["iou"] = float(np.logical_and(pred, y).sum() / max(union, 1))
    return out


def weighted_centroid(prob, coords):
    prob = np.maximum(np.asarray(prob, dtype=np.float32), 1e-8)
    coords = np.asarray(coords, dtype=np.float32)
    return (coords * prob[:, None]).sum(axis=0) / prob.sum()


def localization_rmse(pred_centers, target_centers) -> float:
    pred = np.asarray(pred_centers, dtype=np.float32)
    target = np.asarray(target_centers, dtype=np.float32)
    return float(np.sqrt(np.mean(np.sum((pred - target) ** 2, axis=-1)))) if pred.size else 0.0
