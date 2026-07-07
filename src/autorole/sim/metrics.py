from __future__ import annotations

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


def binary_f1(pred_prob, target, threshold=0.5) -> float:
    pred = np.asarray(pred_prob) >= threshold
    target = np.asarray(target).astype(bool)
    tp = np.logical_and(pred, target).sum()
    fp = np.logical_and(pred, ~target).sum()
    fn = np.logical_and(~pred, target).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def weighted_centroid(prob, positions):
    prob = np.maximum(np.asarray(prob), 1e-8)
    return (positions * prob[:, None]).sum(axis=0) / prob.sum()
