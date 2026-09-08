"""Pre-receipt risk of a fixed uniform affine decoder under declared mixture moments.

This is a model-based proxy, not a calibrated native-data risk or nonlinear MMSE
claim. For y with mean u and covariance C, a decoder a+B*y[S] has per-cell risk
diag(C)-2*diag(B*C[S,:])+diag(B*C[S,S]*B.T)+(a+B*u[S]-u)^2.
Mixture C includes within-component observation P+R and between-mean dispersion.
The unchanged decoder copies reporters; its corresponding affine rows are exact.
"""
from __future__ import annotations

import numpy as np


def uniform_affine(means, covariances, noises, subsets):
    """Return intercept[B,N], gain[B,N,K]; no actual current values are accepted."""
    means, covariances, noises, subsets = map(np.asarray, (means, covariances, noises, subsets))
    if means.ndim != 2 or subsets.ndim != 2:
        raise ValueError('invalid ensemble or subset dimensions')
    experts, nodes = means.shape
    if (experts < 1 or nodes < 2 or covariances.shape != (experts, nodes, nodes)
            or noises.shape != means.shape or subsets.shape[0] < 1
            or not 1 <= subsets.shape[1] <= nodes
            or not np.issubdtype(subsets.dtype, np.integer)
            or np.any(subsets < 0) or np.any(subsets >= nodes)
            or any(len(np.unique(s)) != len(s) for s in subsets)
            or np.any(noises <= 0)
            or not all(np.isfinite(x).all() for x in (means, covariances, noises))
            or not np.allclose(covariances, covariances.swapaxes(-1, -2), atol=1e-12, rtol=0)
            or np.linalg.eigvalsh(covariances).min() < -1e-10):
        raise ValueError('invalid predictive mixture')
    batch, count = subsets.shape
    gains, offsets = [], []
    rows, cols = np.arange(batch)[:, None], np.arange(count)[None, :]
    for mean, covariance, noise in zip(means, covariances, noises, strict=True):
        innovation = covariance[subsets[:, :, None], subsets[:, None, :]].copy()
        innovation[:, np.arange(count), np.arange(count)] += noise[subsets]
        gain = np.linalg.solve(innovation, covariance[subsets]).swapaxes(1, 2)
        gain[rows, subsets, :] = 0
        gain[rows, subsets, cols] = 1
        offset = mean - np.einsum('bnk,bk->bn', gain, mean[subsets])
        gains.append(gain)
        offsets.append(offset)
    return np.mean(offsets, axis=0), np.mean(gains, axis=0)


def predictive_affine_risk(means, covariances, noises, subsets, *, include_disagreement=True):
    """Per-subset/cell expected error of the unchanged decoder, before receipt.

    The within-only control drops dispersion from the predictive distribution,
    not from the decoder intercept. Both remain explicit misspecified proxies.
    """
    means, covariances, noises, subsets = map(np.asarray, (means, covariances, noises, subsets))
    intercept, gain = uniform_affine(means, covariances, noises, subsets)
    mean = means.mean(axis=0)
    covariance = covariances.mean(axis=0) + np.diag(noises.mean(axis=0))
    if include_disagreement:
        centered = means - mean
        covariance += centered.T @ centered / len(means)
    selected_covariance = covariance[subsets[:, :, None], subsets[:, None, :]]
    bias = intercept + np.einsum('bnk,bk->bn', gain, mean[subsets]) - mean
    error = (np.diag(covariance)[None, :] - 2 * np.einsum('bnk,bkn->bn', gain, covariance[subsets])
        + np.einsum('bnk,bkl,bnl->bn', gain, selected_covariance, gain) + bias ** 2)
    if error.min() < -1e-9 or not np.isfinite(error).all():
        raise ValueError('invalid expected quadratic risk')
    return np.maximum(error, 0)
