"""Train-only z-score normalization for windowed HAR data.

Normalizes per-channel using computed-from-train statistics.
Apply to train AND test/val using the SAME train statistics.
"""
from __future__ import annotations
import numpy as np
from pathlib import Path

def zscore_normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize X using pre-computed mean/std per channel.

    Args:
        X: (N, W, C) windowed data
        mean: (C,) per-channel mean
        std: (C,) per-channel std
        eps: small value to prevent div by zero
    Returns:
        Normalized X with NaN replaced by 0
    """
    std = np.where(std < eps, 1.0, std)
    normalized = (X - mean) / std
    normalized = np.where(np.isnan(normalized), 0.0, normalized)
    return normalized

def compute_channel_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std over all samples and timesteps.

    Args:
        X: (N, W, C)
    Returns:
        mean: (C,) per-channel mean
        std: (C,) per-channel std
    """
    # Flatten N and W to compute stats per channel
    X_flat = X.reshape(-1, X.shape[2])  # (N*W, C)
    mean = np.nanmean(X_flat, axis=0)  # (C,)
    std = np.nanstd(X_flat, axis=0)     # (C,)
    return mean.astype(np.float32), std.astype(np.float32)

def normalize_windowed_data(
    X_train: np.ndarray,
    X_other: np.ndarray,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize windowed HAR data using train-only statistics.

    Args:
        X_train: (N_train, W, C) training data
        X_other: (N_other, W, C) val/test data to normalize with train stats
        eps: prevents div by zero
    Returns:
        X_train_norm, X_other_norm, mean, std
    """
    mean, std = compute_channel_stats(X_train)
    X_train_norm = zscore_normalize(X_train, mean, std, eps)
    X_other_norm = zscore_normalize(X_other, mean, std, eps)
    return X_train_norm, X_other_norm, mean, std
