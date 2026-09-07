"""Descriptive, non-filtering native-node diagnostics; no fault labels inferred."""
from __future__ import annotations

import numpy as np


def constant_runs(values: np.ndarray, *, period_seconds: int) -> dict:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all() or period_seconds < 1:
        raise ValueError("invalid run-length input")
    changed = np.flatnonzero(np.diff(values) != 0) + 1
    lengths = np.diff(np.r_[0, changed, len(values)])
    longest = int(lengths.max())
    return {"run_count": len(lengths), "longest_samples": longest,
            "longest_elapsed_seconds": (longest - 1) * period_seconds,
            "unchanged_transition_fraction": float(np.mean(np.diff(values) == 0)),
            "samples_in_hour_long_constant_runs": int(lengths[(lengths - 1) * period_seconds >= 3600].sum())}


def _correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    first = first - first.mean()
    second = second - second.mean()
    denominator = float(np.sqrt(np.sum(first ** 2) * np.sum(second ** 2)))
    return float(first @ second / denominator) if denominator > 0 else None


def audit_field(values: np.ndarray, *, period_seconds: int, block_steps: int, lags: list[int]) -> dict:
    values = np.asarray(values, dtype=float)
    if (values.ndim != 2 or len(values) < 2 or values.shape[1] < 2
            or not np.isfinite(values).all() or block_steps < 1 or period_seconds < 1
            or not lags or any(lag < 1 or lag >= len(values) for lag in lags)):
        raise ValueError("invalid native field")
    counts = [len(values[start:start + block_steps]) for start in range(0, len(values), block_steps)]
    rows = []
    total = values.sum(axis=1)
    for node in range(values.shape[1]):
        observed = values[:, node]
        peers = (total - observed) / (values.shape[1] - 1)
        residual = observed - peers
        blocks = [residual[start:start + block_steps] for start in range(0, len(values), block_steps)]
        block_means = np.asarray([block.mean() for block in blocks])
        block_variances = np.asarray([block.var() for block in blocks])
        increments = {}
        for lag in lags:
            delta = observed[lag:] - observed[:-lag]
            peer_delta = peers[lag:] - peers[:-lag]
            increments[str(lag)] = {
                "lag_seconds": lag * period_seconds, "count": len(delta),
                "rms": float(np.sqrt(np.mean(delta ** 2))),
                "absolute_quantiles_50_95_99_100": np.quantile(np.abs(delta), [0.5, 0.95, 0.99, 1]).tolist(),
                "zero_fraction": float(np.mean(delta == 0)),
                "peer_correlation": _correlation(delta, peer_delta),
            }
        rows.append({
            "node": node + 1, "mean": float(observed.mean()), "sd": float(observed.std()),
            "range": [float(observed.min()), float(observed.max())],
            "constant_runs": constant_runs(observed, period_seconds=period_seconds),
            "peer_correlation": _correlation(observed, peers),
            "peer_residual_mean": float(residual.mean()), "peer_residual_variance": float(residual.var()),
            "within_block_variance": float(np.average(block_variances, weights=counts)),
            "between_block_variance": float(np.average((block_means - residual.mean()) ** 2, weights=counts)),
            "residual_block_means": block_means.tolist(),
            "residual_block_variances": block_variances.tolist(), "increments": increments,
        })
    return {"rows": len(values), "node_count": values.shape[1], "period_seconds": period_seconds,
            "block_steps": block_steps, "block_counts": counts, "nodes": rows,
            "no_rows_or_nodes_filtered": True, "descriptive_not_fault_ground_truth": True}
