"""Development-only conditional Gaussian diagnostics on an observed node roster.

Peer observations at the same time are privileged information here, not legal
inputs to a deployed local controller. No unseen physical nodes are synthesized.
"""
from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np

from autorole.data.indoor_spatial_patterns_reporting import bin_field


def split_and_bin(values: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray, dict]:
    split = len(values) // 2
    return bin_field(values[:split], width), bin_field(values[split:], width), {
        "split_raw_row": split,
        "train_tail_dropped": split % width,
        "selection_tail_dropped": (len(values) - split) % width,
    }


def kernel(positions: np.ndarray, *, length: float, common: float, nugget: float) -> np.ndarray:
    """Unit-diagonal common + Matérn-3/2 + independent measurement covariance."""
    positions = np.asarray(positions, dtype=float)
    if (positions.ndim != 2 or len(positions) < 2 or not np.isfinite(positions).all()
            or not np.isfinite(length) or length <= 0
            or not 0 <= common <= 1 or not 0 < nugget <= 1):
        raise ValueError("invalid covariance parameters")
    distance = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    scaled = np.sqrt(3.0) * distance / length
    spatial = (1.0 + scaled) * np.exp(-scaled)
    return (1.0 - nugget) * (common + (1.0 - common) * spatial) + nugget * np.eye(len(positions))


def conditional_operator(covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All leave-one-node conditional means and observed-target variances."""
    covariance = np.asarray(covariance, dtype=float)
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, atol=1e-12, rtol=1e-12)):
        raise ValueError("invalid covariance")
    try:
        lower = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance must be positive definite") from exc
    inverse_lower = np.linalg.solve(lower, np.eye(len(covariance)))
    precision = inverse_lower.T @ inverse_lower
    diagonal = np.diag(precision)
    weights = -precision / diagonal[:, None]
    np.fill_diagonal(weights, 0.0)
    return weights, 1.0 / diagonal


def fit_candidates(train: np.ndarray, selection: np.ndarray, positions: np.ndarray,
                   candidates: list[dict]) -> dict:
    """Choose conditional MSE on calibration only; scale each kernel on train only."""
    if (not candidates or train.ndim != 2 or selection.ndim != 2
            or train.shape[1] != len(positions) or selection.shape[1] != len(positions)
            or not len(train) or not len(selection)
            or not np.isfinite(train).all() or not np.isfinite(selection).all()):
        raise ValueError("invalid fitting inputs")
    rows = []
    for parameters in candidates:
        correlation = kernel(positions, **parameters)
        weights, variance = conditional_operator(correlation)
        solved = np.linalg.solve(correlation, train.T).T
        amplitude = max(float(np.mean(train * solved)), 1e-12)
        loss = np.square(selection - selection @ weights.T)
        nll = 0.5 * (np.log(2 * np.pi * amplitude * variance) + loss / (amplitude * variance))
        rows.append({"parameters": parameters, "amplitude": amplitude,
                     "selection_mse": float(loss.mean()), "selection_nll": float(nll.mean())})
    chosen = min(rows, key=lambda row: row["selection_mse"])
    covariance = chosen["amplitude"] * kernel(positions, **chosen["parameters"])
    return {"selected": chosen["parameters"], "amplitude": chosen["amplitude"],
            "selection_mse": chosen["selection_mse"], "candidates": rows,
            "covariance": covariance.tolist()}


def paired_blocks(baseline: np.ndarray, candidate: np.ndarray, *, block_steps: int,
                  samples: int, seed: int) -> dict:
    if (baseline.shape != candidate.shape or baseline.ndim != 2 or not len(baseline)
            or block_steps < 1 or samples < 1 or not np.isfinite(baseline).all()
            or not np.isfinite(candidate).all() or np.any(baseline < 0) or np.any(candidate < 0)):
        raise ValueError("invalid paired losses")
    blocks = [(baseline[start:start + block_steps], candidate[start:start + block_steps])
              for start in range(0, len(baseline), block_steps)]
    counts = np.asarray([first.size for first, _ in blocks])
    sums = np.asarray([(first - second).sum() for first, second in blocks])
    draws = np.random.default_rng(seed).integers(len(blocks), size=(samples, len(blocks)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    effect = float((baseline - candidate).mean())
    return {"absolute_mse_improvement": effect,
            "relative_mse_improvement_percent": 100 * effect / max(float(baseline.mean()), 1e-15),
            "absolute_95_interval": np.quantile(boot, [0.025, 0.975]).tolist(),
            "block_steps": block_steps, "block_counts": counts.tolist(),
            "block_difference_sums": sums.tolist(), "bootstrap_samples": samples,
            "bootstrap_seed": seed, "positive_blocks": int(np.count_nonzero(sums > 0))}


def _metrics(values: np.ndarray, fitted: dict, scales: np.ndarray, block_steps: int) -> tuple[dict, np.ndarray]:
    weights, variance = conditional_operator(np.asarray(fitted["covariance"]))
    residual = values - values @ weights.T
    return score_residuals(residual, variance, scales, block_steps)


def score_residuals(residual: np.ndarray, variance: np.ndarray, scales: np.ndarray,
                    block_steps: int) -> tuple[dict, np.ndarray]:
    """Shared marginal evaluator for scalar and whole-node blocked conditioning."""
    if (residual.ndim != 2 or not len(residual) or variance.shape != residual.shape[1:]
            or scales.shape != variance.shape or np.any(variance <= 0) or np.any(scales <= 0)
            or block_steps < 1 or not np.isfinite(residual).all()
            or not np.isfinite(variance).all() or not np.isfinite(scales).all()):
        raise ValueError("invalid conditional residual metrics")
    squared = residual ** 2
    standardized = residual / np.sqrt(variance)
    nll = 0.5 * (np.log(2 * np.pi * variance) + squared / variance)
    coverage = np.abs(standardized) <= 1.959963984540054
    node_rows = [{"node": node + 1, "normalized_mse": float(squared[:, node].mean()),
                  "physical_rmse": float(np.sqrt(squared[:, node].mean()) * scales[node]),
                  "normalized_bias": float(residual[:, node].mean()),
                  "nll": float(nll[:, node].mean()), "coverage_95": float(coverage[:, node].mean()),
                  "z_second_moment": float((standardized[:, node] ** 2).mean())}
                 for node in range(residual.shape[1])]
    blocks = [{"start": start, "cells": squared[start:start + block_steps].size,
               "squared_error_sum": float(squared[start:start + block_steps].sum()),
               "nll_sum": float(nll[start:start + block_steps].sum()),
               "covered_cells": int(coverage[start:start + block_steps].sum())}
              for start in range(0, len(residual), block_steps)]
    return {"normalized_mse": float(squared.mean()), "nll": float(nll.mean()),
            "coverage_95": float(coverage.mean()), "per_node": node_rows, "blocks": blocks}, squared


def run_channel(train_native: np.ndarray, replication_native: np.ndarray,
                positions: np.ndarray, config: dict[str, Any]) -> dict:
    width = int(config["rows_per_bin"])
    train, selection, split = split_and_bin(train_native, width)
    replication = bin_field(replication_native, width)
    mean, scale = train.mean(axis=0), train.std(axis=0)
    if np.any(scale <= 1e-12):
        raise ValueError("degenerate training node; diagnose rather than silently scale")
    train_z, selection_z, replication_z = [(view - mean) / scale for view in (train, selection, replication)]
    grid = config["grid"]
    independent = [{"common": 0.0, "nugget": 1.0, "length": 1.0}]
    common = [{"common": 1.0, "nugget": nugget, "length": 1.0}
              for nugget in grid["common_nuggets"]]
    spatial = [{"common": common_weight, "nugget": nugget, "length": length}
               for common_weight, nugget, length in product(
                   grid["common_weights"], grid["spatial_nuggets"], grid["lengths_m"])]
    arms = {"independent": (positions, independent), "common": (positions, common),
            "spatial": (positions, spatial + common)}  # Nested null: spatial is not forced.
    permutations = {}
    for seed in config["coordinate_seeds"]:
        order = np.random.default_rng(seed).permutation(len(positions))
        name = f"wrong_coordinates_{seed}"
        permutations[name] = order.tolist()
        arms[name] = (positions[order], spatial + common)
    rows, losses = {}, {}
    block_steps = int(config["day_block_steps"])
    for name, (coordinates, candidates) in arms.items():
        fitted = fit_candidates(train_z, selection_z, coordinates, candidates)
        metrics, losses[name] = _metrics(replication_z, fitted, scale, block_steps)
        rows[name] = {"fit": fitted, "replication": metrics}
    comparisons = {}
    for baseline in ("independent", "common", *permutations):
        comparisons[baseline] = {}
        for days in config["block_days"]:
            comparisons[baseline][str(days)] = paired_blocks(
                losses[baseline], losses["spatial"], block_steps=block_steps * days,
                samples=config["bootstrap_samples"], seed=config["bootstrap_seed"],
            )
    spatial_candidate = all(comparisons[name][str(days)]["absolute_95_interval"][0] > 0
                            for name in ("common", *permutations) for days in config["block_days"])
    coverage = rows["spatial"]["replication"]["coverage_95"]
    calibrated = config["coverage_range"][0] <= coverage <= config["coverage_range"][1]
    status = ("SPATIAL_CONDITIONAL_CANDIDATE" if spatial_candidate and calibrated else
              "SPATIAL_PREDICTION_ONLY__REWORK_UNCERTAINTY" if spatial_candidate else
              "REWORK_SPATIAL_ASSUMPTION__DIAGNOSE_COMMON_MODE_AND_MEAN")
    train_correlation = np.corrcoef(train_z, rowvar=False)
    replication_correlation = np.corrcoef(replication_z, rowvar=False)
    pairs = [{"first": i + 1, "second": j + 1,
              "distance_m": float(np.linalg.norm(positions[i] - positions[j])),
              "train_correlation": float(train_correlation[i, j]),
              "replication_correlation": float(replication_correlation[i, j])}
             for i in range(len(positions)) for j in range(i + 1, len(positions))]
    return {"status": status, "spatial_mse_pass": spatial_candidate, "coverage_pass": calibrated,
            "source_rows": {"Sample00": len(train_native), "Sample01": len(replication_native)},
            "bins": {"train": len(train), "selection": len(selection), "replication": len(replication)},
            "split": split, "replication_tail_dropped": len(replication_native) % width,
            "train_mean": mean.tolist(), "train_scale": scale.tolist(),
            "replication_mean_shift_in_train_sd": replication_z.mean(axis=0).tolist(),
            "positions_m": positions.tolist(), "coordinate_permutations": permutations,
            "models": rows, "spatial_vs": comparisons, "distance_correlation_pairs": pairs,
            "claims": {"held_opened": False, "generator_validated_for_unseen_nodes": False,
                       "multichannel_cross_covariance_validated": False,
                       "deployable_or_role_or_radio_evidence": False}}
