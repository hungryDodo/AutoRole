"""Whole-physical-node Gaussian conditioning of paired native sensor channels."""
from __future__ import annotations

import numpy as np

from autorole.data.indoor_spatial_gaussian_calibration import paired_blocks, score_residuals, split_and_bin
from autorole.data.indoor_spatial_patterns_reporting import bin_field


def blocked_operator(covariance: np.ndarray, *, channels: int) -> tuple[np.ndarray, np.ndarray]:
    covariance = np.asarray(covariance, dtype=float)
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or channels < 1 or len(covariance) % channels or len(covariance) <= channels
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-12)):
        raise ValueError("invalid node-major covariance layout")
    try:
        lower = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance must be positive definite") from exc
    inverse_lower = np.linalg.solve(lower, np.eye(len(covariance)))
    precision = inverse_lower.T @ inverse_lower
    weights, blocks = np.zeros_like(covariance), []
    for start in range(0, len(covariance), channels):
        target = slice(start, start + channels)
        block = precision[target, target]
        weights[target] = -np.linalg.solve(block, precision[target])
        weights[target, target] = 0.0  # Every channel at this physical node is hidden.
        blocks.append(np.linalg.solve(block, np.eye(channels)))
    return weights, np.stack(blocks)


def channel_block_diagonal(covariances: list[np.ndarray]) -> np.ndarray:
    matrices = [np.asarray(matrix, dtype=float) for matrix in covariances]
    if not matrices or any(matrix.ndim != 2 or matrix.shape != matrices[0].shape
                           or matrix.shape[0] != matrix.shape[1] for matrix in matrices):
        raise ValueError("channel covariance rosters differ")
    nodes, channels = len(matrices[0]), len(matrices)
    result = np.zeros((nodes * channels, nodes * channels))
    for channel, matrix in enumerate(matrices):
        indices = np.arange(nodes) * channels + channel
        result[np.ix_(indices, indices)] = matrix
    return result


def fit_joint_models(train: np.ndarray, selection: np.ndarray, *, shrinkages: list[float]) -> dict:
    if (train.ndim != 3 or selection.ndim != 3 or train.shape[1:] != selection.shape[1:]
            or len(train) < 3 or not len(selection) or train.shape[1] < 2 or train.shape[2] < 1
            or not np.isfinite(train).all() or not np.isfinite(selection).all()
            or not shrinkages or any(not 0 <= alpha <= 1 for alpha in shrinkages)):
        raise ValueError("invalid train/selection tensor")
    count, nodes, channels = train.shape
    center = train.mean(axis=0)
    centered = train - center
    flat = centered.reshape(count, -1)
    validate = (selection - center).reshape(len(selection), -1)
    empirical = flat.T @ flat / count
    node_covariance = np.einsum("tic,tjc->ij", centered, centered) / (count * channels)
    channel_covariance = np.einsum("tic,tik->ck", centered, centered) / (count * nodes)
    separable = np.kron(node_covariance, channel_covariance)
    models = {}
    for name, base in (("joint", empirical), ("separable", separable)):
        target = np.eye(nodes * channels) * np.trace(base) / (nodes * channels)
        candidates, matrices = [], []
        for alpha in shrinkages:
            covariance = (1 - alpha) * base + alpha * target
            amplitude = float(np.trace(np.linalg.solve(covariance, empirical)) / (nodes * channels))
            covariance = amplitude * covariance
            weights, _ = blocked_operator(covariance, channels=channels)
            loss = ((validate - validate @ weights.T) ** 2).reshape(len(selection), nodes, channels)
            candidates.append({"shrinkage": alpha, "amplitude": amplitude,
                               "selection_mse": float(loss.mean()),
                               "selection_mse_by_channel": loss.mean(axis=(0, 1)).tolist()})
            matrices.append(covariance)
        best = min(range(len(candidates)), key=lambda i: candidates[i]["selection_mse"])
        models[name] = {**candidates[best], "covariance": matrices[best].tolist(), "candidates": candidates}
    return {"models": models, "center": center.tolist(),
            "separable_node_covariance": node_covariance.tolist(),
            "separable_channel_covariance": channel_covariance.tolist(),
            "selected": min(models, key=lambda name: models[name]["selection_mse"])}


def _evaluate(values: np.ndarray, covariance: np.ndarray, scales: np.ndarray, *, block_steps: int,
              channel_names: list[str]) -> tuple[dict, np.ndarray]:
    steps, nodes, channels = values.shape
    if channels != 2 or len(channel_names) != 2:
        raise ValueError("ellipse diagnostic is specifically bivariate")
    weights, conditional = blocked_operator(covariance, channels=channels)
    flat = values.reshape(steps, -1)
    residual = (flat - flat @ weights.T).reshape(steps, nodes, channels)
    metrics, losses = {}, []
    for index, name in enumerate(channel_names):
        metrics[name], loss = score_residuals(residual[:, :, index], conditional[:, index, index],
                                             scales[:, index], block_steps)
        losses.append(loss)
    inverse = np.linalg.inv(conditional)
    mahalanobis = np.einsum("tni,nij,tnj->tn", residual, inverse, residual)
    ellipse = mahalanobis <= 5.991464547107979  # chi-square(df=2) 95th percentile.
    joint_nll = 0.5 * (2 * np.log(2 * np.pi) + np.linalg.slogdet(conditional)[1] + mahalanobis)
    return {"channels": metrics, "conditional_covariance_blocks": conditional.tolist(),
            "joint_nll_per_node": joint_nll.mean(axis=0).tolist(),
            "joint_ellipse_95_coverage_per_node": ellipse.mean(axis=0).tolist()}, np.stack(losses, axis=-1)


def run_multichannel(fit_native: dict[str, np.ndarray], replication_native: dict[str, np.ndarray],
                     parent: dict, config: dict) -> dict:
    names = config["channels"]
    splits = [split_and_bin(fit_native[name], config["rows_per_bin"]) for name in names]
    train = np.stack([row[0] for row in splits], axis=-1)
    selection = np.stack([row[1] for row in splits], axis=-1)
    replication = np.stack([bin_field(replication_native[name], config["rows_per_bin"]) for name in names], axis=-1)
    mean = np.stack([parent["channels"][name]["train_mean"] for name in names], axis=-1)
    scale = np.stack([parent["channels"][name]["train_scale"] for name in names], axis=-1)
    np.testing.assert_allclose(train.mean(axis=0), mean, atol=1e-12, rtol=0)
    np.testing.assert_allclose(train.std(axis=0), scale, atol=1e-12, rtol=0)
    normalized = [(values - mean) / scale for values in (train, selection, replication)]
    fitted = fit_joint_models(normalized[0], normalized[1], shrinkages=config["shrinkages"])
    centered_replication = normalized[2] - fitted["center"]
    covariances = {name: np.asarray(row["covariance"]) for name, row in fitted["models"].items()}
    covariances["separate"] = channel_block_diagonal([
        np.asarray(parent["channels"][name]["models"]["empirical"]["fit"]["covariance"]) for name in names])
    rows, losses = {}, {}
    for name, covariance in covariances.items():
        rows[name], losses[name] = _evaluate(centered_replication, covariance, scale,
                                            block_steps=config["day_block_steps"], channel_names=names)
    for channel in names:
        expected = parent["channels"][channel]["models"]["empirical"]["replication"]
        actual = rows["separate"]["channels"][channel]
        for key in ("normalized_mse", "nll", "coverage_95"):
            np.testing.assert_allclose(actual[key], expected[key], atol=1e-10, rtol=0)
    comparisons = {}
    for model in fitted["models"]:
        comparisons[model] = {channel: {str(days): paired_blocks(
            losses["separate"][:, :, index], losses[model][:, :, index],
            block_steps=config["day_block_steps"] * days, samples=config["bootstrap_samples"], seed=config["bootstrap_seed"],
        ) for days in config["block_days"]} for index, channel in enumerate(names)}
    selected = fitted["selected"]
    signal = all(comparisons[selected][channel][str(days)]["absolute_95_interval"][0] > 0
                 for channel in names for days in config["block_days"])
    lower, upper = config["coverage_range"]
    calibrated = all(lower <= node["coverage_95"] <= upper
                     for channel in names for node in rows[selected]["channels"][channel]["per_node"])
    calibrated = calibrated and all(lower <= v <= upper for v in rows[selected]["joint_ellipse_95_coverage_per_node"])
    return {"status": "CROSS_CHANNEL_CONDITIONAL_SIGNAL" if signal else "NO_ROBUST_CROSS_CHANNEL_IMPROVEMENT",
            "selected_on_sample00": selected, "cross_channel_signal": signal, "per_node_calibrated": calibrated,
            "nodes": train.shape[1], "channels_per_node": len(names), "matrix_features": mean.size,
            "bins": {"train": len(train), "selection": len(selection), "replication": len(replication)},
            "split": splits[0][2], "mean": mean.tolist(), "scale": scale.tolist(), "fit": fitted,
            "models": rows, "vs_separate": comparisons, "parent_marginal_metrics_reproduced": True,
            "target_node_all_channels_hidden": True, "held_opened": False,
            "unseen_node_generator_or_deployment_validated": False}
