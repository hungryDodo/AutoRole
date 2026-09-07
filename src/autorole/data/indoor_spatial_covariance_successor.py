"""Matched heterogeneous covariance controls, not a novel or deployable model.

Single-factor EM follows Ghahramani & Hinton CRG-TR-96-1 equations 2,4-6.
Temporal samples define a fitting objective, not iid inferential replicates.
"""
from __future__ import annotations

from itertools import product
import numpy as np

from autorole.data.indoor_spatial_gaussian_calibration import (
    _metrics, conditional_operator, kernel, paired_blocks, split_and_bin,
)
from autorole.data.indoor_spatial_patterns_reporting import bin_field


def fit_factor_covariance(values: np.ndarray, *, maximum_iterations: int = 3000,
                          tolerance: float = 1e-9, noise_floor: float = 1e-6) -> dict:
    values = np.asarray(values, dtype=float)
    if (values.ndim != 2 or len(values) < 3 or values.shape[1] < 2
            or not np.isfinite(values).all() or maximum_iterations < 1
            or tolerance <= 0 or noise_floor <= 0):
        raise ValueError("invalid factor fit input")
    centered = values - values.mean(axis=0)
    empirical = centered.T @ centered / len(values)
    if np.any(np.diag(empirical) <= noise_floor):
        raise ValueError("constant or degenerate feature requires a separate source diagnosis")
    eigenvalues, vectors = np.linalg.eigh(empirical)
    loading = vectors[:, -1:] * np.sqrt(max(eigenvalues[-1] - 0.5 * np.diag(empirical).mean(), noise_floor))
    noise = np.maximum(np.diag(empirical) - np.sum(loading ** 2, axis=1), noise_floor)
    history, converged = [], False
    for iteration in range(maximum_iterations + 1):
        covariance = loading @ loading.T + np.diag(noise)
        _, logdet = np.linalg.slogdet(covariance)
        nll = 0.5 * (len(noise) * np.log(2 * np.pi) + logdet + np.trace(np.linalg.solve(covariance, empirical)))
        history.append(float(nll))
        if len(history) > 1:
            improvement = history[-2] - history[-1]
            if improvement < -1e-9:
                raise RuntimeError("factor EM likelihood decreased")
            if improvement <= tolerance * (1 + abs(history[-2])):
                converged = True
                break
        if iteration == maximum_iterations:
            break
        beta = np.linalg.solve(covariance, loading).T
        second = np.eye(1) - beta @ loading + beta @ empirical @ beta.T
        cross = empirical @ beta.T
        loading = np.linalg.solve(second, cross.T).T
        noise = np.maximum(np.diag(empirical - loading @ cross.T), noise_floor)
    return {"covariance": covariance.tolist(), "loading": loading.tolist(), "noise": noise.tolist(),
            "nll_trace": history, "converged": converged, "iterations": len(history) - 1,
            "noise_floor": noise_floor, "rank": 1}


def spatial_factor_covariance(loading: np.ndarray, noise: np.ndarray, positions: np.ndarray,
                              *, fraction: float, length: float) -> np.ndarray:
    if not 0 <= fraction < 1 or np.any(np.asarray(noise) <= 0):
        raise ValueError("invalid spatial factor fraction/noise")
    correlation = kernel(positions, length=length, common=0.0, nugget=1.0 - fraction)
    root = np.sqrt(noise)
    return loading @ loading.T + root[:, None] * correlation * root[None, :]


def _select_covariances(train: np.ndarray, selection: np.ndarray, candidates: list[tuple[dict, np.ndarray]]) -> dict:
    rows = []
    for parameters, covariance in candidates:
        amplitude = max(float(np.mean(train * np.linalg.solve(covariance, train.T).T)), 1e-12)
        covariance = amplitude * covariance
        weights, variance = conditional_operator(covariance)
        loss = (selection - selection @ weights.T) ** 2
        rows.append({"parameters": parameters, "amplitude": amplitude,
                     "selection_mse": float(loss.mean()),
                     "selection_nll": float(0.5 * np.mean(np.log(2 * np.pi * variance) + loss / variance))})
    index = min(range(len(rows)), key=lambda i: rows[i]["selection_mse"])
    return {**rows[index], "covariance": (candidates[index][1] * rows[index]["amplitude"]).tolist(), "candidates": rows}


def fit_models(train: np.ndarray, selection: np.ndarray, positions: np.ndarray, config: dict) -> dict:
    center = train.mean(axis=0)
    train, selection = train - center, selection - center
    factor = fit_factor_covariance(train, maximum_iterations=config["factor_max_iterations"],
                                   tolerance=config["factor_tolerance"])
    loading, noise = np.asarray(factor["loading"]), np.asarray(factor["noise"])
    empirical = train.T @ train / len(train)
    target = np.eye(train.shape[1]) * np.trace(empirical) / train.shape[1]
    models = {
        "factor": _select_covariances(train, selection, [({"rank": 1}, np.asarray(factor["covariance"]))]),
        "empirical": _select_covariances(train, selection, [
            ({"shrinkage": alpha}, (1 - alpha) * empirical + alpha * target) for alpha in config["shrinkages"]]),
    }
    permutations = {}
    coordinates = {"spatial_factor": positions}
    for seed in config["coordinate_seeds"]:
        order = np.random.default_rng(seed).permutation(len(positions))
        name = f"wrong_coordinates_{seed}"
        coordinates[name] = positions[order]
        permutations[name] = order.tolist()
    for name, points in coordinates.items():
        models[name] = _select_covariances(train, selection, [
            ({"fraction": fraction, "length": length},
             spatial_factor_covariance(loading, noise, points, fraction=fraction, length=length))
            for fraction, length in product(config["fractions"], config["lengths_m"])
        ])
    selected = min(("factor", "empirical"), key=lambda name: models[name]["selection_mse"])
    return {"models": models, "factor_fit": factor, "center": center.tolist(),
            "coordinate_permutations": permutations, "selected_nonspatial": selected}


def run_successor_channel(train_native: np.ndarray, replication_native: np.ndarray, positions: np.ndarray,
                          parent: dict, parent_config: dict, config: dict) -> dict:
    width = parent_config["rows_per_bin"]
    train, selection, split = split_and_bin(train_native, width)
    replication = bin_field(replication_native, width)
    mean, scale = train.mean(axis=0), train.std(axis=0)
    np.testing.assert_allclose(mean, parent["train_mean"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(scale, parent["train_scale"], rtol=0, atol=1e-12)
    train_z, selection_z, replication_z = [(view - mean) / scale for view in (train, selection, replication)]
    fitted = fit_models(train_z, selection_z, positions, config)
    rows, losses = {}, {}
    for name, fit in fitted["models"].items():
        metrics, losses[name] = _metrics(replication_z - fitted["center"], fit, scale, parent_config["day_block_steps"])
        rows[name] = {"fit": fit, "replication": metrics}
    for name in ("common", "spatial"):
        fit = parent["models"][name]["fit"]
        metrics, losses[f"legacy_{name}"] = _metrics(replication_z, fit, scale, parent_config["day_block_steps"])
        if metrics != parent["models"][name]["replication"]:
            raise RuntimeError("legacy matched evaluator result changed")
        rows[f"legacy_{name}"] = {"fit": fit, "replication": metrics}
    comparisons = {}
    for baseline in (name for name in rows if name != "spatial_factor"):
        comparisons[baseline] = {str(days): paired_blocks(
            losses[baseline], losses["spatial_factor"], block_steps=parent_config["day_block_steps"] * days,
            samples=parent_config["bootstrap_samples"], seed=parent_config["bootstrap_seed"],
        ) for days in parent_config["block_days"]}
    required = (fitted["selected_nonspatial"], *fitted["coordinate_permutations"])
    positive = all(comparisons[name][str(days)]["absolute_95_interval"][0] > 0
                   for name in required for days in parent_config["block_days"])
    per_node = rows["spatial_factor"]["replication"]["per_node"]
    coverage_range = config["node_coverage_range"]
    calibrated = all(coverage_range[0] <= node["coverage_95"] <= coverage_range[1] for node in per_node)
    status = ("SPATIAL_HETEROGENEITY_CANDIDATE" if positive and calibrated and fitted["factor_fit"]["converged"]
              else "COVARIANCE_DIAGNOSIS_ONLY__NO_SPATIAL_GENERATOR_ADMISSION")
    return {"status": status, "spatial_mse_pass": positive, "per_node_coverage_pass": calibrated,
            "train_mean": mean.tolist(), "train_scale": scale.tolist(), "split": split,
            "bins": {"train": len(train), "selection": len(selection), "replication": len(replication)},
            "selected_nonspatial": fitted["selected_nonspatial"], "models": rows,
            "spatial_vs": comparisons, "factor_fit": fitted["factor_fit"],
            "coordinate_permutations": fitted["coordinate_permutations"],
            "parent_evaluator_reproduced": True, "held_opened": False,
            "virtual_nodes_or_multichannel_or_local_controller_validated": False}
