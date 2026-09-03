"""Train-fitted rank-distance likelihoods for fixed spatial sensor fields."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class RankLikelihoodSpec:
    polynomial_degree: int = 2
    node_bias: bool = False
    trim_fraction: float = 0.0

    def __post_init__(self) -> None:
        if self.polynomial_degree not in (1, 2, 3):
            raise ValueError("rank-likelihood polynomial degree must be 1, 2, or 3")
        if not 0.0 <= self.trim_fraction < 0.5:
            raise ValueError("rank-likelihood trim fraction must be in [0, 0.5)")


@dataclass(frozen=True)
class FittedRankLikelihood:
    spec: RankLikelihoodSpec
    coordinates: tuple[tuple[float, ...], ...]
    intercept: float
    node_offsets: tuple[float, ...]
    distance_coefficients: tuple[float, ...]
    fit_residual_mse: float
    fit_row_count: int
    fit_observation_count: int
    model_sha256: str

    @property
    def node_count(self) -> int:
        return len(self.coordinates)


def average_tie_ranks(values: np.ndarray) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 1 or source.size < 2 or not np.all(np.isfinite(source)):
        raise ValueError("rank likelihood requires a finite vector with at least two nodes")
    order = np.argsort(source, kind="stable")
    ranks = np.empty(len(source), dtype=np.float64)
    cursor = 0
    while cursor < len(source):
        end = cursor + 1
        while end < len(source) and source[order[end]] == source[order[cursor]]:
            end += 1
        ranks[order[cursor:end]] = 0.5 * (cursor + end - 1)
        cursor = end
    return ranks / (len(source) - 1.0)


def pairwise_distances(coordinates: np.ndarray) -> np.ndarray:
    points = np.asarray(coordinates, dtype=np.float64)
    if (
        points.ndim != 2
        or len(points) < 2
        or points.shape[1] not in (2, 3)
        or not np.all(np.isfinite(points))
        or len(np.unique(points, axis=0)) != len(points)
    ):
        raise ValueError("rank-likelihood coordinates are invalid")
    result = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    if not np.all(np.isfinite(result)):
        raise ValueError("rank-likelihood distances are nonfinite")
    return result


def _design(
    nodes: np.ndarray,
    distances: np.ndarray,
    *,
    node_count: int,
    spec: RankLikelihoodSpec,
) -> np.ndarray:
    columns = [np.ones(len(nodes), dtype=np.float64)]
    if spec.node_bias:
        columns.extend((nodes == node).astype(np.float64) for node in range(1, node_count))
    columns.extend(distances**degree for degree in range(1, spec.polynomial_degree + 1))
    return np.column_stack(columns)


def fit_rank_likelihood(
    feature_rows: np.ndarray,
    target_nodes: np.ndarray,
    coordinates: np.ndarray,
    spec: RankLikelihoodSpec,
    *,
    row_weights: np.ndarray | None = None,
    observation_mask: np.ndarray | None = None,
) -> FittedRankLikelihood:
    values = np.asarray(feature_rows, dtype=np.float64)
    targets = np.asarray(target_nodes, dtype=np.int64)
    points = np.asarray(coordinates, dtype=np.float64)
    distances = pairwise_distances(points)
    if not isinstance(spec, RankLikelihoodSpec):
        raise TypeError("rank-likelihood spec must be RankLikelihoodSpec")
    if (
        values.ndim != 2
        or values.shape[1] != len(distances)
        or targets.shape != (len(values),)
        or len(values) < 2
        or not np.all(np.isfinite(values))
        or np.any(targets < 0)
        or np.any(targets >= len(distances))
    ):
        raise ValueError("rank-likelihood fit roster is invalid")
    mask = (
        np.ones(values.shape, dtype=bool)
        if observation_mask is None
        else np.asarray(observation_mask, dtype=bool)
    )
    if mask.shape != values.shape or np.any(np.sum(mask, axis=1) < 2):
        raise ValueError("rank-likelihood observation mask is invalid")
    weights = (
        np.full(len(values), 1.0 / len(values), dtype=np.float64)
        if row_weights is None
        else np.asarray(row_weights, dtype=np.float64)
    )
    if weights.shape != (len(values),) or np.any(weights <= 0.0) or not np.all(np.isfinite(weights)):
        raise ValueError("rank-likelihood row weights are invalid")
    weights = weights / np.sum(weights)
    ranked_rows = [average_tie_ranks(row[available]) for row, available in zip(values, mask)]
    node_rows = [np.flatnonzero(available) for available in mask]
    ranked = np.concatenate(ranked_rows)
    nodes = np.concatenate(node_rows)
    target_distances = np.concatenate([
        distances[target, available_nodes]
        for target, available_nodes in zip(targets, node_rows)
    ])
    design = _design(
        nodes,
        target_distances,
        node_count=values.shape[1],
        spec=spec,
    )
    # Each row weight is distributed across its nodes so the residual statistic
    # remains a true row-weighted per-node MSE.  The common scale has no effect
    # on the least-squares coefficients.
    repeated_weights = np.concatenate([
        np.full(len(available_nodes), weight / len(available_nodes), dtype=np.float64)
        for weight, available_nodes in zip(weights, node_rows)
    ])
    root_weights = np.sqrt(repeated_weights)
    coefficients = np.linalg.lstsq(
        design * root_weights[:, None], ranked * root_weights, rcond=None
    )[0]
    cursor = 1
    offsets = np.zeros(values.shape[1], dtype=np.float64)
    if spec.node_bias:
        offsets[1:] = coefficients[cursor : cursor + values.shape[1] - 1]
        cursor += values.shape[1] - 1
    distance_coefficients = coefficients[cursor:]
    residual = ranked - design @ coefficients
    document = {
        "spec": asdict(spec),
        "coordinates": points.tolist(),
        "intercept": float(coefficients[0]),
        "node_offsets": offsets.tolist(),
        "distance_coefficients": distance_coefficients.tolist(),
        "fit_residual_mse": float(np.sum(repeated_weights * residual**2)),
        "fit_row_count": int(len(values)),
        "fit_observation_count": int(np.sum(mask)),
    }
    digest = hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    return FittedRankLikelihood(
        spec=spec,
        coordinates=tuple(tuple(float(value) for value in row) for row in points),
        intercept=document["intercept"],
        node_offsets=tuple(document["node_offsets"]),
        distance_coefficients=tuple(document["distance_coefficients"]),
        fit_residual_mse=document["fit_residual_mse"],
        fit_row_count=document["fit_row_count"],
        fit_observation_count=document["fit_observation_count"],
        model_sha256=digest,
    )


def rank_likelihood_costs(
    model: FittedRankLikelihood,
    feature_values: np.ndarray,
    *,
    observed_nodes: np.ndarray | None = None,
) -> np.ndarray:
    values = np.asarray(feature_values, dtype=np.float64)
    nodes = (
        np.arange(model.node_count, dtype=np.int64)
        if observed_nodes is None
        else np.asarray(observed_nodes, dtype=np.int64)
    )
    if (
        values.shape != (len(nodes),)
        or len(nodes) < 2
        or len(np.unique(nodes)) != len(nodes)
        or np.any(nodes < 0)
        or np.any(nodes >= model.node_count)
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("rank-likelihood observation is invalid")
    coordinates = np.asarray(model.coordinates)
    distances = pairwise_distances(coordinates)
    observed = average_tie_ranks(values)
    centered_observed = observed - np.mean(observed)
    offsets = np.asarray(model.node_offsets)
    coefficients = np.asarray(model.distance_coefficients)
    costs = np.empty(model.node_count, dtype=np.float64)
    keep = max(2, int(np.ceil(len(nodes) * (1.0 - model.spec.trim_fraction))))
    for candidate in range(model.node_count):
        expected = np.full(len(nodes), model.intercept) + offsets[nodes]
        for degree, coefficient in enumerate(coefficients, start=1):
            expected += coefficient * distances[candidate, nodes] ** degree
        expected -= np.mean(expected)
        denominator = float(np.dot(expected, expected))
        scale = max(0.0, float(np.dot(centered_observed, expected)) / max(denominator, 1e-12))
        residual = (centered_observed - scale * expected) ** 2
        costs[candidate] = float(np.mean(np.sort(residual)[:keep]))
    if not np.all(np.isfinite(costs)):
        raise ValueError("rank-likelihood costs are nonfinite")
    return costs


def weighted_grid_prediction(feature_values: np.ndarray, coordinates: np.ndarray) -> int:
    values = np.asarray(feature_values, dtype=np.float64)
    points = np.asarray(coordinates, dtype=np.float64)
    if values.shape != (len(points),) or not np.all(np.isfinite(values)):
        raise ValueError("weighted-grid observation is invalid")
    weights = np.exp(3.0 * average_tie_ranks(values))
    centroid = np.sum(points * weights[:, None], axis=0) / np.sum(weights)
    return int(np.argmin(np.linalg.norm(points - centroid, axis=1)))


__all__ = [
    "FittedRankLikelihood",
    "RankLikelihoodSpec",
    "average_tie_ranks",
    "fit_rank_likelihood",
    "pairwise_distances",
    "rank_likelihood_costs",
    "weighted_grid_prediction",
]
