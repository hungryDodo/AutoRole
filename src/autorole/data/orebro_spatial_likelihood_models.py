"""Cross-fitted mechanisms for the native Örebro spatial-likelihood audit."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
from typing import Iterable, Mapping

import numpy as np

from autorole.data.orebro_3dsen import NODE_IDS, OrebroExperiment
from autorole.data.orebro_event_features import OrebroSignalBlock, feature_compute_ops
from autorole.data.orebro_event_pilot import (
    GRID_COORDINATES,
    _release_indices,
)
from autorole.data.orebro_spatial_calibration import (
    OrebroFeatureCalibration,
    apply_orebro_feature_calibration,
    fit_orebro_feature_calibration,
)
from autorole.data.orebro_spatial_likelihood_config import (
    BUDGETS,
    CALIBRATIONS,
    CONTROL_ARMS,
    EVIDENCE_STATES,
    FEATURES,
    SPATIAL_MODELS,
    WINDOWS,
)
from autorole.data.spatial_rank_likelihood import (
    FittedRankLikelihood,
    RankLikelihoodSpec,
    fit_rank_likelihood,
    rank_likelihood_costs,
    weighted_grid_prediction,
)


@dataclass(frozen=True)
class CandidateSpec:
    feature: str
    window_seconds: int
    reporter_budget: int
    calibration: str
    spatial_model: str
    evidence_state: str

    @property
    def identity(self) -> str:
        return (
            f"{self.feature}:w{self.window_seconds}:k{self.reporter_budget}:"
            f"{self.calibration}:{self.spatial_model}:{self.evidence_state}"
        )


@dataclass(frozen=True)
class ControlSpec:
    feature: str
    window_seconds: int
    reporter_budget: int
    arm: str

    @property
    def identity(self) -> str:
        return f"{self.feature}:w{self.window_seconds}:k{self.reporter_budget}:{self.arm}"


def candidate_specs() -> tuple[CandidateSpec, ...]:
    return tuple(
        CandidateSpec(feature, window, k, calibration, model, evidence)
        for feature in FEATURES
        for window in WINDOWS
        for k in BUDGETS
        for calibration in CALIBRATIONS
        for model in SPATIAL_MODELS
        for evidence in EVIDENCE_STATES
    )


def control_specs() -> tuple[ControlSpec, ...]:
    return tuple(
        ControlSpec(feature, window, k, arm)
        for feature in FEATURES
        for window in WINDOWS
        for k in BUDGETS
        for arm in CONTROL_ARMS
    )


def exact_source_balanced_static_subset(
    experiments: Iterable[OrebroExperiment],
    blocks_by_id: Mapping[int, tuple[OrebroSignalBlock, ...]],
    values_by_id: Mapping[int, np.ndarray],
    *,
    k: int,
    batch_size: int = 256,
) -> tuple[int, ...]:
    """Fit an exact static argmax subset without overweighting repeated source cells."""

    sources = tuple(experiments)
    if not sources or not 1 <= k < len(NODE_IDS):
        raise ValueError("Örebro static-subset fit roster or budget is invalid")
    subsets = tuple(combinations(range(len(NODE_IDS)), k))
    value_rows, distance_rows, row_counts = [], [], []
    for experiment in sources:
        identifier = experiment.condition.experiment_id
        release = _release_indices(blocks_by_id[identifier])
        value_rows.append(values_by_id[identifier][release])
        distances = np.linalg.norm(
            GRID_COORDINATES - GRID_COORDINATES[experiment.source_cell_node], axis=1
        )
        distance_rows.append(np.broadcast_to(distances, (len(release), len(NODE_IDS))))
        row_counts.append(len(release))
    values = np.concatenate(value_rows)
    distances = np.concatenate(distance_rows)
    weights = _row_weights(sources, row_counts)
    best: tuple[float, float, tuple[int, ...]] | None = None
    for offset in range(0, len(subsets), batch_size):
        local_subsets = subsets[offset : offset + batch_size]
        candidates = np.asarray(local_subsets, dtype=np.int16)
        selected = values[:, candidates]
        winner_offsets = np.argmax(selected, axis=2)
        winners = np.take_along_axis(
            np.broadcast_to(candidates, (len(values), *candidates.shape)),
            winner_offsets[:, :, None],
            axis=2,
        )[:, :, 0]
        losses = np.sum(
            distances[np.arange(len(values))[:, None], winners] * weights[:, None], axis=0
        )
        accuracies = np.sum(
            (distances[np.arange(len(values))[:, None], winners] == 0.0)
            * weights[:, None],
            axis=0,
        )
        for index, subset in enumerate(local_subsets):
            key = (float(losses[index]), -float(accuracies[index]), subset)
            if best is None or key < best:
                best = key
    if best is None:
        raise AssertionError("Örebro static-subset fit produced no candidate")
    return best[2]


def _row_weights(experiments: tuple[OrebroExperiment, ...], counts: list[int]) -> np.ndarray:
    cell_counts = Counter(item.condition.source_cell for item in experiments)
    weights = []
    for experiment, blocks in zip(experiments, counts, strict=True):
        experiment_weight = 1.0 / (len(cell_counts) * cell_counts[experiment.condition.source_cell])
        weights.extend([experiment_weight / blocks] * blocks)
    return np.asarray(weights, dtype=np.float64)


def fit_spatial_model(
    experiments: Iterable[OrebroExperiment],
    blocks_by_id: Mapping[int, tuple[OrebroSignalBlock, ...]],
    calibrated_by_id: Mapping[int, np.ndarray],
    *,
    node_bias: bool,
) -> FittedRankLikelihood:
    sources = tuple(experiments)
    rows, targets, counts = [], [], []
    for experiment in sources:
        identifier = experiment.condition.experiment_id
        release = _release_indices(blocks_by_id[identifier])
        rows.append(calibrated_by_id[identifier][release])
        targets.extend([experiment.source_cell_node] * len(release))
        counts.append(len(release))
    return fit_rank_likelihood(
        np.concatenate(rows),
        np.asarray(targets, dtype=np.int64),
        GRID_COORDINATES,
        RankLikelihoodSpec(polynomial_degree=2, node_bias=node_bias),
        row_weights=_row_weights(sources, counts),
    )


def fit_calibration_and_model(
    spec: CandidateSpec,
    experiments: Iterable[OrebroExperiment],
    blocks_by_id: Mapping[int, tuple[OrebroSignalBlock, ...]],
    values_by_id: Mapping[int, np.ndarray],
    calibration_config: Mapping[str, object],
) -> tuple[OrebroFeatureCalibration, FittedRankLikelihood, dict[int, np.ndarray]]:
    sources = tuple(experiments)
    calibration = fit_orebro_feature_calibration(
        sources,
        blocks_by_id,
        values_by_id,
        kind=spec.calibration,
        baseline_end_s=float(calibration_config["baseline_end_s"]),
        minimum_scale=float(calibration_config["minimum_scale"]),
        robust_z_clip=float(calibration_config["robust_z_clip"]),
    )
    calibrated = {
        identifier: apply_orebro_feature_calibration(values, calibration)
        for identifier, values in values_by_id.items()
    }
    model = fit_spatial_model(
        sources,
        blocks_by_id,
        calibrated,
        node_bias=spec.spatial_model.endswith("node_bias"),
    )
    return calibration, model, calibrated


def _round_robin_nodes(step: int, k: int) -> np.ndarray:
    return np.asarray([(step * k + offset) % len(NODE_IDS) for offset in range(k)])


def candidate_predictions(
    values: np.ndarray,
    spec: CandidateSpec,
    model: FittedRankLikelihood,
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    state: np.ndarray | None = None
    predictions: list[int] = []
    for step, row in enumerate(matrix):
        nodes = _round_robin_nodes(step, spec.reporter_budget)
        costs = rank_likelihood_costs(model, row[nodes], observed_nodes=nodes)
        if state is None or spec.evidence_state == "current":
            state = costs
        elif spec.evidence_state == "ema_0_9":
            state = 0.9 * state + costs
        else:
            state = state + costs
        predictions.append(int(np.argmin(state)))
    return np.asarray(predictions, dtype=np.int64)


def control_predictions(
    values: np.ndarray,
    spec: ControlSpec,
    *,
    static_subset: tuple[int, ...] | None,
) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    cache = np.zeros(len(NODE_IDS), dtype=np.float64)
    seen = np.zeros(len(NODE_IDS), dtype=bool)
    predictions: list[int] = []
    for step, row in enumerate(matrix):
        if spec.arm == "exact_train_static_argmax_current":
            if static_subset is None:
                raise ValueError("exact static control lacks its fitted subset")
            nodes = np.asarray(static_subset, dtype=np.int64)
            prediction = int(nodes[np.argmax(row[nodes])])
        else:
            nodes = _round_robin_nodes(step, spec.reporter_budget)
            if spec.arm == "round_robin_latest_cache_argmax":
                cache[nodes] = row[nodes]
                seen[nodes] = True
                available = np.flatnonzero(seen)
                prediction = int(available[np.argmax(cache[available])])
            elif spec.arm == "round_robin_current_argmax":
                prediction = int(nodes[np.argmax(row[nodes])])
            elif spec.arm == "round_robin_current_weighted_grid":
                local_prediction = weighted_grid_prediction(
                    row[nodes], GRID_COORDINATES[nodes]
                )
                prediction = int(nodes[local_prediction])
            else:
                raise ValueError(f"unsupported Örebro control: {spec.arm}")
        predictions.append(prediction)
    return np.asarray(predictions, dtype=np.int64)


def prediction_metrics(
    experiment: OrebroExperiment,
    blocks: tuple[OrebroSignalBlock, ...],
    predictions: np.ndarray,
) -> dict[str, object]:
    release = _release_indices(blocks)
    chosen = predictions[release]
    errors = np.linalg.norm(
        GRID_COORDINATES[chosen] - GRID_COORDINATES[experiment.source_cell_node], axis=1
    )
    early = np.asarray([
        index for index in release if blocks[int(index)].start_s < 1200.0
    ], dtype=np.int64)
    late = np.setdiff1d(release, early, assume_unique=True)
    counts = Counter(int(node) for node in chosen)
    modal = min(counts, key=lambda node: (-counts[node], node))
    return {
        "experiment_id": experiment.condition.experiment_id,
        "target_node": experiment.source_cell_node,
        "target_cell": list(experiment.condition.source_cell),
        "source_strength": experiment.condition.source_strength,
        "artificial_airflow": experiment.condition.artificial_airflow,
        "release_block_count": len(release),
        "mean_grid_error": float(np.mean(errors)),
        "exact_cell_accuracy": float(np.mean(chosen == experiment.source_cell_node)),
        "early_release_mean_grid_error": float(np.mean(np.linalg.norm(
            GRID_COORDINATES[predictions[early]]
            - GRID_COORDINATES[experiment.source_cell_node], axis=1
        ))),
        "late_release_mean_grid_error": float(np.mean(np.linalg.norm(
            GRID_COORDINATES[predictions[late]]
            - GRID_COORDINATES[experiment.source_cell_node], axis=1
        ))),
        "modal_prediction_node": modal,
        "modal_prediction_cell": GRID_COORDINATES[modal].astype(int).tolist(),
        "modal_prediction_fraction": counts[modal] / len(chosen),
        "prediction_sha256": hashlib.sha256(
            np.ascontiguousarray(predictions, dtype="<i2").tobytes()
        ).hexdigest(),
    }


def compute_proxy_ops(
    spec: CandidateSpec | ControlSpec,
    blocks: tuple[OrebroSignalBlock, ...],
) -> int:
    feature_ops = sum(
        feature_compute_ops(spec.feature, block.sample_count, len(NODE_IDS))
        for block in blocks
    )
    if isinstance(spec, CandidateSpec):
        decoder = len(blocks) * len(NODE_IDS) * spec.reporter_budget * 8
    elif spec.arm == "round_robin_current_weighted_grid":
        decoder = len(blocks) * spec.reporter_budget * 8
    else:
        decoder = len(blocks) * spec.reporter_budget
    return int(feature_ops + decoder)


def work_summary(
    spec: CandidateSpec | ControlSpec,
    blocks: tuple[OrebroSignalBlock, ...],
) -> dict[str, int]:
    return {
        "sensing_samples": int(sum(block.sample_count * len(NODE_IDS) for block in blocks)),
        "report_payload_bytes": int(len(blocks) * spec.reporter_budget * 4),
        "compute_proxy_ops": compute_proxy_ops(spec, blocks),
    }


def source_cell_balanced_error(
    experiments: tuple[OrebroExperiment, ...], errors: Mapping[int, float],
) -> float:
    cells = sorted({item.condition.source_cell for item in experiments})
    return float(np.mean([
        np.mean([
            errors[item.condition.experiment_id]
            for item in experiments if item.condition.source_cell == cell
        ])
        for cell in cells
    ]))


def model_summary(
    calibration: OrebroFeatureCalibration, model: FittedRankLikelihood,
) -> dict[str, object]:
    return {
        "calibration_sha256": calibration.model_sha256,
        "model_sha256": model.model_sha256,
        "fit_row_count": model.fit_row_count,
        "fit_observation_count": model.fit_observation_count,
        "fit_residual_mse": model.fit_residual_mse,
        "spec": asdict(model.spec),
    }


__all__ = [
    "CandidateSpec", "ControlSpec", "candidate_predictions", "candidate_specs",
    "compute_proxy_ops", "control_predictions", "control_specs",
    "exact_source_balanced_static_subset", "fit_calibration_and_model", "model_summary", "prediction_metrics",
    "source_cell_balanced_error", "work_summary",
]
