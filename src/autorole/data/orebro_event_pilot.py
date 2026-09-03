"""Bounded parallel-mechanism pilot for native Örebro plume localization."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from typing import Any, Iterable, Mapping

import numpy as np

from autorole.data.orebro_3dsen import (
    NODE_IDS,
    Orebro3DSENData,
    OrebroExperiment,
    RELEASE_START_S,
)
from autorole.data.orebro_event_features import (
    FEATURES,
    OrebroSignalBlock,
    build_signal_blocks,
    feature_compute_ops,
    feature_values,
)
from autorole.data.orebro_event_pilot_config import (
    ARMS,
    SCHEMA,
    validate_orebro_event_pilot_config,
)
from autorole.data.orebro_event_pilot_evaluation import evaluate_orebro_validation


GRID_COORDINATES = np.asarray(
    [(x, y, z) for x in range(3) for y in range(3) for z in range(3)],
    dtype=np.float64,
)


@dataclass(frozen=True)
class FeatureRecipe:
    mechanism: str
    window_seconds: int
    bout_threshold: float
    variance_weight: float

    @property
    def identity(self) -> str:
        return (
            f"{self.mechanism}:w{self.window_seconds}:"
            f"b{self.bout_threshold:g}:v{self.variance_weight:g}"
        )


def _release_indices(blocks: tuple[OrebroSignalBlock, ...]) -> np.ndarray:
    result = np.asarray(
        [index for index, block in enumerate(blocks) if block.start_s >= RELEASE_START_S],
        dtype=np.int64,
    )
    if result.size == 0:
        raise ValueError("Örebro experiment lacks complete release blocks")
    return result


def _feature_matrix(blocks: tuple[OrebroSignalBlock, ...], recipe: FeatureRecipe) -> np.ndarray:
    result = np.asarray([
        feature_values(
            block,
            recipe.mechanism,
            bout_threshold=recipe.bout_threshold,
            variance_weight=recipe.variance_weight,
        )
        for block in blocks
    ])
    if result.shape != (len(blocks), len(NODE_IDS)) or not np.all(np.isfinite(result)):
        raise ValueError("Örebro feature matrix is invalid")
    return result


def _prediction_metrics(
    predictions: np.ndarray,
    target: int,
    release_indices: np.ndarray,
    blocks: tuple[OrebroSignalBlock, ...],
) -> dict[str, Any]:
    selected = predictions[release_indices]
    distances = np.linalg.norm(GRID_COORDINATES[selected] - GRID_COORDINATES[target], axis=1)
    early = np.asarray([
        index for index in release_indices
        if blocks[int(index)].start_s < RELEASE_START_S + 600.0
    ], dtype=np.int64)
    early_distances = np.linalg.norm(
        GRID_COORDINATES[predictions[early]] - GRID_COORDINATES[target], axis=1
    )
    late_mask = np.setdiff1d(release_indices, early, assume_unique=True)
    late_distances = np.linalg.norm(
        GRID_COORDINATES[predictions[late_mask]] - GRID_COORDINATES[target], axis=1
    )
    return {
        "release_block_count": int(len(release_indices)),
        "mean_grid_error": float(np.mean(distances)),
        "exact_cell_accuracy": float(np.mean(selected == target)),
        "early_release_mean_grid_error": (
            float(np.mean(early_distances)) if early_distances.size else None
        ),
        "late_release_mean_grid_error": (
            float(np.mean(late_distances)) if late_distances.size else None
        ),
        "release_block_errors": distances.tolist(),
    }


def _action_digest(actions: list[tuple[int, ...]]) -> str:
    raw = json.dumps(actions, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def simulate_acquisition_arm(
    experiment: OrebroExperiment,
    blocks: tuple[OrebroSignalBlock, ...],
    values: np.ndarray,
    *,
    arm: str,
    k: int,
    static_subset: tuple[int, ...],
    cache_decay: float = 1.0,
    probe_count: int = 1,
    payload_bytes: int = 4,
    mechanism: str,
) -> dict[str, Any]:
    if arm not in ARMS or len(static_subset) != k or len(set(static_subset)) != k:
        raise ValueError("Örebro acquisition arm inputs are invalid")
    if not 0.0 <= cache_decay <= 1.0 or not 0 < probe_count < k:
        raise ValueError("Örebro persistent selector parameters are invalid")
    cache = np.zeros(len(NODE_IDS), dtype=np.float64)
    seen = np.zeros(len(NODE_IDS), dtype=bool)
    last_seen = np.full(len(NODE_IDS), -1, dtype=np.int64)
    predictions, actions, informative = [], [], []
    for step, row in enumerate(values):
        if arm == "exact_train_static":
            chosen = static_subset
        elif arm == "round_robin_cache":
            chosen = tuple((step * k + offset) % len(NODE_IDS) for offset in range(k))
        elif step == 0:
            chosen = static_subset
        else:
            ages = np.where(seen, step - last_seen, step + 1)
            probe_order = sorted(range(len(NODE_IDS)), key=lambda node: (-int(ages[node]), node))
            probes = probe_order[:probe_count]
            exploit = sorted(
                (node for node in range(len(NODE_IDS)) if seen[node] and node not in probes),
                key=lambda node: (-(cache[node] * cache_decay ** int(ages[node])), node),
            )[: k - probe_count]
            fill = [node for node in probe_order if node not in probes and node not in exploit]
            chosen = tuple(probes + exploit + fill[: k - len(probes) - len(exploit)])
        chosen = tuple(sorted(int(node) for node in chosen))
        if len(chosen) != k or len(set(chosen)) != k:
            raise AssertionError("Örebro selector did not emit exactly k unique reporters")
        cache[list(chosen)] = row[list(chosen)]
        seen[list(chosen)] = True
        last_seen[list(chosen)] = step
        available = np.flatnonzero(seen)
        prediction = int(available[np.argmax(cache[available])])
        predictions.append(prediction)
        actions.append(chosen)
        observed = cache[available]
        informative.append(bool(np.max(observed) > np.min(observed)))
    prediction_array = np.asarray(predictions, dtype=np.int64)
    release = _release_indices(blocks)
    metrics = _prediction_metrics(
        prediction_array, experiment.source_cell_node, release, blocks
    )
    release_actions = [actions[int(index)] for index in release]
    changes = [
        len(set(release_actions[index]) ^ set(release_actions[index - 1])) // 2
        for index in range(1, len(release_actions))
    ]
    sensing_samples = sum(block.sample_count * len(NODE_IDS) for block in blocks)
    feature_ops = sum(
        feature_compute_ops(mechanism, block.sample_count, len(NODE_IDS)) for block in blocks
    )
    selection_ops = len(blocks) * (
        k if arm == "exact_train_static" else len(NODE_IDS) + k
    )
    return {
        "experiment_id": experiment.condition.experiment_id,
        **metrics,
        "target_node": experiment.source_cell_node,
        "target_cell": list(experiment.condition.source_cell),
        "target_reported_rate": float(np.mean([
            experiment.source_cell_node in action for action in release_actions
        ])),
        "informative_release_block_rate": float(np.mean(np.asarray(informative)[release])),
        "selection_change_rate": float(np.mean(np.asarray(changes) > 0)) if changes else 0.0,
        "mean_reporters_changed": float(np.mean(changes)) if changes else 0.0,
        "action_sha256": _action_digest(actions),
        "release_selected_nodes": [list(action) for action in release_actions],
        "release_predicted_nodes": prediction_array[release].tolist(),
        "work": {
            "sensing_samples": int(sensing_samples),
            "report_payload_bytes": int(len(blocks) * k * payload_bytes),
            "compute_proxy_ops": int(feature_ops + selection_ops),
        },
    }


def _full_map_row(
    experiment: OrebroExperiment,
    blocks: tuple[OrebroSignalBlock, ...],
    values: np.ndarray,
) -> dict[str, Any]:
    predictions = np.argmax(values, axis=1).astype(np.int64)
    row = _prediction_metrics(
        predictions, experiment.source_cell_node, _release_indices(blocks), blocks
    )
    row.update({
        "experiment_id": experiment.condition.experiment_id,
        "target_node": experiment.source_cell_node,
        "target_cell": list(experiment.condition.source_cell),
        "diagnostic_only": True,
        "current_all_27_nodes": True,
    })
    return row


def _aggregate(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    items = tuple(rows)
    if not items or any(
        row["early_release_mean_grid_error"] is None
        or row["late_release_mean_grid_error"] is None
        for row in items
    ):
        raise ValueError("Örebro aggregate requires complete early and late release blocks")
    work_keys = ("sensing_samples", "report_payload_bytes", "compute_proxy_ops")
    return {
        "experiment_count": len(items),
        "mean_grid_error": float(np.mean([row["mean_grid_error"] for row in items])),
        "mean_exact_cell_accuracy": float(np.mean([row["exact_cell_accuracy"] for row in items])),
        "mean_early_release_grid_error": float(np.mean([
            row["early_release_mean_grid_error"] for row in items
        ])),
        "mean_late_release_grid_error": float(np.mean([
            row["late_release_mean_grid_error"] for row in items
        ])),
        "work": {
            key: int(sum(int(row.get("work", {}).get(key, 0)) for row in items))
            for key in work_keys
        },
    }


def exact_train_static_subset(
    experiments: Iterable[OrebroExperiment],
    blocks_by_id: Mapping[int, tuple[OrebroSignalBlock, ...]],
    values_by_id: Mapping[int, np.ndarray],
    *,
    k: int,
    batch_size: int = 256,
) -> tuple[int, ...]:
    sources = tuple(experiments)
    subsets = tuple(combinations(range(len(NODE_IDS)), k))
    value_rows, distance_rows, weights = [], [], []
    for experiment in sources:
        identifier = experiment.condition.experiment_id
        release = _release_indices(blocks_by_id[identifier])
        value_rows.append(values_by_id[identifier][release])
        distances = np.linalg.norm(
            GRID_COORDINATES - GRID_COORDINATES[experiment.source_cell_node], axis=1
        )
        distance_rows.append(np.broadcast_to(distances, (len(release), len(NODE_IDS))))
        weights.append(np.full(len(release), 1.0 / (len(sources) * len(release))))
    values = np.concatenate(value_rows)
    distances = np.concatenate(distance_rows)
    row_weights = np.concatenate(weights)
    best: tuple[float, float, tuple[int, ...]] | None = None
    for offset in range(0, len(subsets), batch_size):
        candidates = np.asarray(subsets[offset : offset + batch_size], dtype=np.int16)
        selected = values[:, candidates]
        winner_offsets = np.argmax(selected, axis=2)
        winners = np.take_along_axis(
            np.broadcast_to(candidates, (len(values), *candidates.shape)),
            winner_offsets[:, :, None],
            axis=2,
        )[:, :, 0]
        losses = np.sum(
            distances[np.arange(len(values))[:, None], winners] * row_weights[:, None], axis=0
        )
        accuracies = np.sum(
            (distances[np.arange(len(values))[:, None], winners] == 0.0) * row_weights[:, None],
            axis=0,
        )
        for index, subset in enumerate(subsets[offset : offset + batch_size]):
            key = (float(losses[index]), -float(accuracies[index]), subset)
            if best is None or key < best:
                best = key
    if best is None:
        raise AssertionError("Örebro exact static search produced no subset")
    return best[2]


def _evaluate_arm(
    experiments: Iterable[OrebroExperiment],
    blocks_by_id: Mapping[int, tuple[OrebroSignalBlock, ...]],
    values_by_id: Mapping[int, np.ndarray],
    recipe: FeatureRecipe,
    *,
    arm: str,
    k: int,
    static_subset: tuple[int, ...],
    cache_decay: float = 1.0,
    probe_count: int = 1,
) -> dict[str, Any]:
    rows = [
        simulate_acquisition_arm(
            experiment,
            blocks_by_id[experiment.condition.experiment_id],
            values_by_id[experiment.condition.experiment_id],
            arm=arm,
            k=k,
            static_subset=static_subset,
            cache_decay=cache_decay,
            probe_count=probe_count,
            mechanism=recipe.mechanism,
        )
        for experiment in experiments
    ]
    return {
        "arm": arm,
        "recipe": recipe.__dict__,
        "recipe_id": recipe.identity,
        "reporter_budget": k,
        "static_subset": list(static_subset),
        "cache_decay": cache_decay if arm == "persistent_score_probe" else None,
        "probe_count": probe_count if arm == "persistent_score_probe" else None,
        "experiments": rows,
        **_aggregate(rows),
    }


def _fit_feature_recipes(
    train: tuple[OrebroExperiment, ...],
    blocks: Mapping[tuple[int, int], tuple[OrebroSignalBlock, ...]],
    config: Mapping[str, Any],
) -> tuple[dict[int, tuple[FeatureRecipe, ...]], list[dict[str, Any]]]:
    bout = config["features"]["bout"]
    threshold_rows: list[dict[str, Any]] = []
    recipes: dict[int, tuple[FeatureRecipe, ...]] = {}
    for window in config["features"]["window_seconds"]:
        candidates = []
        for threshold in bout["amplitude_threshold_grid_ppm_per_s"]:
            recipe = FeatureRecipe("bout_frequency", int(window), float(threshold), 0.5)
            rows = []
            for experiment in train:
                exp_blocks = blocks[(experiment.condition.experiment_id, int(window))]
                rows.append(_full_map_row(experiment, exp_blocks, _feature_matrix(exp_blocks, recipe)))
            aggregate = _aggregate(rows)
            candidate = {
                "kind": "bout_threshold_candidate",
                "window_seconds": int(window),
                "bout_threshold": float(threshold),
                "train_full_map_mean_grid_error": aggregate["mean_grid_error"],
            }
            threshold_rows.append(candidate)
            candidates.append(candidate)
        threshold = min(candidates, key=lambda row: (
            row["train_full_map_mean_grid_error"], row["bout_threshold"]
        ))["bout_threshold"]
        fusion_candidates = []
        for weight in config["features"]["fusion"]["variance_weight_grid"]:
            recipe = FeatureRecipe(
                "variance_bout_rank_fusion", int(window), float(threshold), float(weight)
            )
            rows = []
            for experiment in train:
                exp_blocks = blocks[(experiment.condition.experiment_id, int(window))]
                rows.append(_full_map_row(experiment, exp_blocks, _feature_matrix(exp_blocks, recipe)))
            fusion_error = float(_aggregate(rows)["mean_grid_error"])
            fusion_candidates.append((fusion_error, float(weight)))
            threshold_rows.append({
                "kind": "fusion_weight_candidate",
                "window_seconds": int(window),
                "bout_threshold": float(threshold),
                "variance_weight": float(weight),
                "train_full_map_mean_grid_error": fusion_error,
            })
        weight = min(fusion_candidates)[1]
        recipes[int(window)] = (
            FeatureRecipe("mean_concentration", int(window), float(threshold), weight),
            FeatureRecipe("population_variance", int(window), float(threshold), weight),
            FeatureRecipe("bout_frequency", int(window), float(threshold), weight),
            FeatureRecipe("variance_bout_rank_fusion", int(window), float(threshold), weight),
        )
        threshold_rows.append({
            "kind": "selected_feature_parameters",
            "window_seconds": int(window),
            "selected_bout_threshold": float(threshold),
            "selected_fusion_variance_weight": float(weight),
        })
    return recipes, threshold_rows


def run_orebro_event_feature_pilot(
    data: Orebro3DSENData, config: Mapping[str, Any]
) -> dict[str, Any]:
    validate_orebro_event_pilot_config(dict(config))
    train_ids = tuple(config["split"]["train_experiments"])
    validation_ids = tuple(config["split"]["validation_experiments"])
    by_id = {item.condition.experiment_id: item for item in data.experiments}
    if (
        tuple(data.opened_partitions) != ("train", "validation")
        or set(by_id) != set(train_ids + validation_ids)
        or not set(config["split"]["unopened_test_experiments"]).issubset(data.unopened_experiment_ids)
    ):
        raise ValueError("Örebro pilot must open exactly train and consumed validation experiments")
    train = tuple(by_id[index] for index in train_ids)
    validation = tuple(by_id[index] for index in validation_ids)
    feature_config = config["features"]
    blocks = {
        (experiment.condition.experiment_id, int(window)): build_signal_blocks(
            experiment,
            window_seconds=int(window),
            minimum_sample_coverage=float(feature_config["minimum_sample_coverage"]),
            raw_half_life_s=float(feature_config["bout"]["raw_ewma_half_life_s"]),
            derivative_half_life_s=float(feature_config["bout"]["derivative_ewma_half_life_s"]),
        )
        for experiment in data.experiments
        for window in feature_config["window_seconds"]
    }
    recipes, feature_fit = _fit_feature_recipes(train, blocks, config)
    matrices = {
        (experiment.condition.experiment_id, recipe.identity): _feature_matrix(
            blocks[(experiment.condition.experiment_id, recipe.window_seconds)], recipe
        )
        for experiment in data.experiments
        for recipe_group in recipes.values()
        for recipe in recipe_group
    }
    full_map_rows, matrix_rows, selector_fit_rows = [], [], []
    control = config["budgeted_control"]
    for window, recipe_group in recipes.items():
        block_map = {identifier: blocks[(identifier, window)] for identifier in by_id}
        for recipe in recipe_group:
            value_map = {
                identifier: matrices[(identifier, recipe.identity)] for identifier in by_id
            }
            for partition, experiments in (("train", train), ("validation", validation)):
                rows = [_full_map_row(
                    experiment, block_map[experiment.condition.experiment_id],
                    value_map[experiment.condition.experiment_id],
                ) for experiment in experiments]
                full_map_rows.append({
                    "partition": partition, "recipe": recipe.__dict__,
                    "recipe_id": recipe.identity, "experiments": rows, **_aggregate(rows),
                })
            for k in control["reporter_budgets"]:
                subset = exact_train_static_subset(train, block_map, value_map, k=int(k))
                for arm in ("exact_train_static", "round_robin_cache"):
                    for partition, experiments in (("train", train), ("validation", validation)):
                        row = _evaluate_arm(
                            experiments, block_map, value_map, recipe,
                            arm=arm, k=int(k), static_subset=subset,
                        )
                        row["partition"] = partition
                        matrix_rows.append(row)
                candidates = []
                for decay in control["cache_decay_grid"]:
                    for probes in control["probe_count_grid"]:
                        row = _evaluate_arm(
                            train, block_map, value_map, recipe,
                            arm="persistent_score_probe", k=int(k), static_subset=subset,
                            cache_decay=float(decay), probe_count=int(probes),
                        )
                        candidates.append(row)
                        selector_fit_rows.append({
                            "recipe_id": recipe.identity,
                            "reporter_budget": int(k),
                            "cache_decay": float(decay),
                            "probe_count": int(probes),
                            "train_mean_grid_error": row["mean_grid_error"],
                            "train_exact_cell_accuracy": row["mean_exact_cell_accuracy"],
                            "compute_proxy_ops": row["work"]["compute_proxy_ops"],
                        })
                selected = min(candidates, key=lambda row: (
                    row["mean_grid_error"], row["compute_proxy_ops"] if "compute_proxy_ops" in row else row["work"]["compute_proxy_ops"],
                    row["cache_decay"], row["probe_count"],
                ))
                selected["partition"] = "train"
                selected["fit_candidate_count"] = len(candidates)
                matrix_rows.append(selected)
                validation_row = _evaluate_arm(
                    validation, block_map, value_map, recipe,
                    arm="persistent_score_probe", k=int(k), static_subset=subset,
                    cache_decay=float(selected["cache_decay"]),
                    probe_count=int(selected["probe_count"]),
                )
                validation_row["partition"] = "validation"
                matrix_rows.append(validation_row)
    train_candidates = [
        row for row in matrix_rows
        if row["partition"] == "train" and row["arm"] == "persistent_score_probe"
    ]
    candidate_train = min(train_candidates, key=lambda row: (
        row["mean_grid_error"], row["work"]["compute_proxy_ops"],
        row["recipe"]["window_seconds"], row["reporter_budget"], row["recipe_id"],
    ))
    candidate = next(
        row for row in matrix_rows
        if row["partition"] == "validation"
        and row["arm"] == "persistent_score_probe"
        and row["recipe_id"] == candidate_train["recipe_id"]
        and row["reporter_budget"] == candidate_train["reporter_budget"]
    )
    evaluation = evaluate_orebro_validation(
        candidate_train, candidate, matrix_rows, full_map_rows, config["gate"]
    )
    return {
        "schema": SCHEMA,
        "test_experiments_opened": False,
        "feature_fit": feature_fit,
        "selector_fit": selector_fit_rows,
        "full_map_diagnostics": full_map_rows,
        "parallel_mechanism_matrix": matrix_rows,
        "selected_candidate_train": candidate_train,
        "selected_candidate_validation": candidate,
        **evaluation,
        "source_manifest": data.source_manifest,
        "split_diagnostics": {
            "train_source_cells": [list(item.condition.source_cell) for item in train],
            "validation_source_cells": [list(item.condition.source_cell) for item in validation],
            "unique_train_source_cells": sorted({item.condition.source_cell for item in train}),
            "validation_cells_unseen_in_train": sorted(
                {item.condition.source_cell for item in validation}
                - {item.condition.source_cell for item in train}
            ),
            "validation_is_consumed_development": True,
            "test_experiments_remain_unopened": [4, 10],
        },
    }


__all__ = [
    "ARMS",
    "FeatureRecipe",
    "exact_train_static_subset",
    "run_orebro_event_feature_pilot",
    "simulate_acquisition_arm",
]
