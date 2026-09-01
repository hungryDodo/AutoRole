"""Bounded Task-A headroom screen with causal cuts and paired blocks."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from autorole.data.task_spec import BudgetSpec
from autorole.data.types import SensorGraphData, validated_split_info


O0_ARMS = ("train_greedy_static", "train_variance_static", "round_robin", "seeded_random")
O2_ARM = "causal_global_uncertainty_age"
O1_ARM = "outcome_aware_residual_ceiling"
NEGATIVE_CONTROLS = ("wrong_coordinates", "shuffled_mapping", "no_spatial_mixing", "destroy_cross_node")


@dataclass(frozen=True)
class HeadroomRun:
    per_block: tuple[dict[str, Any], ...]
    summary: tuple[dict[str, Any], ...]
    negative_controls: tuple[dict[str, Any], ...]


def _seed(*parts: object) -> int:
    payload = "\x1f".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _normalized(data: SensorGraphData) -> tuple[np.ndarray, np.ndarray]:
    normalized = data.normalized_copy()
    return normalized.x.astype(np.float64), normalized.mask.astype(bool)


def _train_node_stats(x: np.ndarray, mask: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    observed = mask[train]
    count = observed.sum(axis=0)
    mean = np.divide(
        (x[train] * observed).sum(axis=0),
        count,
        out=np.zeros(x.shape[1:], dtype=np.float64),
        where=count > 0,
    )
    variance = np.divide(
        (((x[train] - mean) ** 2) * observed).sum(axis=0),
        count,
        out=np.zeros(x.shape[1:], dtype=np.float64),
        where=count > 0,
    )
    return mean, variance


def _geometry(coords: np.ndarray) -> tuple[np.ndarray, float]:
    points = np.asarray(coords, dtype=np.float64)[:, :2]
    distance = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    positive = distance[distance > 0]
    if not len(positive) or not np.all(np.isfinite(distance)):
        raise ValueError("Task A requires finite non-degenerate native coordinates")
    return distance, float(np.median(positive))


def _decode_one(
    current: np.ndarray,
    observed: np.ndarray,
    reporters: np.ndarray,
    node_mean: np.ndarray,
    distance: np.ndarray,
    length_scale: float,
    *,
    mapping: np.ndarray | None = None,
    no_mixing: bool = False,
) -> np.ndarray:
    prediction = node_mean.copy()
    if no_mixing:
        prediction[reporters] = np.where(observed[reporters], current[reporters], prediction[reporters])
        return prediction
    source_values = current[reporters if mapping is None else mapping]
    source_masks = observed[reporters if mapping is None else mapping]
    weights = np.exp(-distance[:, reporters] / max(length_scale, 1e-9))
    for channel in range(current.shape[1]):
        valid = source_masks[:, channel]
        if np.any(valid):
            channel_weights = weights[:, valid]
            anomalies = source_values[valid, channel] - node_mean[reporters[valid], channel]
            denominator = channel_weights.sum(axis=1)
            update = np.divide(
                channel_weights @ anomalies,
                denominator,
                out=np.zeros(len(current), dtype=np.float64),
                where=denominator > 0,
            )
            prediction[:, channel] += update
    prediction[reporters] = np.where(observed[reporters], current[reporters], prediction[reporters])
    return prediction


def _loss(prediction: np.ndarray, current: np.ndarray, observed: np.ndarray) -> tuple[float, int]:
    errors = (prediction - current)[observed]
    return float(np.dot(errors, errors)), int(len(errors))


def _static_greedy(
    x: np.ndarray,
    mask: np.ndarray,
    train: np.ndarray,
    count: int,
    mean: np.ndarray,
    distance: np.ndarray,
    scale: float,
) -> np.ndarray:
    sample = train if len(train) <= 192 else train[np.linspace(0, len(train) - 1, 192, dtype=np.int64)]
    selected: list[int] = []
    candidates = set(range(x.shape[1]))
    for _ in range(count):
        scores = []
        for candidate in sorted(candidates):
            reporters = np.asarray([*selected, candidate], dtype=np.int64)
            sse = cells = 0
            for step in sample:
                step_sse, step_cells = _loss(
                    _decode_one(x[step], mask[step], reporters, mean, distance, scale),
                    x[step],
                    mask[step],
                )
                sse += step_sse; cells += step_cells
            scores.append((sse / max(cells, 1), candidate))
        _, best = min(scores)
        selected.append(best); candidates.remove(best)
    return np.asarray(selected, dtype=np.int64)


def _selector(
    arm: str,
    *,
    step: int,
    ordinal: int,
    count: int,
    node_count: int,
    static: dict[str, np.ndarray],
    x: np.ndarray,
    mask: np.ndarray,
    variance: np.ndarray,
    age: np.ndarray,
    rng_seed: int,
) -> np.ndarray:
    if arm in static:
        return static[arm]
    if arm == "round_robin":
        return (np.arange(count, dtype=np.int64) + ordinal * count) % node_count
    if arm == "seeded_random":
        return np.random.default_rng(_seed(rng_seed, step)).choice(node_count, count, replace=False)
    if arm == O1_ARM:
        residual = np.where(mask[step], (x[step] - static["node_mean"]) ** 2, 0.0)
        return np.argsort(-residual.mean(axis=1), kind="stable")[:count]
    if arm == O2_ARM:
        previous = max(0, step - 1); earlier = max(0, step - 2)
        valid = mask[previous] & mask[earlier]
        change = np.where(valid, np.abs(x[previous] - x[earlier]), 0.0).mean(axis=1)
        score = variance.mean(axis=1) * (1.0 + age) + change
        return np.argsort(-score, kind="stable")[:count]
    raise ValueError(f"unknown headroom arm {arm}")


def _evaluate_arm(
    arm: str,
    indices: np.ndarray,
    *,
    x: np.ndarray,
    mask: np.ndarray,
    count: int,
    static: dict[str, np.ndarray],
    variance: np.ndarray,
    distance: np.ndarray,
    scale: float,
    rng_seed: int,
    negative: str | None = None,
) -> tuple[list[tuple[float, int]], float]:
    node_count = x.shape[1]
    age = np.zeros(node_count, dtype=np.float64)
    rows: list[tuple[float, int]] = []
    previous: np.ndarray | None = None
    selection_changes = 0
    permutation = np.random.default_rng(_seed(rng_seed, negative)).permutation(node_count)
    active_distance = distance[np.ix_(permutation, permutation)] if negative == "wrong_coordinates" else distance
    for ordinal, step in enumerate(indices.tolist()):
        candidates = [arm]
        if arm == O1_ARM:
            candidates = [*O0_ARMS, O2_ARM, O1_ARM]
        reporter_candidates = [
            _selector(
                candidate,
                step=step,
                ordinal=ordinal,
                count=count,
                node_count=node_count,
                static=static,
                x=x,
                mask=mask,
                variance=variance,
                age=age,
                rng_seed=rng_seed,
            )
            for candidate in candidates
        ]
        if arm == O1_ARM:
            evaluated = []
            for candidate_reporters in reporter_candidates:
                candidate_prediction = _decode_one(
                    x[step], mask[step], candidate_reporters, static["node_mean"],
                    active_distance, scale,
                )
                evaluated.append(
                    (_loss(candidate_prediction, x[step], mask[step]), candidate_reporters, candidate_prediction)
                )
            _, reporters, prediction = min(evaluated, key=lambda value: value[0][0] / max(value[0][1], 1))
        else:
            reporters = reporter_candidates[0]
        mapping = reporters[np.random.default_rng(_seed(rng_seed, step, "mapping")).permutation(len(reporters))] if negative == "shuffled_mapping" else None
        if arm != O1_ARM:
            prediction = _decode_one(
                x[step],
                mask[step],
                reporters,
                static["node_mean"],
                active_distance,
                scale,
                mapping=mapping,
                no_mixing=negative == "no_spatial_mixing",
            )
        rows.append(_loss(prediction, x[step], mask[step]))
        selection_changes += int(previous is not None and not np.array_equal(previous, reporters))
        previous = reporters
        age += 1.0; age[mask[step].any(axis=1)] = 0.0
    return rows, selection_changes / max(len(indices) - 1, 1)


def _blocks(indices: np.ndarray, count: int = 8) -> list[np.ndarray]:
    blocks = [value for value in np.array_split(indices, count) if len(value)]
    if len(blocks) != count:
        raise ValueError("Task A evaluation split is too short for eight blocks")
    return blocks


def _block_rows(
    dataset_id: str,
    budget: BudgetSpec,
    arm: str,
    losses: list[tuple[float, int]],
    blocks: list[np.ndarray],
    indices: np.ndarray,
    selection_change_rate: float,
) -> list[dict[str, Any]]:
    lookup = {int(step): value for step, value in zip(indices, losses, strict=True)}
    output = []
    for block_id, block in enumerate(blocks):
        sse = float(sum(lookup[int(step)][0] for step in block))
        cells = int(sum(lookup[int(step)][1] for step in block))
        output.append(
            {
                "dataset_id": dataset_id,
                "budget_id": budget.id,
                "budget_mode": budget.mode,
                "reporters": budget.reporters(int(max(indices.size, 2))) if False else None,
                "arm": arm,
                "block": block_id,
                "start_step": int(block[0]),
                "stop_step_exclusive": int(block[-1]) + 1,
                "sse": sse,
                "cells": cells,
                "mse": sse / cells,
                "selection_change_rate": selection_change_rate,
            }
        )
    return output


def _bootstrap(improvements: np.ndarray, seed: int, samples: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(improvements, size=(samples, len(improvements)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def run_task_a_headroom(
    datasets: dict[str, SensorGraphData],
    budgets: tuple[BudgetSpec, ...],
    *,
    seed: int = 20260901,
) -> HeadroomRun:
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    negative_rows: list[dict[str, Any]] = []
    for dataset_id, data in datasets.items():
        if data.coords is None:
            raise ValueError(f"Task A dataset {dataset_id} has no native coordinates")
        x, mask = _normalized(data)
        split = validated_split_info(data.split, len(x))
        mean, variance = _train_node_stats(x, mask, split.train)
        distance, scale = _geometry(data.coords)
        for budget in budgets:
            reporter_count = budget.reporters(x.shape[1])
            static = {
                "node_mean": mean,
                "train_greedy_static": _static_greedy(x, mask, split.train, reporter_count, mean, distance, scale),
                "train_variance_static": np.argsort(-variance.mean(axis=1), kind="stable")[:reporter_count],
            }
            validation_scores: dict[str, float] = {}
            for arm in O0_ARMS:
                loss, _ = _evaluate_arm(
                    arm, split.val, x=x, mask=mask, count=reporter_count, static=static,
                    variance=variance, distance=distance, scale=scale, rng_seed=_seed(seed, dataset_id, budget.id, "val"),
                )
                validation_scores[arm] = sum(value for value, _ in loss) / sum(cells for _, cells in loss)
            reference = min(O0_ARMS, key=lambda arm: (validation_scores[arm], O0_ARMS.index(arm)))
            blocks = _blocks(split.test)
            arm_losses: dict[str, list[tuple[float, int]]] = {}
            for arm in (*O0_ARMS, O2_ARM, O1_ARM):
                loss, changes = _evaluate_arm(
                    arm, split.test, x=x, mask=mask, count=reporter_count, static=static,
                    variance=variance, distance=distance, scale=scale, rng_seed=_seed(seed, dataset_id, budget.id, "test"),
                )
                arm_losses[arm] = loss
                rows = _block_rows(dataset_id, budget, arm, loss, blocks, split.test, changes)
                for row in rows:
                    row["reporters"] = reporter_count
                    row["selected_reference"] = reference
                all_rows.extend(rows)
            reference_mse = np.asarray([row["mse"] for row in all_rows if row["dataset_id"] == dataset_id and row["budget_id"] == budget.id and row["arm"] == reference])
            causal_mse = np.asarray([row["mse"] for row in all_rows if row["dataset_id"] == dataset_id and row["budget_id"] == budget.id and row["arm"] == O2_ARM])
            ceiling_mse = np.asarray([row["mse"] for row in all_rows if row["dataset_id"] == dataset_id and row["budget_id"] == budget.id and row["arm"] == O1_ARM])
            improvement = (reference_mse - causal_mse) / reference_mse
            lower, upper = _bootstrap(improvement, _seed(seed, dataset_id, budget.id, "bootstrap"))
            summaries.append(
                {
                    "dataset_id": dataset_id,
                    "budget_id": budget.id,
                    "reporters": reporter_count,
                    "selected_reference": reference,
                    "validation_reference_mse": validation_scores[reference],
                    "reference_test_mse": float(reference_mse.mean()),
                    "o2_lite_test_mse": float(causal_mse.mean()),
                    "o1_ceiling_test_mse": float(ceiling_mse.mean()),
                    "relative_improvement": float(improvement.mean()),
                    "o1_relative_improvement": float(
                        ((reference_mse - ceiling_mse) / reference_mse).mean()
                    ),
                    "paired_bootstrap_95_low": lower,
                    "paired_bootstrap_95_high": upper,
                    "blocks_above_2pct": int(np.sum(improvement >= 0.02)),
                    "blocks_above_5pct": int(np.sum(improvement >= 0.05)),
                    "blocks_above_10pct": int(np.sum(improvement >= 0.10)),
                    "stable_positive": bool(lower > 0),
                    "practically_meaningful_5pct": bool(improvement.mean() >= 0.05),
                }
            )
            for negative in NEGATIVE_CONTROLS:
                negative_x, negative_mask = x, mask
                if negative == "destroy_cross_node":
                    negative_x = x.copy(); negative_mask = mask.copy()
                    rng = np.random.default_rng(_seed(seed, dataset_id, budget.id, negative))
                    for node in range(x.shape[1]):
                        permuted = split.test[rng.permutation(len(split.test))]
                        negative_x[split.test, node] = x[permuted, node]
                        negative_mask[split.test, node] = mask[permuted, node]
                loss, _ = _evaluate_arm(
                    O2_ARM, split.test, x=negative_x, mask=negative_mask, count=reporter_count,
                    static=static, variance=variance, distance=distance, scale=scale,
                    rng_seed=_seed(seed, dataset_id, budget.id, negative), negative=None if negative == "destroy_cross_node" else negative,
                )
                mse = sum(value for value, _ in loss) / sum(cells for _, cells in loss)
                negative_rows.append(
                    {
                        "dataset_id": dataset_id,
                        "budget_id": budget.id,
                        "control": negative,
                        "mse": mse,
                        "relative_to_unmodified_o2": mse / float(causal_mse.mean()) - 1.0,
                    }
                )
    return HeadroomRun(tuple(all_rows), tuple(summaries), tuple(negative_rows))


def write_headroom(run: HeadroomRun, output_dir: str | Path) -> None:
    destination = Path(output_dir); destination.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("per_block_results.csv", run.per_block),
        ("summary.csv", run.summary),
        ("negative_controls.csv", run.negative_controls),
    ):
        with (destination / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (destination / "headroom.json").write_text(
        json.dumps({"summary": run.summary, "negative_controls": run.negative_controls}, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


__all__ = ["HeadroomRun", "run_task_a_headroom", "write_headroom"]
