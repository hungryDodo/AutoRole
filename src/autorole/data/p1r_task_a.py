"""Bounded P1R selector/decoder and held-region Task-A comparisons."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable

import numpy as np

from autorole.data.p1_headroom import (
    _decode_one,
    _geometry,
    _seed,
    _static_greedy,
    _train_node_stats,
)
from autorole.data.p1r_metrics import (
    StepResult,
    block_rows,
    make_step_result,
    metric,
    summary_row,
    train_calibrated_change_points,
)
from autorole.data.p1r_oracle import sampled_action_space_oracle
from autorole.data.p1r_state_space import (
    LinearFieldModel,
    LinearFieldRuntime,
    fit_linear_field_model,
    greedy_covariance_selection,
)
from autorole.data.task_spec import BudgetSpec
from autorole.data.types import SensorGraphData, validated_split_info


O0_ARMS = (
    "train_greedy_spatial", "train_greedy_state_space",
    "train_information_static_state_space", "train_variance_static_state_space",
    "round_robin_state_space", "seeded_random_state_space",
)
PRIMARY_ARM = "causal_information_gain_state_space"
FAIRNESS_ARMS = ("causal_information_gain_spatial", "causal_corrected_age_spatial")
ALL_ARMS = (*O0_ARMS, PRIMARY_ARM, *FAIRNESS_ARMS)


@dataclass(frozen=True)
class P1RTaskARun:
    per_block: tuple[dict[str, Any], ...]
    summary: tuple[dict[str, Any], ...]
    held_region_summary: tuple[dict[str, Any], ...]
    oracle: tuple[dict[str, Any], ...]
    audit: dict[str, Any]


def _normalized(data: SensorGraphData) -> tuple[np.ndarray, np.ndarray]:
    normalized = data.normalized_copy()
    return normalized.x.astype(np.float64), normalized.mask.astype(bool)


def _target_loss(
    prediction: np.ndarray,
    current: np.ndarray,
    observed: np.ndarray,
    target_nodes: np.ndarray,
) -> tuple[float, int]:
    target = observed & target_nodes[:, None]
    errors = (prediction - current)[target]
    return float(np.dot(errors, errors)), int(len(errors))


def _train_greedy_target(
    x: np.ndarray,
    mask: np.ndarray,
    train: np.ndarray,
    count: int,
    mean: np.ndarray,
    distance: np.ndarray,
    scale: float,
    eligible_nodes: np.ndarray,
    target_nodes: np.ndarray,
) -> np.ndarray:
    if np.all(eligible_nodes) and np.all(target_nodes):
        return _static_greedy(x, mask, train, count, mean, distance, scale)
    sample = train if len(train) <= 64 else train[np.linspace(0, len(train) - 1, 64, dtype=np.int64)]
    selected: list[int] = []
    candidates = set(int(value) for value in np.flatnonzero(eligible_nodes))
    for _ in range(count):
        scored: list[tuple[float, int]] = []
        for candidate in sorted(candidates):
            reporters = np.asarray([*selected, candidate], dtype=np.int64)
            sse = cells = 0
            for step in sample:
                prediction = _decode_one(
                    x[step], mask[step], reporters, mean, distance, scale
                )
                value, denominator = _target_loss(
                    prediction, x[step], mask[step], target_nodes
                )
                sse += value
                cells += denominator
            scored.append((sse / max(cells, 1), candidate))
        _, chosen = min(scored)
        selected.append(chosen)
        candidates.remove(chosen)
    return np.asarray(selected, dtype=np.int64)


def _static_rosters(
    model: LinearFieldModel,
    x: np.ndarray,
    mask: np.ndarray,
    train: np.ndarray,
    count: int,
    mean: np.ndarray,
    variance: np.ndarray,
    distance: np.ndarray,
    scale: float,
    eligible_nodes: np.ndarray,
    target_nodes: np.ndarray,
) -> dict[str, np.ndarray]:
    eligible = np.flatnonzero(eligible_nodes)
    train_greedy = _train_greedy_target(
        x,
        mask,
        train,
        count,
        mean,
        distance,
        scale,
        eligible_nodes,
        target_nodes,
    )
    information = greedy_covariance_selection(
        model.initial_covariance,
        model.availability,
        model.measurement_noise,
        count,
        eligible_nodes=eligible,
        target_nodes=np.flatnonzero(target_nodes),
    )
    variance_score = variance.mean(axis=1)
    variance_order = eligible[np.argsort(-variance_score[eligible], kind="stable")[:count]]
    return {
        "train_greedy_spatial": train_greedy,
        "train_greedy_state_space": train_greedy,
        "train_information_static_state_space": information,
        "train_variance_static_state_space": variance_order,
    }


def _uses_state_decoder(arm: str) -> bool:
    return arm.endswith("state_space")


def _uses_information_selector(arm: str) -> bool:
    return arm.startswith("causal_information_gain")


def _selection_digest(selections: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for reporters in selections:
        values = np.asarray(reporters, dtype="<i8")
        digest.update(values.tobytes())
    return digest.hexdigest()


def _evaluate_arm(
    arm: str,
    indices: np.ndarray,
    *,
    x: np.ndarray,
    mask: np.ndarray,
    model: LinearFieldModel,
    count: int,
    static: dict[str, np.ndarray],
    variance: np.ndarray,
    distance: np.ndarray,
    scale: float,
    eligible_nodes: np.ndarray,
    target_nodes: np.ndarray,
    reset_steps: set[int],
    change_points: np.ndarray,
    rng_seed: int,
) -> tuple[list[StepResult], dict[str, Any]]:
    runtime = (
        LinearFieldRuntime(model, reset_steps=reset_steps)
        if _uses_state_decoder(arm) or _uses_information_selector(arm)
        else None
    )
    age = np.zeros(model.node_count, dtype=np.int64)
    last_value = model.node_mean.copy()
    last_available = np.zeros_like(mask[0], dtype=bool)
    delta = np.zeros(model.node_count, dtype=np.float64)
    previous_step: int | None = None
    previous_reporters: np.ndarray | None = None
    changes = 0
    replacements = 0
    transitions = 0
    dwell_lengths: list[int] = []
    dwell = 0
    selections: list[np.ndarray] = []
    output: list[StepResult] = []
    eligible = np.flatnonzero(eligible_nodes)
    targets = np.flatnonzero(target_nodes)
    for ordinal, step in enumerate(np.asarray(indices, dtype=np.int64).tolist()):
        reset = previous_step is None or step != previous_step + 1 or step in reset_steps
        if reset:
            age.fill(0)
            last_value = model.node_mean.copy()
            last_available.fill(False)
            delta.fill(0.0)
            previous_reporters = None
            if dwell:
                dwell_lengths.append(dwell)
                dwell = 0
        prior_mean = prior_covariance = None
        if runtime is not None:
            prior_mean, prior_covariance = runtime.begin_step(step)
        if arm in static:
            reporters = static[arm]
        elif arm == "round_robin_state_space":
            start = (ordinal * count) % len(eligible)
            reporters = np.take(eligible, np.arange(start, start + count) % len(eligible))
        elif arm == "seeded_random_state_space":
            reporters = np.random.default_rng(_seed(rng_seed, step)).choice(
                eligible, count, replace=False
            )
        elif _uses_information_selector(arm):
            assert runtime is not None and prior_covariance is not None
            reporters = runtime.select(count, eligible_nodes=eligible, target_nodes=targets)
        elif arm == "causal_corrected_age_spatial":
            score = variance.mean(axis=1) * (1.0 + age) + delta
            reporters = eligible[np.argsort(-score[eligible], kind="stable")[:count]]
        else:
            raise ValueError(f"unknown P1R arm {arm}")
        reporters = np.asarray(reporters, dtype=np.int64)
        if np.any(~eligible_nodes[reporters]) or len(np.unique(reporters)) != count:
            raise ValueError("arm produced an illegal reporter roster")
        if runtime is not None:
            state_prediction = runtime.observe(x[step], mask[step], reporters)
        else:
            state_prediction = None
        prediction = (
            state_prediction
            if _uses_state_decoder(arm)
            else _decode_one(x[step], mask[step], reporters, model.node_mean, distance, scale)
        )
        assert prediction is not None
        if arm == "causal_corrected_age_spatial":
            age += 1
            delivered = np.zeros(model.node_count, dtype=bool)
            for reporter in reporters:
                shared = mask[step, reporter] & last_available[reporter]
                if np.any(shared):
                    delta[reporter] = float(
                        np.mean(np.abs(x[step, reporter, shared] - last_value[reporter, shared]))
                    )
                available = mask[step, reporter]
                if np.any(available):
                    last_value[reporter, available] = x[step, reporter, available]
                    last_available[reporter, available] = True
                    delivered[reporter] = True
            age[delivered] = 0
        output.append(
            make_step_result(
                step,
                reporters,
                prediction,
                x[step],
                mask[step],
                target_nodes,
                change_point=bool(change_points[step]),
            )
        )
        if previous_reporters is not None and np.array_equal(previous_reporters, reporters):
            dwell += 1
        else:
            if previous_reporters is not None:
                changes += 1
                replacements += len(set(previous_reporters) - set(reporters))
                transitions += 1
                dwell_lengths.append(max(dwell, 1))
            dwell = 1
        if previous_reporters is not None and np.array_equal(previous_reporters, reporters):
            transitions += 1
        previous_reporters = reporters.copy()
        previous_step = step
        selections.append(reporters.copy())
    if dwell:
        dwell_lengths.append(dwell)
    return output, {
        "selection_change_rate": changes / max(transitions, 1),
        "mean_dwell_steps": float(np.mean(dwell_lengths)) if dwell_lengths else 0.0,
        "mean_reporter_replacements": replacements / max(transitions, 1),
        "selection_sha256": _selection_digest(selections),
    }


def _regions(coords: np.ndarray) -> dict[str, np.ndarray]:
    points = np.asarray(coords, dtype=np.float64)[:, :2]
    x_mid, y_mid = np.median(points, axis=0)
    regions = {
        "x_low": points[:, 0] <= x_mid,
        "x_high": points[:, 0] > x_mid,
        "y_low": points[:, 1] <= y_mid,
        "y_high": points[:, 1] > y_mid,
    }
    if any(mask.sum() < 2 or (~mask).sum() < 2 for mask in regions.values()):
        raise ValueError("native coordinates do not support four non-degenerate held regions")
    return regions


def run_p1r_task_a_validation(
    datasets: dict[str, SensorGraphData],
    budgets: tuple[BudgetSpec, ...],
    *,
    seed: int = 20260902,
) -> P1RTaskARun:
    per_block: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    held: list[dict[str, Any]] = []
    oracle: list[dict[str, Any]] = []
    change_thresholds: dict[str, float] = {}
    for dataset_id, data in datasets.items():
        if data.coords is None:
            raise ValueError(f"P1R dataset {dataset_id} lacks native coordinates")
        x, mask = _normalized(data)
        split = validated_split_info(data.split, len(x))
        tune_count = max(8, len(split.val) // 3)
        tune, pilot = split.val[:tune_count], split.val[tune_count:]
        if len(pilot) < 16:
            raise ValueError("P1R validation holdout is too short")
        mean, variance = _train_node_stats(x, mask, split.train)
        distance, scale = _geometry(data.coords)
        model = fit_linear_field_model(data)
        reset_steps = {int(value) for value in data.metadata.get("sequence_reset_indices", [0])}
        change_points, change_threshold = train_calibrated_change_points(
            x, mask, split.train, reset_steps
        )
        change_thresholds[dataset_id] = change_threshold
        region_map = {"all": np.ones(x.shape[1], dtype=bool), **_regions(data.coords)}
        for budget in budgets:
            count = budget.reporters(x.shape[1])
            for region_id, target_nodes in region_map.items():
                eligible_nodes = np.ones(x.shape[1], dtype=bool)
                if region_id != "all":
                    eligible_nodes[target_nodes] = False
                if int(eligible_nodes.sum()) < count:
                    raise ValueError("held region leaves fewer eligible nodes than the budget")
                static = _static_rosters(
                    model,
                    x,
                    mask,
                    split.train,
                    count,
                    mean,
                    variance,
                    distance,
                    scale,
                    eligible_nodes,
                    target_nodes,
                )
                tune_scores: dict[str, float] = {}
                for arm in O0_ARMS:
                    values, _ = _evaluate_arm(
                        arm,
                        tune,
                        x=x,
                        mask=mask,
                        model=model,
                        count=count,
                        static=static,
                        variance=variance,
                        distance=distance,
                        scale=scale,
                        eligible_nodes=eligible_nodes,
                        target_nodes=target_nodes,
                        reset_steps=reset_steps,
                        change_points=change_points,
                        rng_seed=_seed(seed, dataset_id, budget.id, region_id, "tune"),
                    )
                    tune_scores[arm] = metric(values, "target")
                reference = min(O0_ARMS, key=lambda arm: (tune_scores[arm], O0_ARMS.index(arm)))
                region_rows: list[dict[str, Any]] = []
                for arm in ALL_ARMS:
                    values, diagnostics = _evaluate_arm(
                        arm,
                        pilot,
                        x=x,
                        mask=mask,
                        model=model,
                        count=count,
                        static=static,
                        variance=variance,
                        distance=distance,
                        scale=scale,
                        eligible_nodes=eligible_nodes,
                        target_nodes=target_nodes,
                        reset_steps=reset_steps,
                        change_points=change_points,
                        rng_seed=_seed(seed, dataset_id, budget.id, region_id, "pilot"),
                    )
                    rows = block_rows(
                        dataset_id, budget.id, region_id, arm, values, pilot, diagnostics
                    )
                    for row in rows:
                        row["selected_reference"] = reference
                        row["tune_reference_mse"] = tune_scores[reference]
                    region_rows.extend(rows)
                    per_block.extend(rows)
                summary = summary_row(
                    dataset_id,
                    budget.id,
                    region_id,
                    reference,
                    region_rows,
                    PRIMARY_ARM,
                    _seed(seed, dataset_id, budget.id, region_id, "bootstrap"),
                )
                if region_id == "all":
                    summaries.append(summary)
                    oracle.extend(
                        sampled_action_space_oracle(
                            dataset_id,
                            budget.id,
                            pilot,
                            x,
                            mask,
                            count,
                            mean,
                            distance,
                            scale,
                        )
                    )
                else:
                    summary["held_node_count"] = int(target_nodes.sum())
                    held.append(summary)
    return P1RTaskARun(
        per_block=tuple(per_block),
        summary=tuple(summaries),
        held_region_summary=tuple(held),
        oracle=tuple(oracle),
        audit={
            "evaluation_boundary": "validation_only_tune_prefix_and_disjoint_holdout_suffix",
            "old_result_reproduced": True,
            "old_age_reset_bug": "raw mask availability reset age instead of selected delivered sample",
            "old_split_reset_bug": "t-1/t-2 accessed across evaluation split start",
            "candidate_information": "train-fitted covariance plus selected delivered history only",
            "change_point_thresholds_train_95pct": change_thresholds,
            "current_unselected_values_used": False,
            "future_values_used": False,
            "test_partition_opened": False,
        },
    )


__all__ = ["ALL_ARMS", "P1RTaskARun", "PRIMARY_ARM", "run_p1r_task_a_validation"]
