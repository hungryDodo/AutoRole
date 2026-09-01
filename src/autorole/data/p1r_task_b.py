"""Bounded validation-only persistent-fault recovery pilot for native spatial data."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np

from autorole.data.p1_headroom import _geometry, _seed, _static_greedy, _train_node_stats
from autorole.data.p1r_fault_runtime import (
    FaultRuntimeModel,
    RobustFieldRuntime,
    fit_fault_runtime_model,
)
from autorole.data.p1r_fault_tape import (
    PILOT_FAULT_FAMILIES,
    TUNE_FAULT_FAMILIES,
    FaultTape,
    build_persistent_fault_tape,
    train_location_scale,
)
from autorole.data.p1r_task_b_metrics import (
    FaultStepResult,
    block_rows,
    make_fault_step_result,
    paired_task_comparison,
    summarize_arm,
)
from autorole.data.task_spec import BudgetSpec
from autorole.data.types import SensorGraphData, validated_split_info


PLAIN_STATIC = "train_greedy_plain_static"
ROBUST_STATIC = "train_greedy_robust_static"
PERIODIC = "periodic_rotation_robust"
RANDOM = "seeded_random_robust"
INFORMATION = "causal_information_gain_robust"
DIRECT = "direct_fault_belief_selection"
PRIMARY_ARM = "persistent_fault_belief_replacement"
CONTROL_ARMS = (PLAIN_STATIC, ROBUST_STATIC, PERIODIC, RANDOM, INFORMATION, DIRECT)
NON_FAULT_ADAPTIVE_ARMS = (PLAIN_STATIC, ROBUST_STATIC, PERIODIC, RANDOM, INFORMATION)
ALL_ARMS = (*CONTROL_ARMS, PRIMARY_ARM)

PERIODIC_CADENCE = 4
PERSISTENT_MIN_DWELL = 4
FAULT_BELIEF_TRIGGER = 0.45


@dataclass(frozen=True)
class P1RTaskBRun:
    decision: str
    arm_summaries: tuple[dict[str, Any], ...]
    per_block: tuple[dict[str, Any], ...]
    interval_rows: tuple[dict[str, Any], ...]
    comparisons: tuple[dict[str, Any], ...]
    tune_selection: tuple[dict[str, Any], ...]
    audit: dict[str, Any]


def _normalized(data: SensorGraphData) -> tuple[np.ndarray, np.ndarray]:
    normalized = data.normalized_copy()
    return normalized.x.astype(np.float64), normalized.mask.astype(bool)


def _selection_digest(selections: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for row in selections:
        digest.update(np.asarray(row, dtype="<i8").tobytes())
    return digest.hexdigest()


def _periodic_reporters(
    ordinal: int, count: int, node_count: int, *, random_seed: int | None
) -> np.ndarray:
    period = ordinal // PERIODIC_CADENCE
    if random_seed is None:
        start = (period * count) % node_count
        return np.take(
            np.arange(node_count, dtype=np.int64),
            np.arange(start, start + count) % node_count,
        )
    return np.random.default_rng(_seed(random_seed, period)).choice(
        node_count, count, replace=False
    )


def _persistent_reporters(
    runtime: RobustFieldRuntime,
    roster: np.ndarray,
    dwell: int,
) -> tuple[np.ndarray, int]:
    if dwell < PERSISTENT_MIN_DWELL:
        return roster, dwell + 1
    beliefs = runtime.fault_belief[roster]
    if float(np.max(beliefs)) < FAULT_BELIEF_TRIGGER:
        return roster, dwell + 1
    replaced_index = int(np.argmax(beliefs))
    ranking = runtime.ranking(use_fault_belief=True)
    replacement = next((int(node) for node in ranking if node not in set(roster)), None)
    if replacement is None:
        return roster, dwell + 1
    updated = roster.copy()
    updated[replaced_index] = replacement
    return updated, 0


def _evaluate_arm(
    arm: str,
    indices: np.ndarray,
    tape: FaultTape,
    model: FaultRuntimeModel,
    static_reporters: np.ndarray,
    count: int,
    reset_steps: set[int],
    *,
    seed: int,
    clean_twin: bool,
    privileged_avoid_current_fault: bool = False,
) -> tuple[list[FaultStepResult], dict[str, Any]]:
    runtime = RobustFieldRuntime(model, reset_steps=reset_steps)
    values = tape.clean_values if clean_twin else tape.corrupt_values
    observed = tape.clean_mask if clean_twin else tape.corrupt_mask
    roster = np.asarray(static_reporters, dtype=np.int64).copy()
    dwell = 0
    previous: np.ndarray | None = None
    changes = replacements = 0
    dwell_lengths: list[int] = []
    current_dwell = 0
    selections: list[np.ndarray] = []
    output: list[FaultStepResult] = []
    for ordinal, absolute_step in enumerate(np.asarray(indices, dtype=np.int64).tolist()):
        runtime.begin_step(absolute_step)
        if runtime.last_reset:
            roster = np.asarray(static_reporters, dtype=np.int64).copy()
            dwell = 0
        if arm in {PLAIN_STATIC, ROBUST_STATIC}:
            reporters = static_reporters
        elif arm == PERIODIC:
            reporters = _periodic_reporters(ordinal, count, model.field.node_count, random_seed=None)
        elif arm == RANDOM:
            reporters = _periodic_reporters(
                ordinal, count, model.field.node_count, random_seed=seed
            )
        elif arm == INFORMATION:
            reporters = runtime.ranking(use_fault_belief=False)[:count]
        elif arm == DIRECT:
            reporters = runtime.ranking(use_fault_belief=True)[:count]
        elif arm == PRIMARY_ARM:
            roster, dwell = _persistent_reporters(runtime, roster, dwell)
            reporters = roster
        else:
            raise ValueError(f"unknown Task-B arm {arm}")
        reporters = np.asarray(reporters, dtype=np.int64)
        if privileged_avoid_current_fault:
            active_faults = np.asarray(tape.labels[ordinal], dtype=bool)
            if np.any(active_faults[reporters]):
                chosen = [int(node) for node in reporters if not active_faults[node]]
                for node in runtime.ranking(use_fault_belief=False):
                    value = int(node)
                    if not active_faults[value] and value not in chosen:
                        chosen.append(value)
                    if len(chosen) == count:
                        break
                reporters = np.asarray(chosen, dtype=np.int64)
        if len(reporters) != count or len(np.unique(reporters)) != count:
            raise ValueError("Task-B arm produced an illegal reporter roster")
        prediction, belief = runtime.observe(
            values[ordinal],
            observed[ordinal],
            reporters,
            robust=arm != PLAIN_STATIC,
        )
        output.append(
            make_fault_step_result(
                ordinal,
                absolute_step,
                reporters,
                prediction,
                tape.clean_values[ordinal],
                tape.clean_mask[ordinal],
                tape.labels[ordinal],
                belief,
            )
        )
        if previous is None:
            current_dwell = 1
        elif np.array_equal(previous, reporters):
            current_dwell += 1
        else:
            changes += 1
            replacements += len(set(previous) - set(reporters))
            dwell_lengths.append(current_dwell)
            current_dwell = 1
        previous = reporters.copy()
        selections.append(reporters.copy())
    if current_dwell:
        dwell_lengths.append(current_dwell)
    return output, {
        "sensing_attempts": int(len(indices) * count),
        "selection_changes": changes,
        "selection_change_rate": changes / max(len(indices) - 1, 1),
        "mean_reporter_replacements": replacements / max(changes, 1),
        "mean_dwell_steps": float(np.mean(dwell_lengths)),
        "selection_sha256": _selection_digest(selections),
    }


def _arm_matrix(
    dataset_id: str,
    indices: np.ndarray,
    tape: FaultTape,
    model: FaultRuntimeModel,
    static_reporters: np.ndarray,
    count: int,
    reset_steps: set[int],
    *,
    seed: int,
) -> tuple[
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    summaries: dict[str, dict[str, Any]] = {}
    blocks: list[dict[str, Any]] = []
    intervals: list[dict[str, Any]] = []
    for arm in ALL_ARMS:
        actual, diagnostics = _evaluate_arm(
            arm,
            indices,
            tape,
            model,
            static_reporters,
            count,
            reset_steps,
            seed=_seed(seed, dataset_id, arm),
            clean_twin=False,
        )
        twin, twin_diagnostics = _evaluate_arm(
            arm,
            indices,
            tape,
            model,
            static_reporters,
            count,
            reset_steps,
            seed=_seed(seed, dataset_id, arm),
            clean_twin=True,
        )
        if diagnostics["sensing_attempts"] != twin_diagnostics["sensing_attempts"]:
            raise ValueError("Task-B clean twin changed the sensing budget")
        summary, interval = summarize_arm(
            dataset_id, arm, actual, twin, tape.intervals, diagnostics
        )
        summary["fault_tape_sha256"] = tape.tape_sha256
        summary["clean_twin_selection_sha256"] = twin_diagnostics["selection_sha256"]
        summaries[arm] = summary
        blocks.extend(block_rows(dataset_id, arm, actual, twin))
        for row in interval:
            intervals.append({"dataset_id": dataset_id, "arm": arm, **row})
    return summaries, blocks, intervals


def _reference(
    summaries: dict[str, dict[str, Any]], arms: tuple[str, ...]
) -> str:
    return min(arms, key=lambda arm: (summaries[arm]["full_mse"], arms.index(arm)))


def _fault_tape(
    x: np.ndarray,
    mask: np.ndarray,
    indices: np.ndarray,
    location: np.ndarray,
    scale: np.ndarray,
    *,
    pilot: bool,
    seed: int,
) -> FaultTape:
    return build_persistent_fault_tape(
        x[indices],
        mask[indices],
        location,
        scale,
        families=PILOT_FAULT_FAMILIES if pilot else TUNE_FAULT_FAMILIES,
        duration_steps=12 if pilot else 4,
        recovery_steps=6 if pilot else 2,
        severity_train_scale=2.5 if pilot else 2.0,
        seed=seed,
    )


def run_p1r_task_b_validation(
    datasets: dict[str, SensorGraphData],
    budgets: tuple[BudgetSpec, ...],
    *,
    seed: int = 20260903,
) -> P1RTaskBRun:
    budget = next((item for item in budgets if item.mode == "fixed_k" and item.value == 4), None)
    if budget is None:
        raise ValueError("Task-B pilot requires the predeclared fixed K=4 budget")
    all_summaries: list[dict[str, Any]] = []
    all_blocks: list[dict[str, Any]] = []
    all_intervals: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    tune_selection: list[dict[str, Any]] = []
    tape_manifest: dict[str, Any] = {}
    for dataset_id, data in datasets.items():
        x, mask = _normalized(data)
        split = validated_split_info(data.split, len(x))
        split_point = max(32, len(split.val) // 3)
        tune = np.asarray(split.val[: min(split_point, 512)], dtype=np.int64)
        pilot = np.asarray(split.val[split_point : split_point + 1024], dtype=np.int64)
        count = budget.reporters(x.shape[1])
        model = fit_fault_runtime_model(data)
        location, scale = train_location_scale(x, mask, split.train)
        mean, _ = _train_node_stats(x, mask, split.train)
        distance, length_scale = _geometry(data.coords)
        static = _static_greedy(
            x, mask, split.train, count, mean, distance, length_scale
        )
        tune_tape = _fault_tape(
            x,
            mask,
            tune,
            location,
            scale,
            pilot=False,
            seed=_seed(seed, dataset_id, "tune-tape"),
        )
        pilot_tape = _fault_tape(
            x,
            mask,
            pilot,
            location,
            scale,
            pilot=True,
            seed=_seed(seed, dataset_id, "pilot-tape"),
        )
        resets = {int(value) for value in data.metadata.get("sequence_reset_indices", [0])}
        tune_summaries, _, _ = _arm_matrix(
            dataset_id,
            tune,
            tune_tape,
            model,
            static,
            count,
            resets,
            seed=_seed(seed, "tune"),
        )
        whole_reference = _reference(tune_summaries, CONTROL_ARMS)
        nonadaptive_reference = _reference(tune_summaries, NON_FAULT_ADAPTIVE_ARMS)
        tune_selection.append(
            {
                "dataset_id": dataset_id,
                "whole_reference": whole_reference,
                "non_fault_adaptive_reference": nonadaptive_reference,
                "tune_fault_tape_sha256": tune_tape.tape_sha256,
                "tune_full_mse_by_arm": {
                    arm: tune_summaries[arm]["full_mse"] for arm in ALL_ARMS
                },
            }
        )
        summaries, blocks, interval_rows = _arm_matrix(
            dataset_id,
            pilot,
            pilot_tape,
            model,
            static,
            count,
            resets,
            seed=_seed(seed, "pilot"),
        )
        all_summaries.extend(summaries.values())
        all_blocks.extend(blocks)
        all_intervals.extend(interval_rows)
        for label, reference, candidate in (
            ("persistent_vs_whole", whole_reference, PRIMARY_ARM),
            ("direct_vs_non_fault_adaptive", nonadaptive_reference, DIRECT),
            ("robust_reconstruction_vs_plain", PLAIN_STATIC, ROBUST_STATIC),
        ):
            row = paired_task_comparison(
                dataset_id,
                reference,
                candidate,
                blocks,
                summaries,
                seed=_seed(seed, dataset_id, label, "bootstrap"),
            )
            row["comparison"] = label
            comparisons.append(row)
        tape_manifest[dataset_id] = {
            "tune_sha256": tune_tape.tape_sha256,
            "pilot_sha256": pilot_tape.tape_sha256,
            "tune_steps": len(tune),
            "pilot_steps": len(pilot),
            "node_count": x.shape[1],
        }
    def passed(label: str) -> bool:
        rows = [row for row in comparisons if row["comparison"] == label]
        return len(rows) == len(datasets) and all(row["passes_validation_gate"] for row in rows)
    if passed("persistent_vs_whole"):
        decision = "FREEZE_TASK_B_PERSISTENT_FRESH_BOUNDARY"
    elif passed("direct_vs_non_fault_adaptive"):
        decision = "PROMOTE_DIRECT_FAULT_CONTROLLER"
    elif passed("robust_reconstruction_vs_plain"):
        decision = "NARROW_TO_FAULT_MONITORING_RECONSTRUCTION"
    else:
        decision = "REJECT_TASK_B_SPATIAL_PILOT"
    return P1RTaskBRun(
        decision=decision,
        arm_summaries=tuple(all_summaries),
        per_block=tuple(all_blocks),
        interval_rows=tuple(all_intervals),
        comparisons=tuple(comparisons),
        tune_selection=tuple(tune_selection),
        audit={
            "evaluation_boundary": "validation_tune_prefix_then_disjoint_pilot_suffix",
            "tune_fault_families": list(TUNE_FAULT_FAMILIES),
            "pilot_held_out_fault_families": list(PILOT_FAULT_FAMILIES),
            "tune_severity_train_scale": 2.0,
            "pilot_held_out_severity_train_scale": 2.5,
            "tune_duration_recovery_steps": [4, 2],
            "pilot_held_out_duration_recovery_steps": [12, 6],
            "fault_tapes": tape_manifest,
            "current_clean_values_available_to_policy": False,
            "fault_labels_available_to_policy": False,
            "current_unselected_values_available_to_policy": False,
            "fault_tape_arm_independent": True,
            "native_missingness_preserved": True,
            "test_partition_opened": False,
            "training": False,
            "sensing_budget": budget.id,
        },
    )


__all__ = [
    "ALL_ARMS",
    "CONTROL_ARMS",
    "DIRECT",
    "PRIMARY_ARM",
    "P1RTaskBRun",
    "run_p1r_task_b_validation",
]
