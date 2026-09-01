"""Full-denominator task, detection, and recovery metrics for the P1R Task-B pilot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from autorole.data.p1_headroom import _blocks, _bootstrap
from autorole.data.p1r_fault_tape import FaultInterval


@dataclass(frozen=True)
class FaultStepResult:
    ordinal: int
    absolute_step: int
    reporters: tuple[int, ...]
    full_sse: float
    full_cells: int
    unselected_sse: float
    unselected_cells: int
    reporter_sse: float
    reporter_cells: int
    fault_labels: tuple[bool, ...]
    fault_belief: tuple[float, ...]

    @property
    def full_mse(self) -> float:
        return self.full_sse / self.full_cells

    @property
    def unselected_mse(self) -> float:
        return self.unselected_sse / self.unselected_cells


def make_fault_step_result(
    ordinal: int,
    absolute_step: int,
    reporters: np.ndarray,
    prediction: np.ndarray,
    clean: np.ndarray,
    clean_mask: np.ndarray,
    fault_labels: np.ndarray,
    fault_belief: np.ndarray,
) -> FaultStepResult:
    reporter_nodes = np.zeros(len(clean), dtype=bool)
    reporter_nodes[np.asarray(reporters, dtype=np.int64)] = True
    clean_mask = np.asarray(clean_mask, dtype=bool)
    unselected = clean_mask & ~reporter_nodes[:, None]
    selected = clean_mask & reporter_nodes[:, None]
    squared = (np.asarray(prediction) - np.asarray(clean)) ** 2
    if not np.all(np.isfinite(squared[clean_mask])) or not np.any(unselected):
        raise ValueError("Task-B step metric is non-finite or lacks unselected cells")
    return FaultStepResult(
        ordinal=int(ordinal),
        absolute_step=int(absolute_step),
        reporters=tuple(int(value) for value in reporters),
        full_sse=float(squared[clean_mask].sum()),
        full_cells=int(clean_mask.sum()),
        unselected_sse=float(squared[unselected].sum()),
        unselected_cells=int(unselected.sum()),
        reporter_sse=float(squared[selected].sum()),
        reporter_cells=int(selected.sum()),
        fault_labels=tuple(bool(value) for value in fault_labels),
        fault_belief=tuple(float(value) for value in fault_belief),
    )


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    positives = int(labels.sum())
    if not positives or len(labels) != len(scores) or not np.all(np.isfinite(scores)):
        raise ValueError("fault AUPRC requires finite scores and positive labels")
    order = np.argsort(-scores, kind="stable")
    ranked = labels[order]
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float(precision[ranked].sum() / positives)


def interval_metrics(
    actual: list[FaultStepResult],
    twin: list[FaultStepResult],
    intervals: tuple[FaultInterval, ...],
    *,
    belief_trigger: float = 0.45,
) -> list[dict[str, Any]]:
    if len(actual) != len(twin) or any(
        left.ordinal != right.ordinal for left, right in zip(actual, twin, strict=True)
    ):
        raise ValueError("fault and clean-twin traces are not aligned")
    output: list[dict[str, Any]] = []
    for row in intervals:
        detected = [
            step.ordinal - row.start
            for step in actual[row.start : row.stop]
            if step.fault_belief[row.node] >= belief_trigger
        ]
        detection_delay = detected[0] if detected else row.stop - row.start + 1
        recovered: list[int] = []
        for step in range(row.stop, row.recovery_stop):
            actual_mse = actual[step].full_mse
            twin_mse = twin[step].full_mse
            if actual_mse <= twin_mse + 0.05 * max(twin_mse, 1e-6):
                recovered.append(step - row.stop)
                break
        recovery_delay = recovered[0] if recovered else row.recovery_stop - row.stop + 1
        differences = np.asarray(
            [
                actual[step].full_mse - twin[step].full_mse
                for step in range(row.start, row.recovery_stop)
            ],
            dtype=np.float64,
        )
        output.append(
            {
                **row.__dict__,
                "detection_delay_steps": int(detection_delay),
                "detection_censored": not bool(detected),
                "recovery_delay_steps": int(recovery_delay),
                "recovery_censored": not bool(recovered),
                "signed_excess_loss_area": float(differences.sum()),
                "positive_excess_loss_area": float(np.maximum(differences, 0.0).sum()),
            }
        )
    return output


def summarize_arm(
    dataset_id: str,
    arm: str,
    actual: list[FaultStepResult],
    twin: list[FaultStepResult],
    intervals: tuple[FaultInterval, ...],
    diagnostics: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not actual or len(actual) != len(twin):
        raise ValueError("Task-B arm trace is empty or unpaired")
    interval_rows = interval_metrics(actual, twin, intervals)
    labels = np.asarray([row.fault_labels for row in actual], dtype=bool)
    beliefs = np.asarray([row.fault_belief for row in actual], dtype=np.float64)
    full_sse = sum(row.full_sse for row in actual)
    full_cells = sum(row.full_cells for row in actual)
    unselected_sse = sum(row.unselected_sse for row in actual)
    unselected_cells = sum(row.unselected_cells for row in actual)
    reporter_sse = sum(row.reporter_sse for row in actual)
    reporter_cells = sum(row.reporter_cells for row in actual)
    twin_sse = sum(row.full_sse for row in twin)
    twin_cells = sum(row.full_cells for row in twin)
    fault_ordinals = labels.any(axis=1)
    fault_steps = [row for row, active in zip(actual, fault_ordinals, strict=True) if active]
    healthy_steps = [row for row, active in zip(actual, fault_ordinals, strict=True) if not active]
    if not fault_steps or not healthy_steps:
        raise ValueError("Task-B trace lacks a fault or healthy denominator")
    summary = {
        "dataset_id": dataset_id,
        "arm": arm,
        "steps": len(actual),
        "full_cells": full_cells,
        "full_mse": full_sse / full_cells,
        "unselected_cells": unselected_cells,
        "unselected_mse": unselected_sse / unselected_cells,
        "reporter_cells": reporter_cells,
        "reporter_mse": reporter_sse / reporter_cells,
        "clean_twin_full_mse": twin_sse / twin_cells,
        "fault_step_full_mse": sum(row.full_sse for row in fault_steps)
        / sum(row.full_cells for row in fault_steps),
        "healthy_step_full_mse": sum(row.full_sse for row in healthy_steps)
        / sum(row.full_cells for row in healthy_steps),
        "fault_auprc_full_node_step": _average_precision(labels, beliefs),
        "fault_node_steps": int(labels.sum()),
        "fault_full_node_step_denominator": int(labels.size),
        "interval_count": len(interval_rows),
        "mean_detection_delay_steps": float(
            np.mean([row["detection_delay_steps"] for row in interval_rows])
        ),
        "censored_detection_intervals": int(
            sum(row["detection_censored"] for row in interval_rows)
        ),
        "mean_recovery_delay_steps": float(
            np.mean([row["recovery_delay_steps"] for row in interval_rows])
        ),
        "censored_recovery_intervals": int(
            sum(row["recovery_censored"] for row in interval_rows)
        ),
        "mean_positive_excess_loss_area": float(
            np.mean([row["positive_excess_loss_area"] for row in interval_rows])
        ),
        **diagnostics,
    }
    return summary, interval_rows


def block_rows(
    dataset_id: str,
    arm: str,
    actual: list[FaultStepResult],
    twin: list[FaultStepResult],
) -> list[dict[str, Any]]:
    blocks = _blocks(np.arange(len(actual), dtype=np.int64))
    output: list[dict[str, Any]] = []
    for block_id, block in enumerate(blocks):
        actual_rows = [actual[int(value)] for value in block]
        twin_rows = [twin[int(value)] for value in block]
        output.append(
            {
                "dataset_id": dataset_id,
                "arm": arm,
                "block": block_id,
                "start_ordinal": int(block[0]),
                "stop_ordinal_exclusive": int(block[-1]) + 1,
                "full_mse": sum(row.full_sse for row in actual_rows)
                / sum(row.full_cells for row in actual_rows),
                "unselected_mse": sum(row.unselected_sse for row in actual_rows)
                / sum(row.unselected_cells for row in actual_rows),
                "clean_twin_full_mse": sum(row.full_sse for row in twin_rows)
                / sum(row.full_cells for row in twin_rows),
            }
        )
    return output


def paired_task_comparison(
    dataset_id: str,
    reference: str,
    candidate: str,
    blocks: list[dict[str, Any]],
    arm_summaries: dict[str, dict[str, Any]],
    *,
    seed: int,
) -> dict[str, Any]:
    def values(arm: str, metric: str) -> np.ndarray:
        rows = [row for row in blocks if row["arm"] == arm]
        if len(rows) != 8:
            raise ValueError(f"Task-B arm {arm} does not have eight paired blocks")
        return np.asarray([row[metric] for row in rows], dtype=np.float64)

    reference_full, candidate_full = values(reference, "full_mse"), values(candidate, "full_mse")
    reference_unselected = values(reference, "unselected_mse")
    candidate_unselected = values(candidate, "unselected_mse")
    improvement = (reference_full - candidate_full) / reference_full
    unselected_improvement = (
        reference_unselected - candidate_unselected
    ) / reference_unselected
    low, high = _bootstrap(improvement, seed)
    unselected_low, unselected_high = _bootstrap(unselected_improvement, seed + 1)
    reference_summary = arm_summaries[reference]
    candidate_summary = arm_summaries[candidate]
    recovery_noninferior = (
        candidate_summary["mean_recovery_delay_steps"]
        <= reference_summary["mean_recovery_delay_steps"]
    )
    excess_noninferior = (
        candidate_summary["mean_positive_excess_loss_area"]
        <= reference_summary["mean_positive_excess_loss_area"]
    )
    sensing_equal = (
        candidate_summary["sensing_attempts"] == reference_summary["sensing_attempts"]
    )
    gain = float(improvement.mean())
    return {
        "dataset_id": dataset_id,
        "reference": reference,
        "candidate": candidate,
        "reference_full_mse": float(reference_full.mean()),
        "candidate_full_mse": float(candidate_full.mean()),
        "relative_improvement": gain,
        "paired_bootstrap_95_low": low,
        "paired_bootstrap_95_high": high,
        "unselected_relative_improvement": float(unselected_improvement.mean()),
        "unselected_paired_95_low": unselected_low,
        "unselected_paired_95_high": unselected_high,
        "reference_mean_recovery_delay_steps": reference_summary[
            "mean_recovery_delay_steps"
        ],
        "candidate_mean_recovery_delay_steps": candidate_summary[
            "mean_recovery_delay_steps"
        ],
        "recovery_noninferior": recovery_noninferior,
        "reference_mean_positive_excess_loss_area": reference_summary[
            "mean_positive_excess_loss_area"
        ],
        "candidate_mean_positive_excess_loss_area": candidate_summary[
            "mean_positive_excess_loss_area"
        ],
        "excess_loss_noninferior": excess_noninferior,
        "sensing_attempts_equal": sensing_equal,
        "passes_validation_gate": bool(
            gain >= 0.05
            and low > 0.0
            and recovery_noninferior
            and excess_noninferior
            and sensing_equal
        ),
    }


__all__ = [
    "FaultStepResult",
    "block_rows",
    "make_fault_step_result",
    "paired_task_comparison",
    "summarize_arm",
]
