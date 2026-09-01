"""Privileged current-fault-label opportunity ceiling for the frozen Task-B tape."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from autorole.data.p1_headroom import _geometry, _seed, _static_greedy, _train_node_stats
from autorole.data.p1r_fault_runtime import fit_fault_runtime_model
from autorole.data.p1r_fault_tape import train_location_scale
from autorole.data.p1r_task_b import (
    CONTROL_ARMS,
    _arm_matrix,
    _evaluate_arm,
    _fault_tape,
    _normalized,
    _reference,
)
from autorole.data.p1r_task_b_metrics import (
    block_rows,
    paired_task_comparison,
    summarize_arm,
)
from autorole.data.task_spec import BudgetSpec
from autorole.data.types import SensorGraphData, validated_split_info


ORACLE_SUFFIX = "__privileged_current_fault_avoidance"


@dataclass(frozen=True)
class P1RTaskBOracleRun:
    decision: str
    comparisons: tuple[dict[str, Any], ...]
    arm_summaries: tuple[dict[str, Any], ...]
    interval_rows: tuple[dict[str, Any], ...]
    audit: dict[str, Any]


def _selected_fault_attempts(trace: list[Any]) -> int:
    return int(
        sum(
            sum(row.fault_labels[node] for node in row.reporters)
            for row in trace
        )
    )


def run_p1r_task_b_fault_oracle(
    datasets: dict[str, SensorGraphData],
    budgets: tuple[BudgetSpec, ...],
    *,
    seed: int = 20260903,
) -> P1RTaskBOracleRun:
    """Compare each frozen tune-selected reference with only fault-label avoidance added."""

    budget = next((item for item in budgets if item.mode == "fixed_k" and item.value == 4), None)
    if budget is None:
        raise ValueError("Task-B oracle requires the frozen K=4 budget")
    comparisons: list[dict[str, Any]] = []
    summaries_out: list[dict[str, Any]] = []
    intervals_out: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {}
    for dataset_id, data in datasets.items():
        x, mask = _normalized(data)
        split = validated_split_info(data.split, len(x))
        split_point = max(32, len(split.val) // 3)
        tune = np.asarray(split.val[: min(split_point, 512)], dtype=np.int64)
        pilot = np.asarray(split.val[split_point : split_point + 1024], dtype=np.int64)
        model = fit_fault_runtime_model(data)
        location, scale = train_location_scale(x, mask, split.train)
        mean, _ = _train_node_stats(x, mask, split.train)
        distance, length_scale = _geometry(data.coords)
        count = budget.reporters(x.shape[1])
        static = _static_greedy(x, mask, split.train, count, mean, distance, length_scale)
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
        reference = _reference(tune_summaries, CONTROL_ARMS)
        reference_seed = _seed(_seed(seed, "pilot"), dataset_id, reference)
        reference_actual, reference_diagnostics = _evaluate_arm(
            reference,
            pilot,
            pilot_tape,
            model,
            static,
            count,
            resets,
            seed=reference_seed,
            clean_twin=False,
        )
        reference_twin, _ = _evaluate_arm(
            reference,
            pilot,
            pilot_tape,
            model,
            static,
            count,
            resets,
            seed=reference_seed,
            clean_twin=True,
        )
        oracle_arm = reference + ORACLE_SUFFIX
        oracle_actual, oracle_diagnostics = _evaluate_arm(
            reference,
            pilot,
            pilot_tape,
            model,
            static,
            count,
            resets,
            seed=reference_seed,
            clean_twin=False,
            privileged_avoid_current_fault=True,
        )
        oracle_twin, _ = _evaluate_arm(
            reference,
            pilot,
            pilot_tape,
            model,
            static,
            count,
            resets,
            seed=reference_seed,
            clean_twin=True,
            privileged_avoid_current_fault=True,
        )
        summary_map: dict[str, dict[str, Any]] = {}
        blocks: list[dict[str, Any]] = []
        for arm, actual, twin, diagnostics in (
            (reference, reference_actual, reference_twin, reference_diagnostics),
            (oracle_arm, oracle_actual, oracle_twin, oracle_diagnostics),
        ):
            summary, interval_rows = summarize_arm(
                dataset_id, arm, actual, twin, pilot_tape.intervals, diagnostics
            )
            summary["fault_tape_sha256"] = pilot_tape.tape_sha256
            summary["selected_fault_attempts"] = _selected_fault_attempts(actual)
            summary["privileged"] = arm == oracle_arm
            summary["admission_eligible"] = False if arm == oracle_arm else True
            summary_map[arm] = summary
            summaries_out.append(summary)
            blocks.extend(block_rows(dataset_id, arm, actual, twin))
            intervals_out.extend(
                {"dataset_id": dataset_id, "arm": arm, **row}
                for row in interval_rows
            )
        comparison = paired_task_comparison(
            dataset_id,
            reference,
            oracle_arm,
            blocks,
            summary_map,
            seed=_seed(seed, dataset_id, "fault-oracle-bootstrap"),
        )
        comparison.update(
            {
                "comparison": "privileged_current_fault_avoidance_ceiling",
                "privileged": True,
                "admission_eligible": False,
                "reference_selected_fault_attempts": summary_map[reference][
                    "selected_fault_attempts"
                ],
                "oracle_selected_fault_attempts": summary_map[oracle_arm][
                    "selected_fault_attempts"
                ],
            }
        )
        comparisons.append(comparison)
        manifest[dataset_id] = {
            "reference": reference,
            "tune_tape_sha256": tune_tape.tape_sha256,
            "pilot_tape_sha256": pilot_tape.tape_sha256,
        }
    useful = all(row["passes_validation_gate"] for row in comparisons)
    decision = (
        "TASK_B_HAS_PRIVILEGED_FAULT_AVOIDANCE_OPPORTUNITY"
        if useful
        else "CLOSE_TASK_B_SPATIAL_SOURCE_ROUTE"
    )
    return P1RTaskBOracleRun(
        decision=decision,
        comparisons=tuple(comparisons),
        arm_summaries=tuple(summaries_out),
        interval_rows=tuple(intervals_out),
        audit={
            "diagnostic": "same-reference current-fault-label avoidance only",
            "privileged": True,
            "admission_eligible": False,
            "current_fault_labels_used_for_selection": True,
            "current_clean_values_used_for_selection": False,
            "future_values_used": False,
            "same_fault_tapes_as_task_b_pilot": True,
            "test_partition_opened": False,
            "training": False,
            "manifest": manifest,
        },
    )


__all__ = ["P1RTaskBOracleRun", "run_p1r_task_b_fault_oracle"]
