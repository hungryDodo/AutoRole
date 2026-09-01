"""Predeclared metric and paired-summary helpers for the P1R Task-A pilot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from autorole.data.p1_headroom import _blocks, _bootstrap


@dataclass(frozen=True)
class StepResult:
    step: int
    reporters: tuple[int, ...]
    full_sse: float
    full_sae: float
    full_cells: int
    unselected_sse: float
    unselected_sae: float
    unselected_cells: int
    reporter_sse: float
    reporter_cells: int
    target_sse: float
    target_sae: float
    target_cells: int
    channel_sse: tuple[float, ...]
    channel_cells: tuple[int, ...]
    change_point: bool


def train_calibrated_change_points(
    x: np.ndarray,
    mask: np.ndarray,
    train: np.ndarray,
    reset_steps: set[int],
    *,
    quantile: float = 0.95,
) -> tuple[np.ndarray, float]:
    """Label real high-change steps using a threshold fitted only on train."""

    scores = np.full(len(x), np.nan, dtype=np.float64)
    for step in range(1, len(x)):
        if step in reset_steps:
            continue
        common = mask[step] & mask[step - 1]
        if np.any(common):
            scores[step] = float(np.mean(np.abs(x[step] - x[step - 1])[common]))
    train_scores = scores[np.asarray(train, dtype=np.int64)]
    train_scores = train_scores[np.isfinite(train_scores)]
    if not len(train_scores):
        raise ValueError("no train change scores are available")
    threshold = float(np.quantile(train_scores, quantile))
    return np.isfinite(scores) & (scores >= threshold), threshold


def make_step_result(
    step: int,
    reporters: np.ndarray,
    prediction: np.ndarray,
    current: np.ndarray,
    observed: np.ndarray,
    target_nodes: np.ndarray,
    *,
    change_point: bool,
) -> StepResult:
    reporter_nodes = np.zeros(len(current), dtype=bool)
    reporter_nodes[reporters] = True
    unselected = observed & ~reporter_nodes[:, None]
    reporter_mask = observed & reporter_nodes[:, None]
    target_mask = observed & target_nodes[:, None]
    difference = prediction - current
    squared = difference**2
    absolute = np.abs(difference)
    channel_sse = tuple(
        float(squared[:, channel][observed[:, channel]].sum())
        for channel in range(current.shape[1])
    )
    channel_cells = tuple(
        int(observed[:, channel].sum()) for channel in range(current.shape[1])
    )
    return StepResult(
        step=step,
        reporters=tuple(int(value) for value in reporters),
        full_sse=float(squared[observed].sum()),
        full_sae=float(absolute[observed].sum()),
        full_cells=int(observed.sum()),
        unselected_sse=float(squared[unselected].sum()),
        unselected_sae=float(absolute[unselected].sum()),
        unselected_cells=int(unselected.sum()),
        reporter_sse=float(squared[reporter_mask].sum()),
        reporter_cells=int(reporter_mask.sum()),
        target_sse=float(squared[target_mask].sum()),
        target_sae=float(absolute[target_mask].sum()),
        target_cells=int(target_mask.sum()),
        channel_sse=channel_sse,
        channel_cells=channel_cells,
        change_point=bool(change_point),
    )


def metric(results: list[StepResult], prefix: str) -> float:
    cells = sum(getattr(row, f"{prefix}_cells") for row in results)
    if cells <= 0:
        raise ValueError(f"metric {prefix} has no observed cells")
    return sum(getattr(row, f"{prefix}_sse") for row in results) / cells


def block_rows(
    dataset_id: str,
    budget_id: str,
    region_id: str,
    arm: str,
    results: list[StepResult],
    indices: np.ndarray,
    diagnostics: dict[str, Any],
) -> list[dict[str, Any]]:
    lookup = {row.step: row for row in results}
    output: list[dict[str, Any]] = []
    for block_id, block in enumerate(_blocks(indices)):
        rows = [lookup[int(step)] for step in block]
        record: dict[str, Any] = {
            "dataset_id": dataset_id,
            "budget_id": budget_id,
            "region_id": region_id,
            "arm": arm,
            "block": block_id,
            "start_step": int(block[0]),
            "stop_step_exclusive": int(block[-1]) + 1,
            **diagnostics,
        }
        for prefix in ("full", "unselected", "reporter", "target"):
            sse = float(sum(getattr(row, f"{prefix}_sse") for row in rows))
            cells = int(sum(getattr(row, f"{prefix}_cells") for row in rows))
            record[f"{prefix}_sse"] = sse
            record[f"{prefix}_cells"] = cells
            record[f"{prefix}_mse"] = sse / cells if cells else None
            if prefix != "reporter":
                sae = float(sum(getattr(row, f"{prefix}_sae") for row in rows))
                record[f"{prefix}_mae"] = sae / cells if cells else None
        for regime_name, expected in (("change", True), ("stable", False)):
            regime_rows = [row for row in rows if row.change_point is expected]
            sse = float(sum(row.target_sse for row in regime_rows))
            cells = int(sum(row.target_cells for row in regime_rows))
            record[f"{regime_name}_target_cells"] = cells
            record[f"{regime_name}_target_mse"] = sse / cells if cells else None
        channel_sse = np.asarray([row.channel_sse for row in rows]).sum(axis=0)
        channel_cells = np.asarray([row.channel_cells for row in rows]).sum(axis=0)
        record["per_channel_mse"] = [
            float(value / count) if count else None
            for value, count in zip(channel_sse, channel_cells, strict=True)
        ]
        output.append(record)
    return output


def _paired(reference: np.ndarray, candidate: np.ndarray, seed: int) -> dict[str, Any]:
    improvement = (reference - candidate) / reference
    low, high = _bootstrap(improvement, seed)
    return {
        "reference_mse": float(reference.mean()),
        "candidate_mse": float(candidate.mean()),
        "absolute_mse_reduction": float((reference - candidate).mean()),
        "relative_improvement": float(improvement.mean()),
        "paired_bootstrap_95_low": low,
        "paired_bootstrap_95_high": high,
        "blocks_above_2pct": int(np.sum(improvement >= 0.02)),
        "blocks_above_5pct": int(np.sum(improvement >= 0.05)),
        "blocks_above_10pct": int(np.sum(improvement >= 0.10)),
    }


def summary_row(
    dataset_id: str,
    budget_id: str,
    region_id: str,
    reference: str,
    rows: list[dict[str, Any]],
    primary_arm: str,
    seed: int,
) -> dict[str, Any]:
    reference_rows = [row for row in rows if row["arm"] == reference]
    candidate_rows = [row for row in rows if row["arm"] == primary_arm]
    target = _paired(
        np.asarray([row["target_mse"] for row in reference_rows], dtype=np.float64),
        np.asarray([row["target_mse"] for row in candidate_rows], dtype=np.float64),
        seed,
    )
    unselected = _paired(
        np.asarray([row["unselected_mse"] for row in reference_rows], dtype=np.float64),
        np.asarray([row["unselected_mse"] for row in candidate_rows], dtype=np.float64),
        seed + 1,
    )
    return {
        "dataset_id": dataset_id,
        "budget_id": budget_id,
        "region_id": region_id,
        "selected_reference": reference,
        **target,
        "unselected_reference_mse": unselected["reference_mse"],
        "unselected_candidate_mse": unselected["candidate_mse"],
        "unselected_absolute_mse_reduction": unselected["absolute_mse_reduction"],
        "unselected_relative_improvement": unselected["relative_improvement"],
        "unselected_paired_95_low": unselected["paired_bootstrap_95_low"],
        "unselected_paired_95_high": unselected["paired_bootstrap_95_high"],
        "candidate_selection_change_rate": candidate_rows[0]["selection_change_rate"],
        "candidate_mean_dwell_steps": candidate_rows[0]["mean_dwell_steps"],
        "candidate_mean_reporter_replacements": candidate_rows[0][
            "mean_reporter_replacements"
        ],
    }


__all__ = [
    "StepResult",
    "block_rows",
    "make_step_result",
    "metric",
    "summary_row",
    "train_calibrated_change_points",
]
