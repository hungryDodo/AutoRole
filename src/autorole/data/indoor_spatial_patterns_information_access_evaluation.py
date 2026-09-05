"""Pure comparisons for the consumed Indoor information-access matrix."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from autorole.data.indoor_spatial_patterns_information_access import (
    DECODERS,
    InformationAccessDecode,
)


def _bootstrap_interval(
    candidate: list[dict[str, float | int]],
    reference: list[dict[str, float | int]],
) -> list[float]:
    if len(candidate) != len(reference) or len(candidate) < 8:
        raise ValueError("Indoor information-access block roster changed")
    generator = np.random.default_rng(2026090404)
    roster = generator.integers(0, len(candidate), size=(4000, len(candidate)))
    gains = np.empty(4000, dtype=np.float64)
    for row, indices in enumerate(roster):
        left = sum(float(candidate[index]["sse"]) for index in indices)
        right = sum(float(reference[index]["sse"]) for index in indices)
        if right <= 0:
            raise ValueError("Indoor information-access reference block SSE is not positive")
        gains[row] = 1.0 - left / right
    return np.quantile(gains, (0.025, 0.975)).astype(float).tolist()


def compare_decodes(
    candidate: InformationAccessDecode,
    reference: InformationAccessDecode,
    candidate_actions: np.ndarray,
    reference_actions: np.ndarray,
) -> dict[str, object]:
    """Compare one arm with a matched decoder and fixed target denominator."""

    if (
        candidate.pre_squared_error.shape != reference.pre_squared_error.shape
        or candidate_actions.shape != reference_actions.shape
        or candidate.summary["decoder"] != reference.summary["decoder"]
    ):
        raise ValueError("Indoor information-access comparison input changed")
    masks = {
        "both_report": candidate_actions[1:] & reference_actions[1:],
        "candidate_only": candidate_actions[1:] & ~reference_actions[1:],
        "reference_only": ~candidate_actions[1:] & reference_actions[1:],
        "neither": ~candidate_actions[1:] & ~reference_actions[1:],
    }
    decomposition = {
        name: {
            "n": int(mask.sum()),
            "candidate_sse": float(candidate.post_squared_error[mask].sum()),
            "reference_sse": float(reference.post_squared_error[mask].sum()),
        }
        for name, mask in masks.items()
    }
    candidate_blocks = candidate.summary["post_blocks"]
    reference_blocks = reference.summary["post_blocks"]
    if not isinstance(candidate_blocks, list) or not isinstance(reference_blocks, list):
        raise ValueError("Indoor information-access block summaries changed")
    daily = []
    for left, right in zip(candidate_blocks, reference_blocks, strict=True):
        denominator = float(right["sse"])
        if denominator <= 0:
            raise ValueError("Indoor information-access reference block SSE is not positive")
        daily.append(1.0 - float(left["sse"]) / denominator)
    candidate_node = np.asarray(candidate.summary["post_node_sse"])
    reference_node = np.asarray(reference.summary["post_node_sse"])
    post_candidate = float(candidate.summary["post_mse"])
    post_reference = float(reference.summary["post_mse"])
    pre_candidate = float(candidate.summary["pre_mse"])
    pre_reference = float(reference.summary["pre_mse"])
    if min(post_reference, pre_reference) <= 0:
        raise ValueError("Indoor information-access reference MSE is not positive")
    improvement = float(
        reference.post_squared_error.sum() - candidate.post_squared_error.sum()
    )
    neither = (
        decomposition["neither"]["reference_sse"]
        - decomposition["neither"]["candidate_sse"]
    )
    return {
        "post_gain": 1.0 - post_candidate / post_reference,
        "pre_gain": 1.0 - pre_candidate / pre_reference,
        "absolute_post_RMSE_improvement": math.sqrt(post_reference)
        - math.sqrt(post_candidate),
        "absolute_pre_RMSE_improvement": math.sqrt(pre_reference)
        - math.sqrt(pre_candidate),
        "paired_day_gain_interval_95": _bootstrap_interval(
            candidate_blocks, reference_blocks
        ),
        "positive_day_blocks": int(np.sum(np.asarray(daily) > 0)),
        "day_blocks": len(daily),
        "positive_nodes": int(np.sum(candidate_node < reference_node)),
        "node_count": len(candidate_node),
        "action_overlap": int(np.sum(candidate_actions[1:] & reference_actions[1:])),
        "decomposition": decomposition,
        "neither_fraction_of_total_sse_improvement": (
            neither / improvement if improvement > 0 else None
        ),
    }


def attach_comparisons(
    phase: dict[str, object], references: Mapping[str, str]
) -> None:
    """Consume private decode arrays and attach JSON-safe comparisons in place."""

    decoded = phase.pop("_decoded")
    formula_actions = phase.pop("_formula_actions")
    lagged_actions = phase.pop("_lagged_actions")
    access_actions = phase.pop("_access_actions")
    comparisons = {}
    for decoder in DECODERS:
        reference_name = references[decoder]
        reference, reference_actions = decoded[decoder]["scheduled"][reference_name]
        comparisons[decoder] = {
            "reference": reference_name,
            "formulas": {
                name: compare_decodes(row, reference, formula_actions[name], reference_actions)
                for name, row in decoded[decoder]["formulas"].items()
            },
            "lagged_uniform": compare_decodes(
                decoded[decoder]["lagged"], reference, lagged_actions, reference_actions
            ),
            "access": {
                name: compare_decodes(row, reference, access_actions[name], reference_actions)
                for name, row in decoded[decoder]["access"].items()
            },
        }
    phase["comparisons"] = comparisons


def select_access(
    primary: Mapping[str, object],
    candidates: tuple[str, ...],
    *,
    minimum_gain: float,
    minimum_day_fraction: float,
) -> str | None:
    """Select the smallest frozen hash width that survives both consumed phases."""

    for candidate in candidates:
        qualified = True
        for phase in ("selection", "consumed_replication"):
            row = primary[phase]["comparisons"]["full"]["access"][candidate]
            blocks = int(row["day_blocks"])
            if (
                blocks <= 0
                or float(row["post_gain"]) < minimum_gain
                or int(row["positive_day_blocks"]) / blocks < minimum_day_fraction
            ):
                qualified = False
                break
        if qualified:
            return candidate
    return None


__all__ = ["attach_comparisons", "compare_decodes", "select_access"]
