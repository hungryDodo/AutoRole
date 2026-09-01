"""Sampled, outcome-aware Task-A action-space ceiling for P1R diagnosis only."""

from __future__ import annotations

from typing import Any

import numpy as np

from autorole.data.p1_headroom import _blocks, _decode_one


def _loss(
    prediction: np.ndarray,
    current: np.ndarray,
    observed: np.ndarray,
) -> tuple[float, int]:
    errors = (prediction - current)[observed]
    return float(np.dot(errors, errors)), int(len(errors))


def sampled_action_space_oracle(
    dataset_id: str,
    budget_id: str,
    indices: np.ndarray,
    x: np.ndarray,
    mask: np.ndarray,
    count: int,
    mean: np.ndarray,
    distance: np.ndarray,
    scale: float,
) -> list[dict[str, Any]]:
    """Compare the old residual top-K candidate with a greedily enriched ceiling."""

    sampled = np.unique(
        np.concatenate(
            [
                block[
                    np.linspace(0, len(block) - 1, min(4, len(block)), dtype=np.int64)
                ]
                for block in _blocks(indices)
            ]
        )
    )
    output: list[dict[str, Any]] = []
    for step in sampled:
        residual = np.where(mask[step], (x[step] - mean) ** 2, 0.0).mean(axis=1)
        residual_reporters = np.argsort(-residual, kind="stable")[:count]
        selected: list[int] = []
        candidates = set(range(x.shape[1]))
        for _ in range(count):
            scored: list[tuple[float, int]] = []
            for candidate in sorted(candidates):
                reporters = np.asarray([*selected, candidate], dtype=np.int64)
                prediction = _decode_one(
                    x[step], mask[step], reporters, mean, distance, scale
                )
                value, cells = _loss(prediction, x[step], mask[step])
                scored.append((value / max(cells, 1), candidate))
            _, chosen = min(scored)
            selected.append(chosen)
            candidates.remove(chosen)
        greedy_reporters = np.asarray(selected, dtype=np.int64)
        residual_prediction = _decode_one(
            x[step], mask[step], residual_reporters, mean, distance, scale
        )
        greedy_prediction = _decode_one(
            x[step], mask[step], greedy_reporters, mean, distance, scale
        )
        residual_loss = _loss(residual_prediction, x[step], mask[step])
        greedy_loss = _loss(greedy_prediction, x[step], mask[step])
        enriched_reporters = (
            greedy_reporters
            if greedy_loss[0] / greedy_loss[1] <= residual_loss[0] / residual_loss[1]
            else residual_reporters
        )
        for name, reporters in (
            ("residual_topk_ceiling", residual_reporters),
            ("greedy_enriched_action_space_ceiling", enriched_reporters),
        ):
            prediction = _decode_one(
                x[step], mask[step], reporters, mean, distance, scale
            )
            value, cells = _loss(prediction, x[step], mask[step])
            output.append(
                {
                    "dataset_id": dataset_id,
                    "budget_id": budget_id,
                    "step": int(step),
                    "ceiling": name,
                    "mse": value / cells,
                    "reporters": [int(item) for item in reporters],
                    "privileged": True,
                    "admission_eligible": False,
                }
            )
    return output


__all__ = ["sampled_action_space_oracle"]
