"""Strict finite scorers for immutable persistent physical task tapes."""

from __future__ import annotations

import json
import math
from typing import Literal

import numpy as np

from autorole.sim.persistent_fault_tapes import PersistentFaultTape
from autorole.sim.persistent_physical_tasks import EventRegionTape, SignedMultiEventTape


def _strict_result(result: dict[str, object]) -> dict[str, object]:
    json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return result


def _score_mask(mask, shape: tuple[int, ...]) -> np.ndarray:
    if mask is None:
        return np.ones(shape, dtype=bool)
    selected = np.asarray(mask, dtype=bool)
    if selected.shape != shape:
        raise ValueError(f"score_mask must have shape {shape}")
    if not np.any(selected):
        raise ValueError("score_mask must select at least one value")
    return selected


def score_signed_field_reconstruction(
    prediction: np.ndarray,
    tape: SignedMultiEventTape,
    *,
    score_mask: np.ndarray | None = None,
) -> dict[str, object]:
    values = np.asarray(prediction, dtype=np.float64)
    if values.shape != tape.values.shape:
        raise ValueError(f"prediction must have shape {tape.values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("prediction must contain only finite values")
    selected = _score_mask(score_mask, tape.values.shape)
    residual = values[selected] - tape.values.astype(np.float64)[selected]
    squared_error = float(np.sum(np.square(residual), dtype=np.float64))
    absolute_error = float(np.sum(np.abs(residual), dtype=np.float64))
    denominator = int(np.count_nonzero(selected))
    mse = squared_error / denominator
    return _strict_result(
        {
            "schema": "autorole.signed-field-reconstruction-score.v1",
            "tape_sha256": tape.tape_sha256,
            "scored_values": denominator,
            "mse_denominator": denominator,
            "squared_error_sum": squared_error,
            "absolute_error_sum": absolute_error,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "mae": absolute_error / denominator,
            "maximum_absolute_error": float(np.max(np.abs(residual))),
        }
    )


def score_event_region(
    region_probability: np.ndarray,
    tape: EventRegionTape,
    *,
    center_prediction_m: np.ndarray | None = None,
    step_mask: np.ndarray | None = None,
) -> dict[str, object]:
    probability = np.asarray(region_probability, dtype=np.float64)
    if probability.shape != tape.event_region.shape:
        raise ValueError(f"region_probability must have shape {tape.event_region.shape}")
    if (
        not np.isfinite(probability).all()
        or np.any(probability < 0.0)
        or np.any(probability > 1.0)
    ):
        raise ValueError("region_probability must be finite and in [0, 1]")
    steps = (
        np.ones(tape.spec.steps, dtype=bool)
        if step_mask is None
        else np.asarray(step_mask, dtype=bool)
    )
    if steps.shape != (tape.spec.steps,) or not np.any(steps):
        raise ValueError(f"step_mask must select from shape {(tape.spec.steps,)}")
    selected = np.broadcast_to(steps[:, None], tape.event_region.shape)
    residual = probability[selected] - tape.event_region.astype(np.float64)[selected]
    detection_denominator = int(np.count_nonzero(selected))
    brier_sum = float(np.sum(np.square(residual), dtype=np.float64))
    labels = probability[selected] >= 0.5
    accuracy = float(np.mean(labels == tape.event_region[selected]))

    localization_denominator = 0
    localization_squared_error_sum = 0.0
    localization_rmse_m = 0.0
    localization_defined = False
    if center_prediction_m is not None:
        centers = np.asarray(center_prediction_m, dtype=np.float64)
        if centers.shape != tape.event_centers_m.shape or not np.isfinite(centers).all():
            raise ValueError(
                f"center_prediction_m must be finite with shape {tape.event_centers_m.shape}"
            )
        active = steps & tape.center_valid
        localization_denominator = int(np.count_nonzero(active))
        if localization_denominator:
            center_residual = centers[active] - tape.event_centers_m[active]
            per_step_squared = np.sum(np.square(center_residual), axis=1)
            localization_squared_error_sum = float(
                np.sum(per_step_squared, dtype=np.float64)
            )
            localization_rmse_m = math.sqrt(
                localization_squared_error_sum / localization_denominator
            )
            localization_defined = True
    return _strict_result(
        {
            "schema": "autorole.event-region-score.v1",
            "tape_sha256": tape.tape_sha256,
            "detection_denominator": detection_denominator,
            "detection_brier_sum": brier_sum,
            "detection_brier": brier_sum / detection_denominator,
            "detection_accuracy_at_0_5": accuracy,
            "localization_denominator": localization_denominator,
            "localization_squared_error_sum_m2": localization_squared_error_sum,
            "localization_rmse_m": localization_rmse_m,
            "localization_defined": localization_defined,
        }
    )


FaultKind = Literal["sensor", "node", "any"]


def score_fault_state(
    fault_probability: np.ndarray,
    tape: PersistentFaultTape,
    *,
    kind: FaultKind = "any",
    score_mask: np.ndarray | None = None,
) -> dict[str, object]:
    if kind not in ("sensor", "node", "any"):
        raise ValueError("kind must be sensor, node, or any")
    probability = np.asarray(fault_probability, dtype=np.float64)
    if probability.shape != tape.sensor_fault.shape:
        raise ValueError(f"fault_probability must have shape {tape.sensor_fault.shape}")
    if (
        not np.isfinite(probability).all()
        or np.any(probability < 0.0)
        or np.any(probability > 1.0)
    ):
        raise ValueError("fault_probability must be finite and in [0, 1]")
    truth = (
        tape.sensor_fault
        if kind == "sensor"
        else tape.node_fault
        if kind == "node"
        else tape.sensor_fault | tape.node_fault
    )
    selected = _score_mask(score_mask, truth.shape)
    residual = probability[selected] - truth.astype(np.float64)[selected]
    denominator = int(np.count_nonzero(selected))
    brier_sum = float(np.sum(np.square(residual), dtype=np.float64))
    return _strict_result(
        {
            "schema": "autorole.persistent-fault-score.v1",
            "tape_sha256": tape.tape_sha256,
            "fault_kind": kind,
            "scored_values": denominator,
            "brier_denominator": denominator,
            "brier_sum": brier_sum,
            "brier": brier_sum / denominator,
        }
    )


__all__ = [
    "score_event_region",
    "score_fault_state",
    "score_signed_field_reconstruction",
]
