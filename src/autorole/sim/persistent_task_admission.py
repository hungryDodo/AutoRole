"""Fail-closed metrics for persistent-task admission experiments.

The diagnostic scorers support masks. Scientific admission does not: signed
reconstruction covers every node at every step, event detection covers every
node at every step, and localization covers every active event step.
"""

from __future__ import annotations

import numpy as np

from autorole.sim.persistent_fault_tapes import PersistentFaultTape
from autorole.sim.persistent_physical_tasks import EventRegionTape, SignedMultiEventTape
from autorole.sim.persistent_task_scoring import (
    score_event_region,
    score_fault_state,
    score_signed_field_reconstruction,
)


def score_admission_signed_reconstruction(
    prediction: np.ndarray, tape: SignedMultiEventTape
) -> dict[str, object]:
    """Score exactly ``steps * nodes`` signed field values."""

    result = score_signed_field_reconstruction(prediction, tape)
    expected = int(tape.values.size)
    if result["mse_denominator"] != expected or result["scored_values"] != expected:
        raise RuntimeError("signed admission scorer changed its full denominator")
    return {
        **result,
        "admission_scope": "all_nodes_all_steps",
        "admission_denominator": expected,
    }


def score_admission_event_region(
    event_presence_probability: np.ndarray,
    region_probability: np.ndarray,
    center_prediction_m: np.ndarray,
    tape: EventRegionTape,
) -> dict[str, object]:
    """Score presence, full region support, and every active event center."""

    if center_prediction_m is None:
        raise ValueError("admission requires a center prediction for every step")
    presence = np.asarray(event_presence_probability, dtype=np.float64)
    if presence.shape != (tape.spec.steps,):
        raise ValueError(
            f"event_presence_probability must have shape {(tape.spec.steps,)}"
        )
    if (
        not np.isfinite(presence).all()
        or np.any(presence < 0.0)
        or np.any(presence > 1.0)
    ):
        raise ValueError("event presence probabilities must be finite and in [0, 1]")
    presence_residual = presence - tape.event_active.astype(np.float64)
    presence_brier_sum = float(
        np.sum(np.square(presence_residual), dtype=np.float64)
    )
    result = score_event_region(
        region_probability,
        tape,
        center_prediction_m=center_prediction_m,
    )
    expected_detection = int(tape.event_region.size)
    expected_localization = int(np.count_nonzero(tape.event_active))
    if result["detection_denominator"] != expected_detection:
        raise RuntimeError("event admission scorer changed its full denominator")
    if (
        result["localization_denominator"] != expected_localization
        or not result["localization_defined"]
    ):
        raise RuntimeError("event admission omitted an active localization step")
    predicted_region = np.asarray(region_probability, dtype=np.float64) >= 0.5
    intersection = np.count_nonzero(predicted_region & tape.event_region, axis=1)
    union = np.count_nonzero(predicted_region | tape.event_region, axis=1)
    per_step_iou = np.divide(
        intersection,
        union,
        out=np.ones(tape.spec.steps, dtype=np.float64),
        where=union > 0,
    )
    active_iou = per_step_iou[tape.event_active]
    return {
        **result,
        "admission_scope": "all_nodes_all_steps_and_all_active_centers",
        "event_presence_denominator": tape.spec.steps,
        "event_presence_brier_sum": presence_brier_sum,
        "event_presence_brier": presence_brier_sum / tape.spec.steps,
        "event_presence_accuracy_at_0_5": float(
            np.mean((presence >= 0.5) == tape.event_active)
        ),
        "region_iou_all_step_macro": float(np.mean(per_step_iou)),
        "region_iou_active_step_macro": float(np.mean(active_iou)),
        "region_iou_active_step_denominator": expected_localization,
        "admission_detection_denominator": expected_detection,
        "admission_localization_denominator": expected_localization,
    }


def score_admission_fault_state(
    fault_probability: np.ndarray,
    tape: PersistentFaultTape,
    *,
    kind: str = "any",
) -> dict[str, object]:
    """Score fault probabilities at every node and every step."""

    result = score_fault_state(fault_probability, tape, kind=kind)
    expected = int(tape.sensor_fault.size)
    if result["brier_denominator"] != expected or result["scored_values"] != expected:
        raise RuntimeError("fault admission scorer changed its full denominator")
    return {
        **result,
        "admission_scope": "all_nodes_all_steps",
        "admission_denominator": expected,
    }


__all__ = [
    "score_admission_event_region",
    "score_admission_fault_state",
    "score_admission_signed_reconstruction",
]
