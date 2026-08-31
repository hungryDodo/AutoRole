"""Full-denominator scoring and whole-arm gates for event-region headroom."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.experiment.persistent_event_region_headroom import (
    PHYSICAL_GATE_AXES,
    PLANNED_GATE_AXES,
    PRIMARY_COMPONENTS,
    REALIZED_GATE_AXES,
    REQUESTED_GATE_AXES,
    EventHeadroomContract,
)
from autorole.experiment.persistent_event_region_headroom_episode import (
    ReleasedEventEvaluation,
    consumer_issue_realized,
    require_evaluator_issued_release,
)
from autorole.sim.causal_physical_episode import CausalEpisodeStepResult
from autorole.sim.persistent_recovery_scoring import (
    RecoveryScoringSpec,
    score_task_quality_recovery,
)
from autorole.sim.persistent_task_admission import score_admission_event_region


def score_event_case(
    contract: EventHeadroomContract,
    released: ReleasedEventEvaluation,
) -> dict[str, object]:
    """Score only the evaluator's frozen full-step consumer application timeline."""

    contract.require_actual_authority()
    _validate_release_binding(contract, released, prediction_required=True)
    rows = released.predictions
    tape = released.task_tape
    if len(rows) != tape.spec.steps or tuple(row.target_step for row in rows) != tuple(
        range(tape.spec.steps)
    ):
        raise ValueError("consumer prediction timeline must cover every target step")
    if len(released.results) != tape.spec.steps:
        raise ValueError("scored evaluator result roster must cover every target step")
    expected_available = tuple(consumer_issue_realized(result) for result in released.results)
    if tuple(row.consumer_available for row in rows) != expected_available:
        raise ValueError("consumer availability differs from source-native node-0 outage")
    issued = sum(row.issued for row in rows)
    ages = tuple(row.application_age for row in rows)
    availability = {
        "applicable": True,
        "target_steps": tape.spec.steps,
        "consumer_available_steps": sum(expected_available),
        "issued_steps": issued,
        "failed_target_steps": tape.spec.steps - issued,
        "failure_rate": (tape.spec.steps - issued) / tape.spec.steps,
        "held_application_steps": sum(not row.issued for row in rows),
        "application_age": list(ages),
        "p99_application_age": _p99(ages),
        "maximum_application_age": max(ages),
    }
    return _score_event_arrays(
        np.asarray([row.presence_probability for row in rows]),
        np.asarray([row.region_probability for row in rows]),
        np.asarray([row.center_m for row in rows]),
        released,
        task_availability=availability,
    )


def score_future_truth_ceiling(
    contract: EventHeadroomContract,
    released: ReleasedEventEvaluation,
) -> dict[str, object]:
    """Score full event truth only for the explicitly noncausal diagnostic."""

    contract.require_actual_authority()
    _validate_release_binding(contract, released, prediction_required=False)
    tape = released.task_tape
    return _score_event_arrays(
        tape.event_active.astype(np.float64),
        tape.event_region.astype(np.float64),
        tape.event_centers_m,
        released,
        task_availability={
            "applicable": False,
            "reason": "noncausal_task_truth_ceiling_has_no_consumer_application",
        },
    )


def _validate_release_binding(
    contract: EventHeadroomContract,
    released: ReleasedEventEvaluation,
    *,
    prediction_required: bool,
) -> None:
    require_evaluator_issued_release(released)
    case_ids = tuple(case.case_id for case in contract.admission_cases)
    if released.contract_sha256 != contract.document_sha256 or released.case_id not in case_ids:
        raise ValueError("released evaluation differs from the authorized contract/case roster")
    environment = released.environment_manifest
    episode = environment.get("episode")
    if not isinstance(episode, dict) or environment.get("case_id") != released.case_id:
        raise ValueError("released environment does not bind its case")
    if (
        episode.get("task_tape_sha256") != released.task_tape.tape_sha256
        or episode.get("fault_tape_sha256") != released.fault_tape.tape_sha256
        or episode.get("link_tape_sha256") != released.link_tape.tape_sha256
    ):
        raise ValueError("released tapes differ from the sealed environment")
    if prediction_required:
        if len(released.predictions) != 64 or len(released.results) != 64:
            raise ValueError("scientific score requires the complete evaluator-issued roster")
    elif released.predictions or released.results:
        raise ValueError("future truth ceiling must remain prediction/result free")


def _score_event_arrays(
    event_presence_probability: np.ndarray,
    region_probability: np.ndarray,
    center_prediction_m: np.ndarray,
    released: ReleasedEventEvaluation,
    *,
    task_availability: dict[str, object],
) -> dict[str, object]:
    tape = released.task_tape
    centers = np.asarray(center_prediction_m, dtype=np.float64)
    extent = np.asarray(released.extent_m, dtype=np.float64)
    if (
        centers.shape != (tape.spec.steps, 2)
        or not np.isfinite(centers).all()
        or np.any(centers < 0.0)
        or np.any(centers > extent)
    ):
        raise ValueError("center predictions must be finite and inside the world")
    admission = score_admission_event_region(
        event_presence_probability, region_probability, centers, tape
    )
    presence = np.asarray(event_presence_probability, dtype=np.float64)
    region = np.asarray(region_probability, dtype=np.float64)
    presence_step = np.square(presence - tape.event_active.astype(np.float64))
    region_node_step = np.square(region - tape.event_region.astype(np.float64))
    predicted = region >= 0.5
    intersection = np.count_nonzero(predicted & tape.event_region, axis=1)
    union = np.count_nonzero(predicted | tape.event_region, axis=1)
    iou_step = np.divide(
        intersection, union, out=np.ones(tape.spec.steps), where=union > 0
    )
    diagonal = math.hypot(*released.extent_m)
    center_error = np.linalg.norm(centers - tape.event_centers_m, axis=1) / diagonal
    center_error = np.where(tape.event_active, center_error, 0.0)
    node_loss = 0.5 * (presence_step[:, None] + region_node_step)
    global_loss = 0.25 * (
        presence_step
        + np.mean(region_node_step, axis=1)
        + (1.0 - iou_step)
        + center_error
    )
    recovery_spec = RecoveryScoringSpec()
    recovery = score_task_quality_recovery(
        node_loss, global_loss, released.fault_tape, released.link_tape,
        spec=recovery_spec,
    )
    actual_recovery = tuple(
        sum(row["fault_kind"] == kind for row in recovery["intervals"])
        for kind in ("sensor", "node", "link")
    )
    expected_recovery = sum(released.expected_recovery_intervals)
    if (
        recovery["interval_count"] != expected_recovery
        or actual_recovery != released.expected_recovery_intervals
        or recovery["mean_recovery_delay_steps"] is None
    ):
        raise ValueError("recovery scorer did not retain the full preregistered roster")
    components = {
        "presence_brier": float(admission["event_presence_brier"]),
        "node_region_brier": float(admission["detection_brier"]),
        "active_region_iou_loss": 1.0
        - float(admission["region_iou_active_step_macro"]),
        "localization_rmse_fraction": float(admission["localization_rmse_m"])
        / diagonal,
        "recovery_delay_fraction": float(recovery["mean_recovery_delay_steps"])
        / (recovery_spec.evaluation_tail_steps + 1),
    }
    primary = math.fsum(components.values()) / len(PRIMARY_COMPONENTS)
    result = {
        "schema": "autorole.persistent-event-region-headroom-score.v1",
        "primary_loss": primary,
        "primary_components": components,
        "event": admission,
        "recovery": recovery,
        "task_availability": task_availability,
        "full_denominators": {
            "presence_steps": tape.spec.steps,
            "node_region_values": int(tape.event_region.size),
            "iou_all_steps": tape.spec.steps,
            "iou_active_steps": int(np.count_nonzero(tape.event_active)),
            "localization_active_steps": int(np.count_nonzero(tape.event_active)),
            "sensor_recovery_intervals": actual_recovery[0],
            "node_recovery_intervals": actual_recovery[1],
            "link_recovery_intervals": actual_recovery[2],
            "task_availability_steps": (
                tape.spec.steps if task_availability["applicable"] else 0
            ),
        },
    }
    json.dumps(result, sort_keys=True, allow_nan=False)
    return result


def collect_work_accounting(
    released: ReleasedEventEvaluation,
) -> dict[str, object]:
    """Derive work and failure censoring only from one sealed evaluator bundle."""

    require_evaluator_issued_release(released)
    rows = tuple(released.results)
    if len(rows) != 64 or tuple(row.step for row in rows) != tuple(range(64)):
        raise ValueError("accounting requires the exact consecutive 64-step roster")
    step_duration_us = released.step_duration_us
    requested = _sum_resource(rows, "requested_resource")
    realized = _sum_resource(rows, "realized_resource")
    reserved = {"origin_payload_bytes": 0, "relay_payload_byte_hops": 0}
    logical = dict(reserved)
    physical: dict[str, int] = {}
    latencies: list[int] = []
    submitted = delivered = 0
    statuses: dict[str, int] = {}
    for result in rows:
        for ledger in result.node_ledgers:
            for target, value in (
                (reserved, ledger.reserved_logical),
                (logical, ledger.realized_logical),
            ):
                target["origin_payload_bytes"] += value.origin_payload_bytes
                target["relay_payload_byte_hops"] += value.relay_payload_byte_hops
            for name in ledger.transport.__dataclass_fields__:
                if name != "node":
                    physical[name] = physical.get(name, 0) + getattr(
                        ledger.transport, name
                    )
        start = result.step * step_duration_us
        for route in result.batch.routes:
            submitted += 1
            delivered += int(route.receiver_delivered)
            latencies.append(_route_censored_latency(
                route, start_time_us=start, deadline_us=step_duration_us,
            ))
            statuses[route.status] = statuses.get(route.status, 0) + 1
    requested_gate = {name: requested[name] for name in REQUESTED_GATE_AXES}
    realized_gate = {name: realized[name] for name in REALIZED_GATE_AXES}
    physical_gate = {name: physical.get(name, 0) for name in PHYSICAL_GATE_AXES}
    planned_gate = {
        "planned_frame_byte_hops": sum(
            result.batch.planned_frame_byte_hops for result in rows
        )
    }
    report = {
        "requested_resource": requested,
        "reserved_logical": reserved,
        "realized_resource": realized,
        "realized_logical": logical,
        "retry_inclusive_transport": physical,
        "route_statuses": statuses,
        "requested_gate_axes": requested_gate,
        "realized_gate_axes": realized_gate,
        "physical_gate_axes": physical_gate,
        "planned_gate_axes": planned_gate,
        "failure_censored_latency_us": latencies,
        "submitted_routes": submitted,
        "delivered_routes": delivered,
        "failed_routes": submitted - delivered,
        "failure_rate": None if not submitted else (submitted - delivered) / submitted,
        "latency_p99_us": _p99(latencies),
        "episode_spec_sha256": released.episode_spec_sha256,
        "censor_deadline_us": step_duration_us,
    }
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


def _sum_resource(
    rows: tuple[CausalEpisodeStepResult, ...], attribute: str
) -> dict[str, int]:
    first = getattr(rows[0].node_ledgers[0], attribute)
    totals = {name: 0 for name in first.__dataclass_fields__}
    for result in rows:
        for ledger in result.node_ledgers:
            value = getattr(ledger, attribute)
            for name in totals:
                totals[name] += getattr(value, name)
    return totals


def _p99(values: Sequence[int]) -> int:
    ordered = sorted(int(value) for value in values)
    if any(value < 0 for value in ordered):
        raise ValueError("latencies must be non-negative")
    return 0 if not ordered else ordered[math.ceil(0.99 * len(ordered)) - 1]


def _route_censored_latency(
    route: object, *, start_time_us: int, deadline_us: int,
) -> int:
    delivered = getattr(route, "receiver_delivered", None)
    delivery_time = getattr(route, "receiver_delivery_time_us", None)
    if type(delivered) is not bool or type(start_time_us) is not int or type(deadline_us) is not int:
        raise TypeError("route censoring requires typed delivery and deadline values")
    if delivered:
        if type(delivery_time) is not int:
            raise ValueError("delivered route must carry an integer delivery time")
        latency = delivery_time - start_time_us
        if not 0 <= latency <= deadline_us:
            raise ValueError("delivered route latency is outside its sealed deadline")
        return latency
    if delivery_time is not None:
        raise ValueError("undelivered route cannot carry a delivery time")
    return deadline_us + 1


def environment_sha256(manifest: dict[str, object]) -> str:
    """Bind coordinate/graph/tapes/resource/radio/transport semantics across arms."""

    encoded = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "collect_work_accounting", "environment_sha256", "score_event_case",
    "score_future_truth_ceiling",
]
