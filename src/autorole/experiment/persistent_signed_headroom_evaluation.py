"""Sealed scoring, three-layer work accounting, and train-only admission gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np

from autorole.experiment.persistent_signed_headroom_contract import (
    ArmContract,
    FROZEN_NODE_COUNT,
    FROZEN_STEPS,
    SignedHeadroomContract,
)
from autorole.experiment.persistent_signed_headroom_episode import (
    EngineeringReleasedEvaluation,
    ReleasedSignedEvaluation,
)
from autorole.experiment.persistent_signed_headroom_prediction import (
    EngineeringPredictionAvailability,
    FrozenSinkPrediction,
    PREDICTION_PROTOCOL,
    PredictionAvailability,
    summarize_prediction_availability,
    validate_prediction_roster,
)
from autorole.sim.persistent_task_scoring import score_signed_field_reconstruction


def _non_negative_fields(value: object) -> None:
    for name in value.__dataclass_fields__:  # type: ignore[attr-defined]
        item = getattr(value, name)
        if type(item) is not int or item < 0:
            raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class RequestedWork:
    sensing_ops: int = 0
    compute_units: int = 0
    radio_listen_us: int = 0
    origin_payload_bytes: int = 0
    relay_logical_payload_byte_hops: int = 0
    planned_frame_byte_hops: int = 0

    def __post_init__(self) -> None:
        _non_negative_fields(self)

    def __add__(self, other: object) -> "RequestedWork":
        if not isinstance(other, RequestedWork):
            return NotImplemented
        return RequestedWork(**{
            name: getattr(self, name) + getattr(other, name)
            for name in self.__dataclass_fields__
        })


@dataclass(frozen=True)
class RealizedWork:
    sensing_ops: int = 0
    compute_units: int = 0
    radio_listen_us: int = 0
    origin_payload_bytes: int = 0
    relay_logical_payload_byte_hops: int = 0

    def __post_init__(self) -> None:
        _non_negative_fields(self)

    def __add__(self, other: object) -> "RealizedWork":
        if not isinstance(other, RealizedWork):
            return NotImplemented
        return RealizedWork(**{
            name: getattr(self, name) + getattr(other, name)
            for name in self.__dataclass_fields__
        })


@dataclass(frozen=True)
class TransportWork:
    tx_frame_bytes: int = 0
    rx_frame_bytes: int = 0
    tx_airtime_us: int = 0
    rx_airtime_us: int = 0
    idle_listen_us: int = 0
    retry_attempts: int = 0

    def __post_init__(self) -> None:
        _non_negative_fields(self)

    def __add__(self, other: object) -> "TransportWork":
        if not isinstance(other, TransportWork):
            return NotImplemented
        return TransportWork(**{
            name: getattr(self, name) + getattr(other, name)
            for name in self.__dataclass_fields__
        })


@dataclass(frozen=True)
class LatencyResult:
    requested_task_routes: int
    failed_task_routes: int
    censored_delay_us: tuple[int, ...]
    p99_censored_us: int
    failure_rate: float

    def __post_init__(self) -> None:
        if (
            type(self.requested_task_routes) is not int
            or self.requested_task_routes < 1
            or type(self.failed_task_routes) is not int
            or not 0 <= self.failed_task_routes <= self.requested_task_routes
        ):
            raise ValueError("latency route denominators are invalid")
        values = tuple(self.censored_delay_us)
        if len(values) != self.requested_task_routes or any(
            type(value) is not int or value < 0 for value in values
        ):
            raise ValueError("latency population must cover every requested task route")
        if self.p99_censored_us != _nearest_rank(values, 0.99):
            raise ValueError("p99_censored_us must use the nearest-rank contract")
        expected = self.failed_task_routes / self.requested_task_routes
        if not math.isfinite(self.failure_rate) or self.failure_rate != expected:
            raise ValueError("failure_rate differs from its exact denominator")
        object.__setattr__(self, "censored_delay_us", values)


@dataclass(frozen=True)
class TaskLoss:
    squared_error_sum: float
    denominator: int
    mse: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.squared_error_sum)
            or self.squared_error_sum < 0.0
            or type(self.denominator) is not int
            or self.denominator < 1
            or not math.isfinite(self.mse)
            or self.mse != self.squared_error_sum / self.denominator
        ):
            raise ValueError("task loss has a non-finite or inconsistent denominator")


@dataclass(frozen=True)
class ArmCaseResult:
    case_id: str
    case_roster: str
    arm: str
    gate_role: str
    admission_eligible: bool
    telemetry_accounted: bool
    contract_config_sha256: str
    environment_sha256: str
    episode_spec_sha256: str
    action_trace_sha256: str
    censor_deadline_us: int
    prediction_cut: str
    prediction_consumer: int
    prediction_availability: PredictionAvailability
    task: TaskLoss
    requested: RequestedWork
    realized: RealizedWork
    transport: TransportWork
    latency: LatencyResult

    def __post_init__(self) -> None:
        if (
            not self.case_id or self.case_roster not in ("fit", "admission")
            or len(self.contract_config_sha256) != 64
            or len(self.environment_sha256) != 64
            or len(self.episode_spec_sha256) != 64
            or len(self.action_trace_sha256) != 64
            or type(self.censor_deadline_us) is not int
            or self.censor_deadline_us < 1
        ):
            raise ValueError("case id and environment SHA must be present")
        if self.prediction_cut != PREDICTION_PROTOCOL or self.prediction_consumer != 0:
            raise ValueError("primary prediction endpoint differs from the frozen sink cut")
        if self.task.denominator % self.prediction_availability.target_steps:
            raise ValueError("task loss must retain every prediction target step")
        if (
            self.prediction_availability.target_steps != FROZEN_STEPS
            or self.task.denominator != FROZEN_STEPS * FROZEN_NODE_COUNT
        ):
            raise ValueError("scientific task loss must cover exactly 64x20 values")
        json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class EngineeringSmokeResult:
    """Accounted unit/smoke output that is structurally admission-ineligible."""

    case_id: str
    case_roster: str
    arm: str
    admission_eligible: bool
    scientific_evidence: bool
    contract_config_sha256: str
    environment_sha256: str
    episode_spec_sha256: str
    action_trace_sha256: str
    censor_deadline_us: int
    prediction_cut: str
    prediction_consumer: int
    prediction_availability: EngineeringPredictionAvailability
    task: TaskLoss
    requested: RequestedWork
    realized: RealizedWork
    transport: TransportWork
    latency: LatencyResult

    def __post_init__(self) -> None:
        if self.admission_eligible or self.scientific_evidence:
            raise ValueError("engineering smoke can never be admission evidence")
        if (
            self.case_roster not in ("fit", "admission")
            or len(self.contract_config_sha256) != 64
        ):
            raise ValueError("engineering result lacks contract/roster provenance")
        if self.prediction_cut != PREDICTION_PROTOCOL or self.prediction_consumer != 0:
            raise ValueError("engineering prediction endpoint differs from the protocol")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _nearest_rank(values: tuple[int, ...], probability: float) -> int:
    if not values:
        raise ValueError("nearest-rank population cannot be empty")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(probability * len(ordered)) - 1)]


def _action_trace_sha(
    released: ReleasedSignedEvaluation | EngineeringReleasedEvaluation,
) -> str:
    rows = []
    for result in released.results:
        for node, resource in enumerate(result.resources):
            decision = resource.decision
            rows.append({
                "step": result.step,
                "node": node,
                "power_intent": asdict(resource.intent),
                "fast_decision": {
                    "payload_hex": (
                        None if decision.payload is None else decision.payload.hex()
                    ),
                    "destination": decision.destination,
                    "semantic_slot": decision.semantic_slot,
                    "packet_class": decision.packet_class,
                    "hop_limit": decision.hop_limit,
                },
            })
    canonical = json.dumps(
        rows, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _task_loss(
    prediction_q7: np.ndarray,
    released: ReleasedSignedEvaluation | EngineeringReleasedEvaluation,
) -> TaskLoss:
    prediction = prediction_q7.astype(np.float64) / 127.0
    score = score_signed_field_reconstruction(prediction, released.task_tape)
    return TaskLoss(
        squared_error_sum=float(score["squared_error_sum"]),
        denominator=int(score["mse_denominator"]),
        mse=float(score["mse"]),
    )


def _evaluate_accounted(
    arm: ArmContract,
    released: ReleasedSignedEvaluation | EngineeringReleasedEvaluation,
    prediction_rows: tuple[FrozenSinkPrediction, ...] | None = None,
) -> dict[str, object]:
    if not isinstance(arm, ArmContract) or not arm.telemetry_accounted or arm.gate_role == "diagnostic":
        raise ValueError("paid evaluation requires a telemetry-accounted non-diagnostic arm")
    if not isinstance(released, (ReleasedSignedEvaluation, EngineeringReleasedEvaluation)):
        raise TypeError("released must come from a sealed evaluator path")
    environment = released.environment_manifest
    try:
        episode_manifest = environment["episode"]
        spec = episode_manifest["spec"]
        step_duration_us = spec["step_duration_us"]
        config_sha256 = environment["config_sha256"]
        case_roster = environment["case_roster"]
    except (KeyError, TypeError) as error:
        raise ValueError("sealed environment lacks the episode deadline spec") from error
    if (
        type(config_sha256) is not str
        or len(config_sha256) != 64
        or case_roster not in ("fit", "admission")
        or environment.get("case_id") != released.case_id
    ):
        raise ValueError("sealed environment lacks exact contract/case provenance")
    if type(step_duration_us) is not int or step_duration_us < 1:
        raise ValueError("sealed episode step_duration_us must be positive")
    if tuple(result.step for result in released.results) != tuple(
        range(released.task_tape.spec.steps)
    ):
        raise ValueError("sealed evaluator step roster must be complete and consecutive")
    spec_canonical = json.dumps(
        spec, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    spec_sha = hashlib.sha256(spec_canonical.encode("utf-8")).hexdigest()
    roster = released.predictions if prediction_rows is None else tuple(prediction_rows)
    validate_prediction_roster(
        roster,
        node_count=released.task_tape.values_q7.shape[1],
        steps=released.task_tape.spec.steps,
    )
    predictions = np.asarray([row.values_q7 for row in roster], dtype=np.int16)
    expected_shape = released.task_tape.values_q7.shape
    if predictions.shape != expected_shape:
        raise ValueError("frozen prediction roster shape differs from task truth")
    requested = RequestedWork()
    realized = RealizedWork()
    transport = TransportWork()
    delays: list[int] = []
    failures = 0
    for step_result in released.results:
        for ledger in step_result.node_ledgers:
            request = ledger.requested_resource
            actual = ledger.realized_resource
            requested = requested + RequestedWork(
                sensing_ops=request.sensing_ops,
                compute_units=request.compute_units,
                radio_listen_us=request.radio_listen_us,
                origin_payload_bytes=request.origin_payload_bytes,
                relay_logical_payload_byte_hops=request.relay_logical_payload_byte_hops,
            )
            realized = realized + RealizedWork(
                sensing_ops=actual.sensing_ops,
                compute_units=actual.compute_units,
                radio_listen_us=actual.radio_listen_us,
                origin_payload_bytes=actual.origin_payload_bytes,
                relay_logical_payload_byte_hops=actual.relay_logical_payload_byte_hops,
            )
            physical = ledger.transport
            transport = transport + TransportWork(
                tx_frame_bytes=physical.tx_frame_bytes,
                rx_frame_bytes=physical.rx_frame_bytes,
                tx_airtime_us=physical.tx_airtime_us,
                rx_airtime_us=physical.rx_airtime_us,
                idle_listen_us=physical.idle_listen_us,
                retry_attempts=physical.retry_attempts,
            )
        requested = RequestedWork(
            **{
                **asdict(requested),
                "planned_frame_byte_hops": (
                    requested.planned_frame_byte_hops
                    + step_result.batch.planned_frame_byte_hops
                ),
            }
        )
        start = step_result.step * step_duration_us
        for route in step_result.batch.routes:
            if route.key.packet_class != "task":
                continue
            if route.receiver_delivered:
                if route.receiver_delivery_time_us is None:
                    raise ValueError("delivered route lacks receiver delivery time")
                delay = route.receiver_delivery_time_us - start
                if not 0 <= delay <= step_duration_us:
                    raise ValueError("delivered task route falls outside its step deadline")
            else:
                failures += 1
                delay = step_duration_us + 1
            delays.append(delay)
    latency_values = tuple(delays)
    latency = LatencyResult(
        requested_task_routes=len(latency_values),
        failed_task_routes=failures,
        censored_delay_us=latency_values,
        p99_censored_us=_nearest_rank(latency_values, 0.99),
        failure_rate=failures / len(latency_values),
    )
    return {
        "case_id": released.case_id,
        "case_roster": case_roster,
        "arm": arm.name,
        "contract_config_sha256": config_sha256,
        "environment_sha256": released.environment_sha256,
        "episode_spec_sha256": spec_sha,
        "action_trace_sha256": _action_trace_sha(released),
        "censor_deadline_us": step_duration_us,
        "prediction_cut": PREDICTION_PROTOCOL,
        "prediction_consumer": 0,
        "prediction_availability": summarize_prediction_availability(
            roster, scientific=type(released) is ReleasedSignedEvaluation
        ),
        "task": _task_loss(predictions, released),
        "requested": requested,
        "realized": realized,
        "transport": transport,
        "latency": latency,
    }


def evaluate_paid_arm(
    contract: SignedHeadroomContract,
    arm: ArmContract,
    released: ReleasedSignedEvaluation,
) -> ArmCaseResult:
    contract.require_actual_authority()
    if contract.arm(arm.name) != arm:
        raise ValueError("arm does not belong to this frozen contract")
    if not isinstance(released, ReleasedSignedEvaluation):
        raise TypeError("scientific scoring requires the GO-gated released type")
    _require_contract_environment(contract, arm, released)
    return ArmCaseResult(
        gate_role=arm.gate_role,
        admission_eligible=arm.admission_eligible,
        telemetry_accounted=arm.telemetry_accounted,
        **_evaluate_accounted(arm, released),
    )


def evaluate_engineering_smoke(
    arm: ArmContract,
    released: EngineeringReleasedEvaluation,
) -> EngineeringSmokeResult:
    if not isinstance(released, EngineeringReleasedEvaluation):
        raise TypeError("engineering scoring requires its ineligible released type")
    return EngineeringSmokeResult(
        admission_eligible=False,
        scientific_evidence=False,
        **_evaluate_accounted(arm, released),
    )


def _validate_message_replay(
    source: tuple[FrozenSinkPrediction, ...],
    replay: tuple[FrozenSinkPrediction, ...],
) -> None:
    if len(source) != len(replay):
        raise ValueError("message replay prediction roster length differs")
    for original, masked in zip(source, replay):
        provenance = (
            "target_step", "consumer_node", "consumer_available", "issued",
            "issued_cut", "hold_reason", "application_age_steps",
        )
        if any(getattr(original, name) != getattr(masked, name) for name in provenance):
            raise ValueError("message replay changed issue or availability provenance")
        if original.values_q7[0] != masked.values_q7[0]:
            raise ValueError("message replay may not alter node 0's paid local sample")


def _require_contract_environment(
    contract: SignedHeadroomContract,
    arm: ArmContract,
    released: ReleasedSignedEvaluation,
) -> None:
    environment = released.environment_manifest
    if environment.get("config_sha256") != contract.config_sha256:
        raise ValueError("released environment belongs to a different contract")
    case_id = released.case_id
    if environment.get("case_id") != case_id:
        raise ValueError("released case id differs from its sealed environment")
    fit_ids = {case.case_id for case in contract.fit_cases}
    admission_ids = {case.case_id for case in contract.admission_cases}
    expected_roster = (
        "fit" if case_id in fit_ids
        else "admission" if case_id in admission_ids
        else None
    )
    if environment.get("case_roster") != expected_roster or expected_roster is None:
        raise ValueError("released case is outside the frozen fit/admission roster")
    if expected_roster == "fit" and arm.name != "fit_grid_static_reporters":
        raise ValueError("fit truth may score only the frozen static selector arm")


def evaluate_replayed_message_ablation(
    contract: SignedHeadroomContract,
    released: ReleasedSignedEvaluation,
) -> ArmCaseResult:
    """Score payload masking against the exact candidate action/transport trace."""

    contract.require_actual_authority()
    if not isinstance(released, ReleasedSignedEvaluation):
        raise TypeError("scientific replay requires the GO-gated released type")
    arm = contract.arm("paid_h3_no_messages")
    _require_contract_environment(contract, arm, released)
    replay_predictions = released.message_replay_predictions
    if replay_predictions is None:
        raise ValueError("sealed evaluator has no atomic message replay roster")
    _validate_message_replay(released.predictions, replay_predictions)
    return ArmCaseResult(
        gate_role=arm.gate_role,
        admission_eligible=arm.admission_eligible,
        telemetry_accounted=arm.telemetry_accounted,
        **_evaluate_accounted(arm, released, replay_predictions),
    )


def evaluate_engineering_message_replay(
    arm: ArmContract,
    released: EngineeringReleasedEvaluation,
) -> EngineeringSmokeResult:
    if arm.name != "paid_h3_no_messages":
        raise ValueError("engineering message replay requires the no-messages arm")
    replay_predictions = released.message_replay_predictions
    if replay_predictions is None:
        raise ValueError("sealed evaluator has no atomic message replay roster")
    _validate_message_replay(released.predictions, replay_predictions)
    return EngineeringSmokeResult(
        admission_eligible=False,
        scientific_evidence=False,
        **_evaluate_accounted(arm, released, replay_predictions),
    )


__all__ = [
    "ArmCaseResult", "EngineeringSmokeResult", "LatencyResult",
    "PredictionAvailability", "RealizedWork",
    "RequestedWork", "TaskLoss", "TransportWork", "evaluate_engineering_smoke",
    "evaluate_engineering_message_replay", "evaluate_paid_arm",
    "evaluate_replayed_message_ablation",
]
