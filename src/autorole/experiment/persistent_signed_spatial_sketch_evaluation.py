"""Sealed scoring and the two-case direct spatial-sketch sufficiency gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import weakref

import numpy as np

from autorole.experiment.persistent_signed_headroom_evaluation import (
    LatencyResult,
    RealizedWork,
    RequestedWork,
    TaskLoss,
    TransportWork,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import (
    CONTROL_ORDER,
    DirectCandidateContract,
    SpatialSketchContract,
    require_loaded_spatial_sketch_contract,
)
from autorole.experiment.persistent_signed_spatial_sketch_episode import (
    ReleasedSpatialEvaluation,
    require_issued_spatial_evaluation,
)
from autorole.experiment.persistent_signed_spatial_sketch_prediction import (
    SpatialPredictionAvailability,
    summarize_spatial_prediction_availability,
)
from autorole.experiment.persistent_signed_spatial_sketch_step_end import (
    project_step_end_sink_input,
)
from autorole.sim.persistent_task_scoring import score_signed_field_reconstruction


DIRECT_ARM = "selected_spatial_sketch_direct_same_cut"
STATIC_ARM = "fit_grid_static_reporters_same_cut"


def _sha(value: object, name: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    try:
        canonical = bytes.fromhex(value).hex()
    except ValueError as error:
        raise ValueError(f"{name} must be a lowercase SHA-256") from error
    if canonical != value:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def _nearest_rank(values: tuple[int, ...], probability: float) -> int:
    if not values:
        raise ValueError("nearest-rank population cannot be empty")
    return sorted(values)[max(0, math.ceil(probability * len(values)) - 1)]


def _nonnegative_dataclass(value: object) -> None:
    for name in value.__dataclass_fields__:  # type: ignore[attr-defined]
        item = getattr(value, name)
        if type(item) is not int or item < 0:
            raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class PrimitiveOrMacWork:
    local_basis_projection_mac_ops: int = 0
    merge_component_add_ops: int = 0
    codec_encode_primitive_ops: int = 0
    codec_decode_primitive_ops: int = 0
    sink_decoder_mac_ops: int = 0

    def __post_init__(self) -> None:
        _nonnegative_dataclass(self)


@dataclass(frozen=True, eq=False)
class SpatialArmResult:
    case_id: str
    case_roster: str
    arm: str
    candidate_name: str | None
    static_reporters: tuple[int, ...] | None
    contract_config_sha256: str
    environment_sha256: str
    episode_spec_sha256: str
    action_trace_sha256: str
    tree_sha256: str
    decoder_sha256: str
    prediction_availability: SpatialPredictionAvailability
    task: TaskLoss
    requested: RequestedWork
    realized: RealizedWork
    transport: TransportWork
    latency: LatencyResult
    primitive_or_mac: PrimitiveOrMacWork
    physical_feasible: bool

    def __post_init__(self) -> None:
        if not self.case_id or self.case_roster not in ("fit", "tune"):
            raise ValueError("direct screen accepts only frozen fit/tune rows")
        for name in (
            "contract_config_sha256", "environment_sha256", "episode_spec_sha256",
            "action_trace_sha256", "tree_sha256", "decoder_sha256",
        ):
            _sha(getattr(self, name), name)
        if self.arm == DIRECT_ARM:
            if not self.candidate_name or self.static_reporters is not None:
                raise ValueError("direct candidate row requires only candidate identity")
        elif self.arm == STATIC_ARM:
            if self.candidate_name is not None or self.static_reporters is None:
                raise ValueError("static row requires only its reporter-set identity")
        elif self.arm in CONTROL_ORDER:
            if self.candidate_name is not None or self.static_reporters is not None:
                raise ValueError("non-static control cannot carry candidate metadata")
        else:
            raise ValueError("arm is outside the direct-screen roster")
        if self.task.denominator != 64 * 20:
            raise ValueError("direct task score must cover exactly 64x20 values")
        if self.prediction_availability.target_steps != 64:
            raise ValueError("prediction availability must cover exactly 64 steps")
        if self.physical_feasible is not True:
            raise ValueError("incomplete or physically invalid arms cannot enter the gate")
        json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_ISSUED_ARM_RESULTS: weakref.WeakSet[SpatialArmResult] = weakref.WeakSet()


def _require_issued_rows(rows: tuple[SpatialArmResult, ...]) -> None:
    if any(
        not isinstance(row, SpatialArmResult) or row not in _ISSUED_ARM_RESULTS
        for row in rows
    ):
        raise TypeError("gate inputs must be sealed scorer-issued arm results")


@dataclass(frozen=True)
class DirectTuneCase:
    case_id: str
    reference_arm: str
    reference_mse: float
    candidate_mse: float
    relative_mse_gain: float
    passed: bool

    def __post_init__(self) -> None:
        if (
            not self.case_id
            or self.reference_arm not in CONTROL_ORDER
            or not math.isfinite(self.reference_mse)
            or self.reference_mse <= 0.0
            or not math.isfinite(self.candidate_mse)
            or self.candidate_mse < 0.0
            or not math.isfinite(self.relative_mse_gain)
            or self.relative_mse_gain != (self.reference_mse - self.candidate_mse) / self.reference_mse
            or self.passed != (self.relative_mse_gain >= 0.15)
        ):
            raise ValueError("direct tune case is non-finite or inconsistent")


@dataclass(frozen=True)
class DirectTuneGate:
    decision: str
    selected_candidate: str
    selected_static_reporters: tuple[int, ...]
    cases: tuple[DirectTuneCase, ...]
    passing_cases: int
    aggregate_candidate_mse: float
    aggregate_reference_mse: float
    aggregate_relative_mse_gain: float
    work_used_for_gate: bool

    def __post_init__(self) -> None:
        rows = tuple(self.cases)
        if len(rows) != 2 or self.passing_cases != sum(row.passed for row in rows):
            raise ValueError("direct tune gate must contain both exact cases")
        expected = (
            self.aggregate_reference_mse - self.aggregate_candidate_mse
        ) / self.aggregate_reference_mse
        if (
            not self.selected_candidate
            or len(self.selected_static_reporters) != 4
            or self.aggregate_reference_mse <= 0.0
            or not all(math.isfinite(value) for value in (
                self.aggregate_candidate_mse,
                self.aggregate_reference_mse,
                self.aggregate_relative_mse_gain,
            ))
            or self.aggregate_relative_mse_gain != expected
            or self.work_used_for_gate
        ):
            raise ValueError("aggregate direct tune gate is inconsistent")
        passed = self.passing_cases == 2 and self.aggregate_relative_mse_gain >= 0.15
        expected_decision = "PASS_DIRECT_SPATIAL_HEADROOM" if passed else "STOP_NO_DIRECT_SPATIAL_HEADROOM"
        if self.decision != expected_decision:
            raise ValueError("direct tune decision differs from the frozen predicate")
        object.__setattr__(self, "cases", rows)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _action_trace_sha(released: ReleasedSpatialEvaluation) -> str:
    rows = []
    for result in released.results:
        for node, resource in enumerate(result.resources):
            decision = resource.decision
            rows.append({
                "step": result.step,
                "node": node,
                "power_intent": asdict(resource.intent),
                "fast_decision": {
                    "payload_hex": None if decision.payload is None else decision.payload.hex(),
                    "destination": decision.destination,
                    "semantic_slot": decision.semantic_slot,
                    "packet_class": decision.packet_class,
                    "hop_limit": decision.hop_limit,
                },
            })
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _accounting(released: ReleasedSpatialEvaluation) -> tuple[
    RequestedWork, RealizedWork, TransportWork, LatencyResult, str
]:
    environment = released.environment_manifest
    episode = environment.get("episode")
    if not isinstance(episode, dict) or not isinstance(episode.get("spec"), dict):
        raise ValueError("sealed environment lacks an episode spec")
    spec = episode["spec"]
    step_duration = spec.get("step_duration_us")
    if step_duration != 100_000:
        raise ValueError("direct screen requires the frozen 100 ms step")
    spec_json = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    requested, realized, transport = RequestedWork(), RealizedWork(), TransportWork()
    delays: list[int] = []
    failures = 0
    for result in released.results:
        for ledger in result.node_ledgers:
            request, actual, physical = ledger.requested_resource, ledger.realized_resource, ledger.transport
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
            transport = transport + TransportWork(
                tx_frame_bytes=physical.tx_frame_bytes,
                rx_frame_bytes=physical.rx_frame_bytes,
                tx_airtime_us=physical.tx_airtime_us,
                rx_airtime_us=physical.rx_airtime_us,
                idle_listen_us=physical.idle_listen_us,
                retry_attempts=physical.retry_attempts,
            )
        requested = RequestedWork(**{
            **asdict(requested),
            "planned_frame_byte_hops": (
                requested.planned_frame_byte_hops + result.batch.planned_frame_byte_hops
            ),
        })
        start = result.step * step_duration
        for route in result.batch.routes:
            if route.key.packet_class != "task":
                continue
            if route.receiver_delivered:
                if route.receiver_delivery_time_us is None:
                    raise ValueError("delivered task route lacks a receipt time")
                delay = route.receiver_delivery_time_us - start
                if not 0 <= delay <= step_duration:
                    raise ValueError("delivered route falls outside its task step")
            else:
                failures += 1
                delay = step_duration + 1
            delays.append(delay)
    values = tuple(delays)
    latency = LatencyResult(
        requested_task_routes=len(values),
        failed_task_routes=failures,
        censored_delay_us=values,
        p99_censored_us=_nearest_rank(values, 0.99),
        failure_rate=failures / len(values),
    )
    return requested, realized, transport, latency, hashlib.sha256(spec_json.encode()).hexdigest()


def _task_loss(released: ReleasedSpatialEvaluation) -> TaskLoss:
    predictions = np.asarray([row.values_q7 for row in released.predictions], dtype=np.int16)
    if predictions.shape != (64, 20) or released.task_tape.values_q7.shape != (64, 20):
        raise ValueError("task/prediction roster differs from frozen 64x20")
    score = score_signed_field_reconstruction(
        predictions.astype(np.float64) / 127.0, released.task_tape
    )
    return TaskLoss(
        squared_error_sum=float(score["squared_error_sum"]),
        denominator=int(score["mse_denominator"]),
        mse=float(score["mse"]),
    )


def _primitive_work(
    released: ReleasedSpatialEvaluation,
    candidate: DirectCandidateContract | None,
) -> PrimitiveOrMacWork:
    if candidate is None:
        return PrimitiveOrMacWork()
    p = candidate.component_count
    origins = sum(
        int(resource.decision.transmit)
        for result in released.results
        for resource in result.resources[1:]
    )
    accepted = 0
    sink_locals = 0
    for result in released.results:
        sink_input = project_step_end_sink_input(
            result,
            public_tree_sha256=released.predictions[result.step].tree_sha256,
            public_basis_sha256=released.predictions[result.step].decoder_sha256,
            expected_decoder_compute_units=4,
        )
        if sink_input.consumer_compute_realized and sink_input.local_sample_q7 is not None:
            sink_locals += 1
        accepted += len(sink_input.task_deliveries)
    merge_ops = sum(p * max(row.contributor_count - 1, 0) for row in released.predictions)
    decode_mac = sum(
        row.contributor_count * p * p + p**3 + 20 * p
        for row in released.predictions if row.issued
    )
    return PrimitiveOrMacWork(
        local_basis_projection_mac_ops=p * (origins + sink_locals),
        merge_component_add_ops=merge_ops,
        codec_encode_primitive_ops=(7 + p) * origins,
        codec_decode_primitive_ops=(7 + p) * accepted,
        sink_decoder_mac_ops=decode_mac,
    )


def evaluate_spatial_arm(
    contract: SpatialSketchContract,
    released: ReleasedSpatialEvaluation,
) -> SpatialArmResult:
    require_loaded_spatial_sketch_contract(contract)
    contract.require_tune_screen_authority()
    released = require_issued_spatial_evaluation(released)
    environment = released.environment_manifest
    if (
        released.contract_config_sha256 != contract.config_sha256
        or environment.get("config_sha256") != contract.config_sha256
        or environment.get("case_id") != released.case_id
        or environment.get("case_roster") != released.case_roster
    ):
        raise ValueError("released arm belongs to a different contract or environment")
    expected_cases = contract.fit_cases if released.case_roster == "fit" else contract.tune_cases
    if released.case_roster not in ("fit", "tune") or released.case_id not in {
        case.case_id for case in expected_cases
    }:
        raise ValueError("released arm is outside the frozen fit/tune roster")
    candidate = (
        None if released.candidate_name is None
        else contract.candidate(released.candidate_name)
    )
    requested, realized, transport, latency, spec_sha = _accounting(released)
    tree = released.tree_manifest
    decoder = released.decoder_manifest
    result = SpatialArmResult(
        case_id=released.case_id,
        case_roster=released.case_roster,
        arm=released.arm_name,
        candidate_name=released.candidate_name,
        static_reporters=released.static_reporters,
        contract_config_sha256=contract.config_sha256,
        environment_sha256=released.environment_sha256,
        episode_spec_sha256=spec_sha,
        action_trace_sha256=_action_trace_sha(released),
        tree_sha256=_sha(tree.get("tree_sha256"), "tree_sha256"),
        decoder_sha256=_sha(decoder.get("decoder_sha256"), "decoder_sha256"),
        prediction_availability=summarize_spatial_prediction_availability(
            released.predictions
        ),
        task=_task_loss(released),
        requested=requested,
        realized=realized,
        transport=transport,
        latency=latency,
        primitive_or_mac=_primitive_work(released, candidate),
        physical_feasible=True,
    )
    _ISSUED_ARM_RESULTS.add(result)
    return result


def select_static_reporters(
    contract: SpatialSketchContract,
    rows: tuple[SpatialArmResult, ...],
) -> tuple[int, ...]:
    contract.require_tune_screen_authority()
    _require_issued_rows(rows)
    expected = tuple(
        (reporters, case.case_id)
        for reporters in contract.direct_screen.static_candidate_reporters
        for case in contract.fit_cases
    )
    actual = tuple((row.static_reporters, row.case_id) for row in rows)
    if actual != expected or any(
        row.case_roster != "fit" or row.arm != STATIC_ARM
        or row.contract_config_sha256 != contract.config_sha256
        for row in rows
    ):
        raise ValueError("static fit rows differ from the exact five-by-two roster")
    for case in contract.fit_cases:
        matched = tuple(row for row in rows if row.case_id == case.case_id)
        if len({(row.environment_sha256, row.episode_spec_sha256) for row in matched}) != 1:
            raise ValueError("static fit candidates are not paired on one environment")
    means = []
    for reporters in contract.direct_screen.static_candidate_reporters:
        selected = tuple(row for row in rows if row.static_reporters == reporters)
        means.append(sum(row.task.squared_error_sum for row in selected) / sum(
            row.task.denominator for row in selected
        ))
    return contract.direct_screen.static_candidate_reporters[
        min(range(len(means)), key=lambda index: (means[index], index))
    ]


def evaluate_direct_tune_gate(
    contract: SpatialSketchContract,
    rows: tuple[SpatialArmResult, ...],
    *,
    selected_static_reporters: tuple[int, ...],
) -> DirectTuneGate:
    contract.require_tune_screen_authority()
    _require_issued_rows(rows)
    expected = tuple(
        (DIRECT_ARM, candidate.name, case.case_id)
        for candidate in contract.direct_candidates
        for case in contract.tune_cases
    ) + tuple(
        (arm, None, case.case_id)
        for arm in CONTROL_ORDER
        for case in contract.tune_cases
    )
    actual = tuple((row.arm, row.candidate_name, row.case_id) for row in rows)
    if actual != expected or any(
        row.case_roster != "tune" or row.contract_config_sha256 != contract.config_sha256
        for row in rows
    ):
        raise ValueError("tune rows differ from the exact candidate/control roster")
    static_rows = tuple(row for row in rows if row.arm == STATIC_ARM)
    if any(row.static_reporters != selected_static_reporters for row in static_rows):
        raise ValueError("tune static control differs from the fit-selected whole arm")
    for case in contract.tune_cases:
        paired = tuple(row for row in rows if row.case_id == case.case_id)
        if len({(row.environment_sha256, row.episode_spec_sha256, row.tree_sha256) for row in paired}) != 1:
            raise ValueError("tune arms are not paired on one exact environment")
    candidate_means = []
    for candidate in contract.direct_candidates:
        selected = tuple(row for row in rows if row.candidate_name == candidate.name)
        candidate_means.append(sum(row.task.squared_error_sum for row in selected) / sum(
            row.task.denominator for row in selected
        ))
    selected_index = min(
        range(len(candidate_means)), key=lambda index: (candidate_means[index], index)
    )
    candidate_name = contract.direct_candidates[selected_index].name
    selected_rows = tuple(row for row in rows if row.candidate_name == candidate_name)
    case_rows = []
    references = []
    for case in contract.tune_cases:
        candidate_row = next(row for row in selected_rows if row.case_id == case.case_id)
        controls = tuple(
            next(row for row in rows if row.case_id == case.case_id and row.arm == arm)
            for arm in CONTROL_ORDER
        )
        reference = min(
            enumerate(controls), key=lambda item: (item[1].task.mse, item[0])
        )[1]
        gain = (reference.task.mse - candidate_row.task.mse) / reference.task.mse
        case_rows.append(DirectTuneCase(
            case.case_id, reference.arm, reference.task.mse,
            candidate_row.task.mse, gain, gain >= 0.15,
        ))
        references.append(reference)
    aggregate_candidate = sum(row.task.squared_error_sum for row in selected_rows) / sum(
        row.task.denominator for row in selected_rows
    )
    aggregate_reference = sum(row.task.squared_error_sum for row in references) / sum(
        row.task.denominator for row in references
    )
    aggregate_gain = (aggregate_reference - aggregate_candidate) / aggregate_reference
    passing = sum(row.passed for row in case_rows)
    decision = (
        "PASS_DIRECT_SPATIAL_HEADROOM"
        if passing == 2 and aggregate_gain >= 0.15
        else "STOP_NO_DIRECT_SPATIAL_HEADROOM"
    )
    return DirectTuneGate(
        decision=decision,
        selected_candidate=candidate_name,
        selected_static_reporters=selected_static_reporters,
        cases=tuple(case_rows),
        passing_cases=passing,
        aggregate_candidate_mse=aggregate_candidate,
        aggregate_reference_mse=aggregate_reference,
        aggregate_relative_mse_gain=aggregate_gain,
        work_used_for_gate=False,
    )


__all__ = [
    "DIRECT_ARM", "STATIC_ARM", "DirectTuneCase", "DirectTuneGate",
    "PrimitiveOrMacWork", "SpatialArmResult", "evaluate_direct_tune_gate",
    "evaluate_spatial_arm", "select_static_reporters",
]
