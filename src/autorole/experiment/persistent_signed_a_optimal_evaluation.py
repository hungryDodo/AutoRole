"""Sealed scoring for the public A-optimal acquisition screen."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import weakref

import numpy as np

from autorole.experiment.persistent_signed_a_optimal_contract import (
    CANDIDATE_ARM,
    COMPLETE_CONTROL_ORDER,
    KERNEL_CONTROL_ARMS,
    SAME_TRACE_ARM,
    SAMPLE_HOLD_ARMS,
    PublicAOptimalKernelContract,
    require_loaded_a_optimal_contract,
)
from autorole.experiment.persistent_signed_a_optimal_execution import (
    AOptimalTraceRelease,
    require_issued_a_optimal_trace,
)
from autorole.experiment.persistent_signed_a_optimal_schedule import (
    AOptimalScheduleWork,
)
from autorole.experiment.persistent_signed_headroom_evaluation import (
    LatencyResult,
    RealizedWork,
    RequestedWork,
    TaskLoss,
    TransportWork,
)
from autorole.experiment.persistent_signed_kernel_filter_contract import (
    CONTROL_ORDER,
)
from autorole.experiment.persistent_signed_kernel_filter_decoder import (
    FixedKernelInnovationDecoder,
    KernelIntegerWork,
    build_kernel_geometry,
)
from autorole.experiment.persistent_signed_kernel_filter_evaluation import (
    KERNEL_ARM,
    KernelArmResult,
    KernelPrimitiveWork,
    KernelTraceBundle,
    require_issued_kernel_bundles,
    require_issued_kernel_rows,
)
from autorole.experiment.persistent_signed_kernel_filter_runtime import (
    build_public_kernel_world,
)
from autorole.experiment.persistent_signed_spatial_sketch_episode import (
    ReleasedSpatialEvaluation,
    require_issued_spatial_evaluation,
)
from autorole.experiment.persistent_signed_spatial_sketch_evaluation import (
    _accounting,
    _action_trace_sha,
)
from autorole.experiment.persistent_signed_spatial_sketch_prediction import (
    ScientificPredictionRegistry,
    SpatialPredictionAvailability,
    SpatialStepEndPrediction,
    summarize_spatial_prediction_availability,
)
from autorole.experiment.persistent_signed_spatial_sketch_step_end import (
    project_step_end_sink_input,
)
from autorole.sim.persistent_task_scoring import score_signed_field_reconstruction


_TRACE_TO_SAMPLE = dict(zip(CONTROL_ORDER, SAMPLE_HOLD_ARMS))
_TRACE_TO_KERNEL = dict(zip(CONTROL_ORDER, KERNEL_CONTROL_ARMS))


def _sha(value: object, name: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{name} must be one lowercase SHA-256")
    try:
        canonical = bytes.fromhex(value).hex()
    except ValueError as error:
        raise ValueError(f"{name} must be one lowercase SHA-256") from error
    if canonical != value:
        raise ValueError(f"{name} must be one lowercase SHA-256")
    return value


def _canonical_sha(value: object) -> str:
    canonical = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _task_loss(
    predictions: tuple[SpatialStepEndPrediction, ...],
    released: ReleasedSpatialEvaluation,
) -> TaskLoss:
    values = np.asarray([row.values_q7 for row in predictions], dtype=np.int16)
    if values.shape != (64, 20) or released.task_tape.values_q7.shape != (64, 20):
        raise ValueError("A-optimal score requires exact 64x20 task values")
    score = score_signed_field_reconstruction(
        values.astype(np.float64) / 127.0, released.task_tape
    )
    return TaskLoss(
        squared_error_sum=float(score["squared_error_sum"]),
        denominator=int(score["mse_denominator"]),
        mse=float(score["mse"]),
    )


def _trace_binding(
    action_sha: str,
    requested: RequestedWork,
    realized: RealizedWork,
    transport: TransportWork,
    latency: LatencyResult,
    availability: SpatialPredictionAvailability,
) -> str:
    return _canonical_sha(
        {
            "action_trace_sha256": action_sha,
            "requested": asdict(requested),
            "realized": asdict(realized),
            "transport": asdict(transport),
            "latency": asdict(latency),
            "prediction_availability": asdict(availability),
        }
    )


@dataclass(frozen=True, eq=False)
class AOptimalArmResult:
    case_id: str
    arm: str
    trace_arm: str
    static_reporters: tuple[int, ...] | None
    contract_config_sha256: str
    environment_sha256: str
    episode_spec_sha256: str
    action_trace_sha256: str
    trace_binding_sha256: str
    tree_sha256: str
    decoder_sha256: str
    schedule_sha256: str | None
    schedule_work: AOptimalScheduleWork | None
    prediction_availability: SpatialPredictionAvailability
    task: TaskLoss
    requested: RequestedWork
    realized: RealizedWork
    transport: TransportWork
    latency: LatencyResult
    primitive: KernelPrimitiveWork
    physical_feasible: bool

    def __post_init__(self) -> None:
        if not self.case_id or self.arm not in (
            CANDIDATE_ARM,
            SAME_TRACE_ARM,
            *COMPLETE_CONTROL_ORDER,
        ):
            raise ValueError("A-optimal row has an unknown case or arm")
        for name in (
            "contract_config_sha256",
            "environment_sha256",
            "episode_spec_sha256",
            "action_trace_sha256",
            "trace_binding_sha256",
            "tree_sha256",
            "decoder_sha256",
        ):
            _sha(getattr(self, name), name)
        candidate_trace = self.arm in (CANDIDATE_ARM, SAME_TRACE_ARM)
        if candidate_trace != (self.schedule_sha256 is not None):
            raise ValueError("only the public schedule rows carry schedule identity")
        if candidate_trace != (self.schedule_work is not None):
            raise ValueError("schedule work must accompany only candidate-trace rows")
        if self.schedule_sha256 is not None:
            _sha(self.schedule_sha256, "schedule_sha256")
        if (
            self.task.denominator != 64 * 20
            or self.prediction_availability.target_steps != 64
            or self.physical_feasible is not True
        ):
            raise ValueError("A-optimal row lacks full denominator/physical feasibility")
        json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_ISSUED_ROWS: weakref.WeakSet[AOptimalArmResult] = weakref.WeakSet()


def require_issued_a_optimal_rows(rows: tuple[AOptimalArmResult, ...]) -> None:
    if any(not isinstance(row, AOptimalArmResult) or row not in _ISSUED_ROWS for row in rows):
        raise TypeError("A-optimal gate accepts only scorer-issued rows")


@dataclass(frozen=True, eq=False)
class AOptimalTraceBundle:
    case_id: str
    sample_hold: AOptimalArmResult
    candidate: AOptimalArmResult

    def __post_init__(self) -> None:
        if (
            self.sample_hold.case_id != self.case_id
            or self.candidate.case_id != self.case_id
            or self.sample_hold.arm != SAME_TRACE_ARM
            or self.candidate.arm != CANDIDATE_ARM
            or self.sample_hold.trace_binding_sha256
            != self.candidate.trace_binding_sha256
            or self.sample_hold.schedule_sha256 != self.candidate.schedule_sha256
        ):
            raise ValueError("candidate bundle must share one exact A-optimal trace")


_ISSUED_BUNDLES: weakref.WeakSet[AOptimalTraceBundle] = weakref.WeakSet()


def require_issued_a_optimal_bundles(rows: tuple[AOptimalTraceBundle, ...]) -> None:
    if any(not isinstance(row, AOptimalTraceBundle) or row not in _ISSUED_BUNDLES for row in rows):
        raise TypeError("A-optimal gate accepts only issued candidate bundles")


def issue_control_rows(
    contract: PublicAOptimalKernelContract, bundle: KernelTraceBundle
) -> tuple[AOptimalArmResult, AOptimalArmResult]:
    require_loaded_a_optimal_contract(contract)
    contract.require_screen_authority()
    require_issued_kernel_bundles((bundle,))
    if len(bundle.candidates) != 1:
        raise ValueError("each complete control needs exactly one fixed-kernel row")
    source_rows = (bundle.control, bundle.candidates[0])
    require_issued_kernel_rows(source_rows)
    if bundle.trace_arm not in CONTROL_ORDER:
        raise ValueError("control bundle trace is outside the frozen control order")
    arms = (_TRACE_TO_SAMPLE[bundle.trace_arm], _TRACE_TO_KERNEL[bundle.trace_arm])
    results = []
    for source, arm in zip(source_rows, arms):
        if source.contract_config_sha256 != contract.config_sha256:
            raise ValueError("control row belongs to a different A-optimal contract")
        static_reporters = (
            bundle.control.static_reporters
            if bundle.trace_arm == "fit_grid_static_reporters_same_cut"
            else None
        )
        row = AOptimalArmResult(
            case_id=source.case_id,
            arm=arm,
            trace_arm=bundle.trace_arm,
            static_reporters=static_reporters,
            contract_config_sha256=source.contract_config_sha256,
            environment_sha256=source.environment_sha256,
            episode_spec_sha256=source.episode_spec_sha256,
            action_trace_sha256=source.action_trace_sha256,
            trace_binding_sha256=source.trace_binding_sha256,
            tree_sha256=source.tree_sha256,
            decoder_sha256=source.decoder_sha256,
            schedule_sha256=None,
            schedule_work=None,
            prediction_availability=source.prediction_availability,
            task=source.task,
            requested=source.requested,
            realized=source.realized,
            transport=source.transport,
            latency=source.latency,
            primitive=source.primitive,
            physical_feasible=source.physical_feasible,
        )
        _ISSUED_ROWS.add(row)
        results.append(row)
    return results[0], results[1]


def _validate_trace(
    contract: PublicAOptimalKernelContract, trace: AOptimalTraceRelease
) -> ReleasedSpatialEvaluation:
    require_loaded_a_optimal_contract(contract)
    contract.require_screen_authority()
    trace = require_issued_a_optimal_trace(trace)
    released = require_issued_spatial_evaluation(trace.released)
    cases = {row.case_id: row for row in contract.screen_cases}
    case = cases.get(trace.case_id)
    if (
        case is None
        or released.case_id != trace.case_id
        or released.case_roster != "tune"
        or released.arm_name != SAME_TRACE_ARM
        or released.candidate_name is not None
        or released.static_reporters is not None
        or released.contract_config_sha256 != contract.config_sha256
        or trace.contract_config_sha256 != contract.config_sha256
    ):
        raise ValueError("A-optimal trace belongs to another contract or roster")
    world, _graph, tree, roster = build_public_kernel_world(contract, case)
    episode = released.environment_manifest.get("episode")
    if (
        roster != "tune"
        or not isinstance(episode, dict)
        or episode.get("coordinate_sha256") != world.coordinate_sha256
        or released.tree_manifest.get("tree_sha256") != tree.tree_sha256
        or trace.schedule.coordinate_sha256 != world.coordinate_sha256
    ):
        raise ValueError("A-optimal release differs from reconstructed public geometry")
    return released


def _decode_candidate(
    contract: PublicAOptimalKernelContract,
    released: ReleasedSpatialEvaluation,
) -> tuple[tuple[SpatialStepEndPrediction, ...], KernelIntegerWork, str]:
    case = next(row for row in contract.screen_cases if row.case_id == released.case_id)
    world, _graph, tree, _roster = build_public_kernel_world(contract, case)
    geometry = build_kernel_geometry(contract, contract.candidates[0], world)
    decoder = FixedKernelInnovationDecoder(geometry)
    registry = ScientificPredictionRegistry(
        20, 64, tree_sha256=tree.tree_sha256, decoder_sha256=geometry.decoder_sha256
    )
    accepted = padded = 0
    if tuple(row.step for row in released.results) != tuple(range(64)):
        raise ValueError("A-optimal release must contain every consecutive step")
    for result in released.results:
        sink_input = project_step_end_sink_input(
            result,
            public_tree_sha256=tree.tree_sha256,
            public_basis_sha256=geometry.decoder_sha256,
            expected_decoder_compute_units=(
                contract.protocol.sink_decoder_logical_compute_units
            ),
        )
        values, contributors, maximum_age, observations = decoder.decode(sink_input)
        accepted += observations
        if sink_input.consumer_compute_realized:
            padded += contract.protocol.node_count**2
        registry.append(
            sink_input,
            decoded_values_q7=values,
            contributor_count=contributors,
            maximum_contribution_age=maximum_age,
            saturated_input=False,
        )
    actual = accepted * contract.protocol.node_count
    work = KernelIntegerWork(
        accepted_observations=accepted,
        target_weight_multiply_ops=actual,
        signed_round_ops=actual,
        state_add_ops=actual,
        q7_clip_ops=actual,
        padded_target_update_budget=padded,
    )
    return registry.complete(), work, geometry.decoder_sha256


def evaluate_a_optimal_trace(
    contract: PublicAOptimalKernelContract, trace: AOptimalTraceRelease
) -> AOptimalTraceBundle:
    released = _validate_trace(contract, trace)
    requested, realized, transport, latency, spec_sha = _accounting(released)
    action_sha = _action_trace_sha(released)
    sample_predictions = released.predictions
    decoded, integer, decoder_sha = _decode_candidate(contract, released)
    rows = []
    for arm, predictions, accepted, row_decoder in (
        (SAME_TRACE_ARM, sample_predictions, 0, released.decoder_manifest["decoder_sha256"]),
        (CANDIDATE_ARM, decoded, integer.accepted_observations, decoder_sha),
    ):
        availability = summarize_spatial_prediction_availability(predictions)
        padded = (
            sum(row.consumer_compute_realized for row in predictions) * 400
            if arm == SAME_TRACE_ARM
            else integer.padded_target_update_budget
        )
        row = AOptimalArmResult(
            case_id=released.case_id,
            arm=arm,
            trace_arm=SAME_TRACE_ARM,
            static_reporters=None,
            contract_config_sha256=contract.config_sha256,
            environment_sha256=released.environment_sha256,
            episode_spec_sha256=spec_sha,
            action_trace_sha256=action_sha,
            trace_binding_sha256=_trace_binding(
                action_sha, requested, realized, transport, latency, availability
            ),
            tree_sha256=_sha(released.tree_manifest["tree_sha256"], "tree_sha256"),
            decoder_sha256=_sha(row_decoder, "decoder_sha256"),
            schedule_sha256=trace.schedule.schedule_sha256,
            schedule_work=trace.schedule.work,
            prediction_availability=availability,
            task=_task_loss(predictions, released),
            requested=requested,
            realized=realized,
            transport=transport,
            latency=latency,
            primitive=KernelPrimitiveWork(
                accepted_observations=accepted,
                actual_target_updates=accepted * 20,
                padded_target_update_budget=padded,
                padding_target_updates=padded - accepted * 20,
                padding_checksum=_padding_checksum(padded - accepted * 20),
            ),
            physical_feasible=True,
        )
        _ISSUED_ROWS.add(row)
        rows.append(row)
    bundle = AOptimalTraceBundle(released.case_id, rows[0], rows[1])
    _ISSUED_BUNDLES.add(bundle)
    return bundle


def _padding_checksum(count: int) -> int:
    if type(count) is not int or count < 0:
        raise ValueError("padding count must be non-negative")
    value = 0xA170
    for index in range(count):
        value = ((value << 5) - value + index) & 0xFFFFFFFF
    return value


__all__ = [
    "AOptimalArmResult",
    "AOptimalTraceBundle",
    "evaluate_a_optimal_trace",
    "issue_control_rows",
    "require_issued_a_optimal_bundles",
    "require_issued_a_optimal_rows",
]
