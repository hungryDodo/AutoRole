"""Sealed scoring and the two-case causal kernel-filter tune gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import weakref

import numpy as np

from autorole.experiment.persistent_signed_headroom_evaluation import (
    LatencyResult,
    RealizedWork,
    RequestedWork,
    TaskLoss,
    TransportWork,
)
from autorole.experiment.persistent_signed_kernel_filter_contract import (
    CONTROL_ORDER,
    KernelCandidate,
    KernelFilterContract,
    require_loaded_kernel_filter_contract,
)
from autorole.experiment.persistent_signed_kernel_filter_decoder import (
    LEGAL_TRACE_ARM,
    KernelDecodedEvaluation,
    decode_kernel_release,
    decode_kernel_release_for_arm,
    require_issued_kernel_decode,
)
from autorole.experiment.persistent_signed_kernel_filter_execution import (
    KernelTraceRelease,
    require_issued_kernel_trace,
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
    SpatialPredictionAvailability,
    SpatialStepEndPrediction,
    summarize_spatial_prediction_availability,
)
from autorole.sim.persistent_task_scoring import score_signed_field_reconstruction


KERNEL_ARM = "causal_kernel_filter_same_trace"
STATIC_ARM = "fit_grid_static_reporters_same_cut"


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
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _task_loss(
    predictions: tuple[SpatialStepEndPrediction, ...], released: ReleasedSpatialEvaluation
) -> TaskLoss:
    values = np.asarray([row.values_q7 for row in predictions], dtype=np.int16)
    if values.shape != (64, 20) or released.task_tape.values_q7.shape != (64, 20):
        raise ValueError("kernel task and predictions must cover exact 64x20")
    score = score_signed_field_reconstruction(
        values.astype(np.float64) / 127.0, released.task_tape
    )
    return TaskLoss(
        squared_error_sum=float(score["squared_error_sum"]),
        denominator=int(score["mse_denominator"]),
        mse=float(score["mse"]),
    )


def _padding_checksum(count: int) -> int:
    if type(count) is not int or count < 0:
        raise ValueError("padding count must be non-negative")
    value = 0xA170
    for index in range(count):
        value = ((value << 5) - value + index) & 0xFFFFFFFF
    return value


@dataclass(frozen=True)
class KernelPrimitiveWork:
    accepted_observations: int
    actual_target_updates: int
    padded_target_update_budget: int
    padding_target_updates: int
    padding_checksum: int

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError("kernel primitive counts must be non-negative integers")
        if (
            self.actual_target_updates != self.accepted_observations * 20
            or self.padding_target_updates
            != self.padded_target_update_budget - self.actual_target_updates
            or self.padding_target_updates < 0
            or self.padding_checksum != _padding_checksum(self.padding_target_updates)
        ):
            raise ValueError("kernel primitive/padding ledger is inconsistent")


@dataclass(frozen=True, eq=False)
class KernelArmResult:
    case_id: str
    case_roster: str
    arm: str
    candidate_name: str | None
    static_reporters: tuple[int, ...] | None
    contract_config_sha256: str
    environment_sha256: str
    episode_spec_sha256: str
    action_trace_sha256: str
    trace_binding_sha256: str
    tree_sha256: str
    decoder_sha256: str
    prediction_availability: SpatialPredictionAvailability
    task: TaskLoss
    requested: RequestedWork
    realized: RealizedWork
    transport: TransportWork
    latency: LatencyResult
    primitive: KernelPrimitiveWork
    physical_feasible: bool

    def __post_init__(self) -> None:
        if not self.case_id or self.case_roster not in ("fit", "tune"):
            raise ValueError("kernel tune rows accept only fit/tune cases")
        for name in (
            "contract_config_sha256", "environment_sha256", "episode_spec_sha256",
            "action_trace_sha256", "trace_binding_sha256", "tree_sha256",
            "decoder_sha256",
        ):
            _sha(getattr(self, name), name)
        if self.arm == KERNEL_ARM:
            if not self.candidate_name or self.static_reporters is not None:
                raise ValueError("kernel row requires only candidate identity")
        elif self.arm == STATIC_ARM:
            if self.candidate_name is not None or self.static_reporters is None:
                raise ValueError("static control requires only reporter identities")
        elif self.arm in CONTROL_ORDER:
            if self.candidate_name is not None or self.static_reporters is not None:
                raise ValueError("non-static control cannot carry candidate metadata")
        else:
            raise ValueError("row is outside the frozen kernel/control roster")
        if (
            self.task.denominator != 64 * 20
            or self.prediction_availability.target_steps != 64
            or self.physical_feasible is not True
        ):
            raise ValueError("kernel row lacks full denominators or physical feasibility")
        json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_ISSUED_ROWS: weakref.WeakSet[KernelArmResult] = weakref.WeakSet()


@dataclass(frozen=True, eq=False)
class KernelTraceBundle:
    case_id: str
    control: KernelArmResult
    candidates: tuple[KernelArmResult, ...]
    trace_arm: str = LEGAL_TRACE_ARM

    def __post_init__(self) -> None:
        if (
            self.control.case_id != self.case_id
            or self.trace_arm not in CONTROL_ORDER
            or self.trace_arm == STATIC_ARM
            or self.control.arm != self.trace_arm
            or len(self.candidates) not in (1, 3)
            or len({row.candidate_name for row in self.candidates}) != len(self.candidates)
            or any(row.case_id != self.case_id or row.arm != KERNEL_ARM for row in self.candidates)
            or any(row.trace_binding_sha256 != self.control.trace_binding_sha256 for row in self.candidates)
        ):
            raise ValueError("kernel bundle must come from one exact scalar trace")


_ISSUED_BUNDLES: weakref.WeakSet[KernelTraceBundle] = weakref.WeakSet()


def require_issued_kernel_rows(rows: tuple[KernelArmResult, ...]) -> None:
    if any(not isinstance(row, KernelArmResult) or row not in _ISSUED_ROWS for row in rows):
        raise TypeError("kernel gate accepts only scorer-issued arm rows")


def require_issued_kernel_bundles(rows: tuple[KernelTraceBundle, ...]) -> None:
    if any(not isinstance(row, KernelTraceBundle) or row not in _ISSUED_BUNDLES for row in rows):
        raise TypeError("kernel selection accepts only one-release trace bundles")


def _primitive(
    *, accepted_observations: int, padded_target_update_budget: int
) -> KernelPrimitiveWork:
    actual = accepted_observations * 20
    padding = padded_target_update_budget - actual
    return KernelPrimitiveWork(
        accepted_observations=accepted_observations,
        actual_target_updates=actual,
        padded_target_update_budget=padded_target_update_budget,
        padding_target_updates=padding,
        padding_checksum=_padding_checksum(padding),
    )


def _trace_binding(
    *, action_sha: str, requested: RequestedWork, realized: RealizedWork,
    transport: TransportWork, latency: LatencyResult,
    availability: SpatialPredictionAvailability,
) -> str:
    return _canonical_sha({
        "action_trace_sha256": action_sha,
        "requested": asdict(requested),
        "realized": asdict(realized),
        "transport": asdict(transport),
        "latency": asdict(latency),
        "prediction_availability": asdict(availability),
    })


def _validate_release(
    contract: KernelFilterContract, trace: KernelTraceRelease
) -> ReleasedSpatialEvaluation:
    require_loaded_kernel_filter_contract(contract)
    contract.require_tune_authority()
    trace = require_issued_kernel_trace(trace)
    released = require_issued_spatial_evaluation(trace.released)
    environment = released.environment_manifest
    cases = contract.fit_cases if released.case_roster == "fit" else contract.tune_cases
    if (
        released.case_roster not in ("fit", "tune")
        or released.case_id not in {row.case_id for row in cases}
        or released.contract_config_sha256 != contract.config_sha256
        or environment.get("config_sha256") != contract.config_sha256
        or environment.get("case_id") != released.case_id
        or environment.get("case_roster") != released.case_roster
        or released.candidate_name is not None
        or trace.case_id != released.case_id
        or trace.mode != released.arm_name
        or trace.contract_config_sha256 != contract.config_sha256
    ):
        raise ValueError("released scalar trace belongs to a different contract/roster")
    return released


def evaluate_control_release(
    contract: KernelFilterContract, trace: KernelTraceRelease
) -> KernelArmResult:
    released = _validate_release(contract, trace)
    if released.arm_name not in CONTROL_ORDER:
        raise ValueError("control scorer received a non-control release")
    if released.arm_name == STATIC_ARM:
        if released.static_reporters not in contract.direct_screen.static_candidate_reporters:
            raise ValueError("static release reporter set differs from the frozen grid")
    elif released.static_reporters is not None:
        raise ValueError("only static releases may carry reporter metadata")
    requested, realized, transport, latency, spec_sha = _accounting(released)
    availability = summarize_spatial_prediction_availability(released.predictions)
    action_sha = _action_trace_sha(released)
    padded = sum(row.consumer_compute_realized for row in released.predictions) * 400
    tree_sha = _sha(released.tree_manifest.get("tree_sha256"), "tree_sha256")
    decoder_sha = _sha(
        released.decoder_manifest.get("decoder_sha256"), "decoder_sha256"
    )
    row = KernelArmResult(
        case_id=released.case_id,
        case_roster=released.case_roster,
        arm=released.arm_name,
        candidate_name=None,
        static_reporters=released.static_reporters,
        contract_config_sha256=contract.config_sha256,
        environment_sha256=released.environment_sha256,
        episode_spec_sha256=spec_sha,
        action_trace_sha256=action_sha,
        trace_binding_sha256=_trace_binding(
            action_sha=action_sha,
            requested=requested,
            realized=realized,
            transport=transport,
            latency=latency,
            availability=availability,
        ),
        tree_sha256=tree_sha,
        decoder_sha256=decoder_sha,
        prediction_availability=availability,
        task=_task_loss(released.predictions, released),
        requested=requested,
        realized=realized,
        transport=transport,
        latency=latency,
        primitive=_primitive(
            accepted_observations=0, padded_target_update_budget=padded
        ),
        physical_feasible=True,
    )
    _ISSUED_ROWS.add(row)
    return row


def _evaluate_decode(
    contract: KernelFilterContract,
    trace: KernelTraceRelease,
    decoded: KernelDecodedEvaluation,
) -> KernelArmResult:
    released = _validate_release(contract, trace)
    decoded = require_issued_kernel_decode(decoded)
    if (
        decoded.case_id != released.case_id
        or decoded.case_roster != released.case_roster
        or decoded.trace_arm != released.arm_name
        or decoded.contract_config_sha256 != contract.config_sha256
        or decoded.environment_sha256 != released.environment_sha256
    ):
        raise ValueError("decoded candidate differs from its sealed legal release")
    requested, realized, transport, latency, spec_sha = _accounting(released)
    availability = summarize_spatial_prediction_availability(decoded.predictions)
    control_availability = summarize_spatial_prediction_availability(released.predictions)
    if availability != control_availability:
        raise ValueError("kernel and sample-hold availability must be exactly identical")
    action_sha = _action_trace_sha(released)
    integer = decoded.integer_work
    row = KernelArmResult(
        case_id=released.case_id,
        case_roster=released.case_roster,
        arm=KERNEL_ARM,
        candidate_name=decoded.candidate_name,
        static_reporters=None,
        contract_config_sha256=contract.config_sha256,
        environment_sha256=released.environment_sha256,
        episode_spec_sha256=spec_sha,
        action_trace_sha256=action_sha,
        trace_binding_sha256=_trace_binding(
            action_sha=action_sha,
            requested=requested,
            realized=realized,
            transport=transport,
            latency=latency,
            availability=availability,
        ),
        tree_sha256=decoded.tree_sha256,
        decoder_sha256=decoded.geometry.decoder_sha256,
        prediction_availability=availability,
        task=_task_loss(decoded.predictions, released),
        requested=requested,
        realized=realized,
        transport=transport,
        latency=latency,
        primitive=_primitive(
            accepted_observations=integer.accepted_observations,
            padded_target_update_budget=integer.padded_target_update_budget,
        ),
        physical_feasible=True,
    )
    _ISSUED_ROWS.add(row)
    return row


def evaluate_legal_trace_bundle(
    contract: KernelFilterContract,
    trace: KernelTraceRelease,
    *,
    candidates: tuple[KernelCandidate, ...] | None = None,
) -> KernelTraceBundle:
    return evaluate_kernel_trace_bundle(
        contract,
        trace,
        expected_trace_arm=LEGAL_TRACE_ARM,
        candidates=candidates,
    )


def evaluate_kernel_trace_bundle(
    contract: KernelFilterContract,
    trace: KernelTraceRelease,
    *,
    expected_trace_arm: str,
    candidates: tuple[KernelCandidate, ...] | None = None,
) -> KernelTraceBundle:
    released = _validate_release(contract, trace)
    if (
        expected_trace_arm not in CONTROL_ORDER
        or expected_trace_arm == STATIC_ARM
        or released.arm_name != expected_trace_arm
    ):
        raise ValueError("kernel bundle requires the frozen requested trace")
    control = evaluate_control_release(contract, trace)
    selected = contract.candidates if candidates is None else tuple(candidates)
    if not selected or any(
        not any(candidate is row for row in contract.candidates)
        for candidate in selected
    ) or len(set(selected)) != len(selected):
        raise ValueError("kernel bundle candidates must be unique parser-issued objects")
    candidate_rows = tuple(
        _evaluate_decode(
            contract,
            trace,
            (
                decode_kernel_release(contract, trace, candidate)
                if expected_trace_arm == LEGAL_TRACE_ARM
                else decode_kernel_release_for_arm(
                    contract,
                    trace,
                    candidate,
                    expected_arm=expected_trace_arm,
                )
            ),
        )
        for candidate in selected
    )
    bundle = KernelTraceBundle(
        released.case_id, control, candidate_rows, expected_trace_arm
    )
    _ISSUED_BUNDLES.add(bundle)
    return bundle


def select_static_reporters(
    contract: KernelFilterContract, rows: tuple[KernelArmResult, ...]
) -> tuple[int, ...]:
    contract.require_tune_authority()
    require_issued_kernel_rows(rows)
    expected = tuple(
        (reporters, case.case_id)
        for reporters in contract.direct_screen.static_candidate_reporters
        for case in contract.fit_cases
    )
    if tuple((row.static_reporters, row.case_id) for row in rows) != expected:
        raise ValueError("static fit rows differ from exact five-by-two roster")
    if any(
        row.case_roster != "fit"
        or row.arm != STATIC_ARM
        or row.contract_config_sha256 != contract.config_sha256
        for row in rows
    ):
        raise ValueError("static fit rows belong to another contract or roster")
    for case in contract.fit_cases:
        paired = tuple(row for row in rows if row.case_id == case.case_id)
        if len({(row.environment_sha256, row.episode_spec_sha256, row.tree_sha256) for row in paired}) != 1:
            raise ValueError("static fit rows are not environment-paired")
    means = []
    for reporters in contract.direct_screen.static_candidate_reporters:
        chosen = tuple(row for row in rows if row.static_reporters == reporters)
        means.append(sum(row.task.squared_error_sum for row in chosen) / sum(row.task.denominator for row in chosen))
    return contract.direct_screen.static_candidate_reporters[
        min(range(len(means)), key=lambda index: (means[index], index))
    ]


def select_kernel_candidate(
    contract: KernelFilterContract, bundles: tuple[KernelTraceBundle, ...]
) -> KernelCandidate:
    contract.require_tune_authority()
    require_issued_kernel_bundles(bundles)
    if tuple(row.case_id for row in bundles) != tuple(case.case_id for case in contract.fit_cases):
        raise ValueError("kernel fit bundles differ from the exact two-case roster")
    if any(
        bundle.control.case_roster != "fit"
        or bundle.control.contract_config_sha256 != contract.config_sha256
        or tuple(row.candidate_name for row in bundle.candidates)
        != tuple(candidate.name for candidate in contract.candidates)
        for bundle in bundles
    ):
        raise ValueError("kernel fit bundles belong to another contract/candidate order")
    means = []
    for index, candidate in enumerate(contract.candidates):
        selected = tuple(bundle.candidates[index] for bundle in bundles)
        if any(row.candidate_name != candidate.name for row in selected):
            raise ValueError("kernel fit candidate order differs")
        means.append(sum(row.task.squared_error_sum for row in selected) / sum(row.task.denominator for row in selected))
    return contract.candidates[min(range(len(means)), key=lambda index: (means[index], index))]


__all__ = [
    "KERNEL_ARM", "KernelArmResult", "KernelPrimitiveWork", "KernelTraceBundle",
    "evaluate_control_release", "evaluate_kernel_trace_bundle",
    "evaluate_legal_trace_bundle",
    "require_issued_kernel_bundles", "require_issued_kernel_rows",
    "select_kernel_candidate", "select_static_reporters",
]
