"""Fixed integer geometry-kernel state update on one sealed scalar trace."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json
import weakref

from autorole.experiment.persistent_signed_kernel_filter_contract import (
    CONTROL_ORDER,
    KernelCandidate,
    KernelFilterContract,
    require_loaded_kernel_filter_contract,
)
from autorole.experiment.persistent_signed_kernel_filter_execution import (
    KernelTraceRelease,
    require_issued_kernel_trace,
)
from autorole.experiment.persistent_signed_kernel_filter_runtime import (
    build_public_kernel_world,
)
from autorole.experiment.persistent_signed_spatial_sketch_episode import (
    require_issued_spatial_evaluation,
)
from autorole.experiment.persistent_signed_spatial_sketch_prediction import (
    ScientificPredictionRegistry,
    SpatialStepEndPrediction,
)
from autorole.experiment.persistent_signed_spatial_sketch_step_end import (
    StepEndSinkInput,
    project_step_end_sink_input,
)
from autorole.sim.physical_world import PhysicalWorld


LEGAL_TRACE_ARM = "legal_local_delta_age_same_cut"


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


def _canonical_sha(document: dict[str, object]) -> tuple[str, str]:
    encoded = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return encoded, hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def signed_round_half_even(numerator: int, denominator: int) -> int:
    """Round one signed integer ratio to nearest, resolving ties to even."""

    if type(numerator) is not int or type(denominator) is not int or denominator < 1:
        raise ValueError("signed rounding requires integer numerator/positive denominator")
    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(numerator), denominator)
    doubled = 2 * remainder
    if doubled > denominator or (doubled == denominator and quotient % 2 == 1):
        quotient += 1
    return sign * quotient


@dataclass(frozen=True)
class KernelIntegerWork:
    accepted_observations: int
    target_weight_multiply_ops: int
    signed_round_ops: int
    state_add_ops: int
    q7_clip_ops: int
    padded_target_update_budget: int

    def __post_init__(self) -> None:
        if any(
            type(getattr(self, field)) is not int or getattr(self, field) < 0
            for field in self.__dataclass_fields__
        ):
            raise ValueError("kernel integer work must be non-negative integers")
        actual = self.accepted_observations * 20
        if (
            self.target_weight_multiply_ops != actual
            or self.signed_round_ops != actual
            or self.state_add_ops != actual
            or self.q7_clip_ops != actual
            or actual > self.padded_target_update_budget
        ):
            raise ValueError("kernel operation counts differ from the frozen formula")


@dataclass(frozen=True)
class KernelGeometry:
    candidate_name: str
    sigma_m: float
    fraction_bits: int
    coordinate_sha256: str
    weights_q: tuple[tuple[int, ...], ...]
    decoder_sha256: str

    def __post_init__(self) -> None:
        _sha(self.coordinate_sha256, "coordinate_sha256")
        _sha(self.decoder_sha256, "decoder_sha256")
        scale = 1 << self.fraction_bits
        if (
            not self.candidate_name
            or self.sigma_m <= 0.0
            or self.fraction_bits != 12
            or len(self.weights_q) != 20
            or any(len(row) != 20 for row in self.weights_q)
        ):
            raise ValueError("kernel geometry differs from frozen N20/Q12")
        for target, row in enumerate(self.weights_q):
            for source, weight in enumerate(row):
                if type(weight) is not int or not 0 <= weight <= scale:
                    raise ValueError("kernel weights must lie in [0,4096]")
                if target == source and weight != scale:
                    raise ValueError("kernel self weights must be exact Q12 one")
                if weight != self.weights_q[source][target]:
                    raise ValueError("public geometry kernel must be symmetric")

    def manifest(self) -> dict[str, object]:
        return {
            "schema": "autorole.signed-causal-kernel-geometry.v1",
            "candidate_name": self.candidate_name,
            "sigma_m": self.sigma_m,
            "fraction_bits": self.fraction_bits,
            "coordinate_sha256": self.coordinate_sha256,
            "decoder_sha256": self.decoder_sha256,
            "weight_rows": [list(row) for row in self.weights_q],
        }


def build_kernel_geometry(
    contract: KernelFilterContract,
    candidate: KernelCandidate,
    world: PhysicalWorld,
) -> KernelGeometry:
    require_loaded_kernel_filter_contract(contract)
    if not any(candidate is row for row in contract.candidates):
        raise ValueError("candidate must be one parser-issued frozen object")
    if world.spec.node_count != contract.protocol.node_count:
        raise ValueError("kernel world has a different node count")
    scale = candidate.scale
    rows: list[tuple[int, ...]] = []
    with localcontext() as context:
        context.prec = 50
        sigma2 = Decimal.from_float(candidate.sigma_m) ** 2
        for target in range(contract.protocol.node_count):
            weights = []
            for source in range(contract.protocol.node_count):
                if target == source:
                    weights.append(scale)
                    continue
                dx = float(world.positions_m[target, 0] - world.positions_m[source, 0])
                dy = float(world.positions_m[target, 1] - world.positions_m[source, 1])
                distance2 = Decimal.from_float(dx * dx + dy * dy)
                scaled = (-distance2 / (Decimal(2) * sigma2)).exp() * scale
                weights.append(int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN)))
            rows.append(tuple(weights))
    weights_q = tuple(rows)
    document = {
        "schema": "autorole.signed-causal-kernel-geometry.v1",
        "candidate_name": candidate.name,
        "sigma_m": candidate.sigma_m,
        "fraction_bits": candidate.weight_fraction_bits,
        "coordinate_sha256": world.coordinate_sha256,
        "weight_rows": [list(row) for row in weights_q],
    }
    _, digest = _canonical_sha(document)
    return KernelGeometry(
        candidate_name=candidate.name,
        sigma_m=candidate.sigma_m,
        fraction_bits=candidate.weight_fraction_bits,
        coordinate_sha256=world.coordinate_sha256,
        weights_q=weights_q,
        decoder_sha256=digest,
    )


class FixedKernelInnovationDecoder:
    """Trusted reviewed decoder; there is no caller-supplied callback."""

    __slots__ = ("geometry", "_values", "_observed_steps")

    def __init__(self, geometry: KernelGeometry) -> None:
        if not isinstance(geometry, KernelGeometry):
            raise TypeError("fixed decoder requires KernelGeometry")
        self.geometry = geometry
        self._values = [0] * 20
        self._observed_steps: list[int | None] = [None] * 20

    def decode(
        self, sink_input: StepEndSinkInput
    ) -> tuple[tuple[int, ...] | None, int, int, int]:
        """Return values, known sources, maximum age and current observations."""

        if not isinstance(sink_input, StepEndSinkInput):
            raise TypeError("fixed kernel decoder accepts only StepEndSinkInput")
        if sink_input.public_basis_sha256 != self.geometry.decoder_sha256:
            raise ValueError("sink input belongs to a different kernel geometry")
        if sink_input.local_reset:
            self._values[:] = [0] * 20
            self._observed_steps[:] = [None] * 20
        if not sink_input.consumer_compute_realized:
            return None, 0, 0, 0
        observations: list[tuple[int, int]] = []
        if sink_input.local_sample_q7 is not None:
            observations.append((0, sink_input.local_sample_q7))
        remotes = sorted(sink_input.task_deliveries, key=lambda row: row.source)
        if len({row.source for row in remotes}) != len(remotes):
            raise ValueError("kernel trace contains multiple current packets from one source")
        for delivery in remotes:
            if delivery.semantic_slot != delivery.source or len(delivery.payload) != 1:
                raise ValueError("kernel decoder requires scalar source-keyed payloads")
            byte = delivery.payload[0]
            observations.append((delivery.source, byte if byte < 128 else byte - 256))
        scale = 1 << self.geometry.fraction_bits
        for source, observation in observations:
            innovation = observation - self._values[source]
            for target in range(20):
                delta = signed_round_half_even(
                    self.geometry.weights_q[target][source] * innovation,
                    scale,
                )
                # The signed physical task and scientific prediction contract use
                # symmetric Q7 [-127, 127].  Multiple sequential innovations may
                # overshoot even though every observed sample is in range.
                self._values[target] = max(
                    -127, min(127, self._values[target] + delta)
                )
            self._observed_steps[source] = sink_input.step
        known = tuple(step for step in self._observed_steps if step is not None)
        if not known:
            return None, 0, 0, len(observations)
        return (
            tuple(self._values),
            len(known),
            max(sink_input.step - step for step in known),
            len(observations),
        )


@dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class KernelDecodedEvaluation:
    case_id: str
    case_roster: str
    trace_arm: str
    candidate_name: str
    contract_config_sha256: str
    environment_sha256: str
    tree_sha256: str
    geometry: KernelGeometry
    predictions: tuple[SpatialStepEndPrediction, ...]
    integer_work: KernelIntegerWork

    def __post_init__(self) -> None:
        if (
            not self.case_id
            or self.case_roster not in ("fit", "tune", "admission")
            or self.trace_arm not in CONTROL_ORDER
            or self.candidate_name != self.geometry.candidate_name
            or len(self.predictions) != 64
            or tuple(row.target_step for row in self.predictions) != tuple(range(64))
        ):
            raise ValueError("kernel decoded evaluation has an incomplete identity/roster")
        for name in ("contract_config_sha256", "environment_sha256", "tree_sha256"):
            _sha(getattr(self, name), name)


_ISSUED_DECODES: weakref.WeakSet[KernelDecodedEvaluation] = weakref.WeakSet()


def require_issued_kernel_decode(value: object) -> KernelDecodedEvaluation:
    if not isinstance(value, KernelDecodedEvaluation) or value not in _ISSUED_DECODES:
        raise TypeError("kernel scoring requires a fixed-decoder-issued capability")
    return value


def decode_kernel_release_for_arm(
    contract: KernelFilterContract,
    trace: KernelTraceRelease,
    candidate: KernelCandidate,
    *,
    expected_arm: str,
) -> KernelDecodedEvaluation:
    """Decode one authentic scalar trace without re-executing actor actions."""

    require_loaded_kernel_filter_contract(contract)
    contract.require_tune_authority()
    if expected_arm not in CONTROL_ORDER:
        raise ValueError("kernel decoding requires one predeclared scalar trace")
    trace = require_issued_kernel_trace(trace)
    released = require_issued_spatial_evaluation(trace.released)
    if (
        trace.case_id != released.case_id
        or trace.mode != released.arm_name
        or trace.contract_config_sha256 != contract.config_sha256
    ):
        raise ValueError("kernel trace capability differs from its sealed release")
    if not any(candidate is row for row in contract.candidates):
        raise ValueError("candidate must be one parser-issued frozen object")
    if (
        released.contract_config_sha256 != contract.config_sha256
        or released.arm_name != expected_arm
        or released.candidate_name is not None
    ):
        raise ValueError("kernel decoding requires the exact requested scalar trace")
    if expected_arm == "fit_grid_static_reporters_same_cut":
        if released.static_reporters not in contract.direct_screen.static_candidate_reporters:
            raise ValueError("static kernel trace differs from the frozen reporter grid")
    elif released.static_reporters is not None:
        raise ValueError("only the static kernel trace may carry reporter identities")
    cases = {
        row.case_id: row
        for row in contract.fit_cases + contract.tune_cases + contract.admission_cases
    }
    case = cases.get(released.case_id)
    if case is None:
        raise ValueError("released case is outside the frozen kernel roster")
    world, _, tree, roster = build_public_kernel_world(contract, case)
    environment = released.environment_manifest
    episode = environment.get("episode")
    tree_manifest = released.tree_manifest
    if (
        released.case_roster != roster
        or environment.get("case_id") != case.case_id
        or environment.get("case_roster") != roster
        or environment.get("config_sha256") != contract.config_sha256
        or not isinstance(episode, dict)
        or episode.get("coordinate_sha256") != world.coordinate_sha256
        or tree_manifest.get("tree_sha256") != tree.tree_sha256
    ):
        raise ValueError("kernel release differs from reconstructed public geometry")
    geometry = build_kernel_geometry(contract, candidate, world)
    decoder = FixedKernelInnovationDecoder(geometry)
    registry = ScientificPredictionRegistry(
        20,
        64,
        tree_sha256=tree.tree_sha256,
        decoder_sha256=geometry.decoder_sha256,
    )
    accepted = 0
    padded = 0
    if tuple(row.step for row in released.results) != tuple(range(64)):
        raise ValueError("kernel release must contain every consecutive step")
    for result in released.results:
        sink_input = project_step_end_sink_input(
            result,
            public_tree_sha256=tree.tree_sha256,
            public_basis_sha256=geometry.decoder_sha256,
            expected_decoder_compute_units=contract.protocol.sink_decoder_logical_compute_units,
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
    decoded = KernelDecodedEvaluation(
        case_id=released.case_id,
        case_roster=released.case_roster,
        trace_arm=expected_arm,
        candidate_name=candidate.name,
        contract_config_sha256=contract.config_sha256,
        environment_sha256=released.environment_sha256,
        tree_sha256=tree.tree_sha256,
        geometry=geometry,
        predictions=registry.complete(),
        integer_work=KernelIntegerWork(
            accepted_observations=accepted,
            target_weight_multiply_ops=actual,
            signed_round_ops=actual,
            state_add_ops=actual,
            q7_clip_ops=actual,
            padded_target_update_budget=padded,
        ),
    )
    _ISSUED_DECODES.add(decoded)
    return decoded


def decode_kernel_release(
    contract: KernelFilterContract,
    trace: KernelTraceRelease,
    candidate: KernelCandidate,
) -> KernelDecodedEvaluation:
    """Decode the closed experiment's authentic legal-local scalar trace."""

    return decode_kernel_release_for_arm(
        contract, trace, candidate, expected_arm=LEGAL_TRACE_ARM
    )


__all__ = [
    "LEGAL_TRACE_ARM", "FixedKernelInnovationDecoder", "KernelDecodedEvaluation",
    "KernelGeometry", "KernelIntegerWork", "build_kernel_geometry",
    "decode_kernel_release", "decode_kernel_release_for_arm",
    "require_issued_kernel_decode",
    "signed_round_half_even",
]
