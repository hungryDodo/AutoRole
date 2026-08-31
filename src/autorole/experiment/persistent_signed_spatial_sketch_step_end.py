"""Causal step-end sink projection for the signed spatial-sketch successor.

This module is intentionally only an *engineering* timing and provenance seam.
It cannot issue scientific evidence: the generic decoder hook is trusted Python,
not a sandbox.  A later scored runner must bind a fixed reviewed decoder and an
evaluator-issued result capability instead of accepting this registry directly.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Callable

from autorole.sim.causal_physical_episode_types import CausalEpisodeStepResult


SINK_NODE = 0
STEP_DURATION_US = 100_000
TRANSPORT_WINDOW_US = 95_000
DECODE_MARGIN_US = 5_000
STEP_END_ISSUE_CUT = "sealed_transport_by_95ms_then_5ms_sink_decode"
STEP_END_UNAVAILABLE_HOLD = "node0_realized_compute_unavailable_external_hold"

if TRANSPORT_WINDOW_US + DECODE_MARGIN_US != STEP_DURATION_US:
    raise RuntimeError("transport and decode windows must exactly fill one step")


def _non_negative_integer(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _sha256(value: object, name: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA-256")
    try:
        canonical = bytes.fromhex(value).hex()
    except ValueError as error:
        raise ValueError(
            f"{name} must be a lowercase hexadecimal SHA-256"
        ) from error
    if canonical != value:
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA-256")
    return value


def _q7_tuple(values: object, *, node_count: int) -> tuple[int, ...]:
    if type(values) is not tuple or len(values) != node_count:
        raise ValueError("decoder output must be one immutable Q7 value per node")
    if any(type(value) is not int or not -128 <= value <= 127 for value in values):
        raise ValueError("decoder output must contain only signed Q7 integers")
    return values


@dataclass(frozen=True)
class StepEndTaskDelivery:
    """One current-step task payload physically received by node 0 by 95 ms."""

    packet_step: int
    semantic_slot: int
    source: int
    payload: bytes
    received_at_us: int

    def __post_init__(self) -> None:
        for name in ("packet_step", "semantic_slot", "source", "received_at_us"):
            _non_negative_integer(getattr(self, name), name)
        if self.source == SINK_NODE:
            raise ValueError("a sink delivery must cross node identities")
        if type(self.payload) is not bytes or not self.payload:
            raise ValueError("task payload must be nonempty immutable bytes")


@dataclass(frozen=True)
class StepEndSinkInput:
    """The complete information allowed at the node-0 step-end decoder cut."""

    step: int
    local_sample_q7: int | None
    task_deliveries: tuple[StepEndTaskDelivery, ...]
    consumer_compute_realized: bool
    local_reset: bool
    public_tree_sha256: str
    public_basis_sha256: str

    def __post_init__(self) -> None:
        _non_negative_integer(self.step, "step")
        if self.local_sample_q7 is not None and (
            type(self.local_sample_q7) is not int
            or not -128 <= self.local_sample_q7 <= 127
        ):
            raise ValueError("local_sample_q7 must be a signed Q7 integer or None")
        if type(self.consumer_compute_realized) is not bool:
            raise ValueError("consumer_compute_realized must be boolean")
        if type(self.local_reset) is not bool:
            raise ValueError("local_reset must be boolean")
        _sha256(self.public_tree_sha256, "public_tree_sha256")
        _sha256(self.public_basis_sha256, "public_basis_sha256")
        deliveries = tuple(self.task_deliveries)
        if any(not isinstance(row, StepEndTaskDelivery) for row in deliveries):
            raise TypeError("task_deliveries must contain StepEndTaskDelivery rows")
        keys = tuple((row.packet_step, row.semantic_slot, row.source) for row in deliveries)
        if len(keys) != len(set(keys)):
            raise ValueError("task deliveries contain duplicate semantic packet keys")
        expected = tuple(sorted(
            deliveries,
            key=lambda row: (row.received_at_us, row.source, row.semantic_slot),
        ))
        if deliveries != expected:
            raise ValueError("task deliveries must use canonical receipt order")
        if any(
            row.packet_step != self.step
            or not self.step_start_us <= row.received_at_us <= self.transport_deadline_us
            for row in deliveries
        ):
            raise ValueError("task delivery is outside the current 95 ms transport cut")
        object.__setattr__(self, "task_deliveries", deliveries)

    @property
    def step_start_us(self) -> int:
        return self.step * STEP_DURATION_US

    @property
    def transport_deadline_us(self) -> int:
        return self.step_start_us + TRANSPORT_WINDOW_US

    @property
    def prediction_time_us(self) -> int:
        return self.step_start_us + STEP_DURATION_US


@dataclass(frozen=True)
class StepEndPrediction:
    """One admission-ineligible engineering step-end prediction."""

    target_step: int
    consumer_node: int
    consumer_compute_realized: bool
    issued: bool
    issued_cut: str | None
    hold_reason: str | None
    application_age_steps: int
    decoder_reset: bool
    transport_deadline_us: int
    prediction_time_us: int
    public_tree_sha256: str
    public_basis_sha256: str
    values_q7: tuple[int, ...]
    scientific_evidence: bool = False
    admission_eligible: bool = False

    def __post_init__(self) -> None:
        _non_negative_integer(self.target_step, "target_step")
        _non_negative_integer(self.application_age_steps, "application_age_steps")
        _non_negative_integer(self.transport_deadline_us, "transport_deadline_us")
        _non_negative_integer(self.prediction_time_us, "prediction_time_us")
        if self.consumer_node != SINK_NODE:
            raise ValueError("the step-end consumer is fixed to node 0")
        for name in ("consumer_compute_realized", "issued", "decoder_reset"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.scientific_evidence or self.admission_eligible:
            raise ValueError("the generic step-end seam cannot issue scientific evidence")
        if self.consumer_compute_realized != self.issued:
            raise ValueError("an issue requires realized node-0 decoder compute")
        if self.issued:
            if (
                self.issued_cut != STEP_END_ISSUE_CUT
                or self.hold_reason is not None
                or self.application_age_steps != 0
            ):
                raise ValueError("an issued prediction must use the exact step-end cut")
        elif (
            self.issued_cut is not None
            or self.hold_reason != STEP_END_UNAVAILABLE_HOLD
            or self.application_age_steps < 1
        ):
            raise ValueError("an unavailable sink must externally hold prior output")
        expected_transport = self.target_step * STEP_DURATION_US + TRANSPORT_WINDOW_US
        expected_prediction = (self.target_step + 1) * STEP_DURATION_US
        if (
            self.transport_deadline_us != expected_transport
            or self.prediction_time_us != expected_prediction
            or self.prediction_time_us - self.transport_deadline_us
            != DECODE_MARGIN_US
        ):
            raise ValueError("prediction does not preserve the 95 ms + 5 ms clock")
        _sha256(self.public_tree_sha256, "public_tree_sha256")
        _sha256(self.public_basis_sha256, "public_basis_sha256")
        values = tuple(self.values_q7)
        if not values or any(
            type(value) is not int or not -128 <= value <= 127 for value in values
        ):
            raise ValueError("values_q7 must contain signed Q7 integers")
        object.__setattr__(self, "values_q7", values)


StepEndDecoderFold = Callable[
    [tuple[int, ...], StepEndSinkInput], tuple[int, ...]
]


def _validate_decoder_fold(fold: StepEndDecoderFold) -> None:
    """Keep the separately reviewed codec at the narrow DTO boundary."""

    if not inspect.isfunction(fold):
        raise TypeError("decoder fold must be a plain function")
    if fold.__closure__:
        raise ValueError("decoder fold closures are forbidden")
    if len(inspect.signature(fold).parameters) != 2:
        raise ValueError("decoder fold accepts only prior values and StepEndSinkInput")


def _consumer_compute_realized(
    result: CausalEpisodeStepResult, *, expected_decoder_compute_units: int
) -> bool:
    _non_negative_integer(
        expected_decoder_compute_units, "expected_decoder_compute_units"
    )
    if expected_decoder_compute_units == 0:
        raise ValueError("expected decoder compute must be positive")
    resource = result.resources[SINK_NODE]
    requested = resource.accounting.requested.compute_units
    realized = resource.accounting.realized.compute_units
    return bool(
        resource.intent.compute_tier == "rich"
        and resource.fault_state.node_available
        and resource.fault_state.compute_available
        and requested == expected_decoder_compute_units
        and realized == expected_decoder_compute_units
    )


def _paid_local_sample(result: CausalEpisodeStepResult) -> int | None:
    resource = result.resources[SINK_NODE]
    observation = resource.post_sense
    requested = resource.accounting.requested.sensing_ops
    realized = resource.accounting.realized.sensing_ops
    paid_and_realized = bool(
        resource.intent.sense
        and observation.sample_requested
        and resource.fault_state.node_available
        and resource.fault_state.sensor_available
        and requested == 1
        and realized == 1
        and observation.current_sample_q7 is not None
    )
    return observation.current_sample_q7 if paid_and_realized else None


def project_step_end_sink_input(
    result: CausalEpisodeStepResult,
    *,
    public_tree_sha256: str,
    public_basis_sha256: str,
    expected_decoder_compute_units: int,
) -> StepEndSinkInput:
    """Project only paid node-0 facts and current delivered task payloads.

    ``CausalEpisodeStepResult`` is evaluator-only and is released by the shared
    episode only after all actor decisions have committed.  Deliveries after
    95 ms remain physical evidence but are deliberately absent from this input.
    """

    if not isinstance(result, CausalEpisodeStepResult):
        raise TypeError("step-end projection requires one sealed episode result")
    _sha256(public_tree_sha256, "public_tree_sha256")
    _sha256(public_basis_sha256, "public_basis_sha256")
    pre = result.pre_sense[SINK_NODE].observation
    post = result.post_sense[SINK_NODE].observation
    if pre.local_reset != post.local_reset:
        raise ValueError("node-0 local reset differs across the sealed step")
    start_us = result.step * STEP_DURATION_US
    transport_deadline_us = start_us + TRANSPORT_WINDOW_US
    step_end_us = start_us + STEP_DURATION_US
    deliveries: list[StepEndTaskDelivery] = []
    for delivered in result.batch.deliveries:
        if delivered.receiver != SINK_NODE:
            continue
        key = delivered.key
        if key.dst != SINK_NODE:
            raise ValueError("node-0 delivery key has a different destination")
        if key.packet_class != "task":
            continue
        if key.step != result.step:
            raise ValueError("node-0 task delivery is not from the current batch step")
        if not start_us <= delivered.received_at_us <= step_end_us:
            raise ValueError("node-0 task delivery is outside its physical step")
        if delivered.received_at_us > transport_deadline_us:
            continue
        _validate_paid_delivery_join(result, delivered)
        deliveries.append(StepEndTaskDelivery(
            packet_step=key.step,
            semantic_slot=key.semantic_slot,
            source=key.src,
            payload=bytes(delivered.payload),
            received_at_us=delivered.received_at_us,
        ))
    deliveries.sort(
        key=lambda row: (row.received_at_us, row.source, row.semantic_slot)
    )
    return StepEndSinkInput(
        step=result.step,
        local_sample_q7=_paid_local_sample(result),
        task_deliveries=tuple(deliveries),
        consumer_compute_realized=_consumer_compute_realized(
            result,
            expected_decoder_compute_units=expected_decoder_compute_units,
        ),
        local_reset=pre.local_reset,
        public_tree_sha256=public_tree_sha256,
        public_basis_sha256=public_basis_sha256,
    )


def _validate_paid_delivery_join(result, delivered) -> None:
    """Reject delivery bytes not joined to one paid route and its ledgers."""

    key = delivered.key
    routes = tuple(route for route in result.batch.routes if route.key == key)
    if len(routes) != 1:
        raise ValueError("task delivery lacks one matching routed packet result")
    route = routes[0]
    if (
        not route.receiver_delivered
        or route.status not in ("delivered", "delivered_unconfirmed")
        or route.receiver_delivery_time_us != delivered.received_at_us
        or route.payload_bytes != len(delivered.payload)
        or not route.path
        or route.path[0] != key.src
        or route.path[-1] != SINK_NODE
    ):
        raise ValueError("task delivery differs from its successful routed result")
    reservation = result.reservations[key.src]
    decision = reservation.decision
    if (
        decision.payload != delivered.payload
        or decision.destination != SINK_NODE
        or decision.semantic_slot != key.semantic_slot
        or decision.packet_class != "task"
        or reservation.reserved_work.origin_payload_bytes != len(delivered.payload)
    ):
        raise ValueError("task delivery differs from its paid source reservation")
    source = result.node_ledgers[key.src]
    sink = result.node_ledgers[SINK_NODE]
    if (
        source.realized_resource.origin_payload_bytes != len(delivered.payload)
        or source.realized_logical.origin_payload_bytes != len(delivered.payload)
        or source.transport.originated_task_payload_byte_hops < len(delivered.payload)
        or source.transport.tx_frame_bytes <= 0
        or source.transport.tx_airtime_us <= 0
        or sink.transport.rx_frame_bytes <= 0
        or sink.transport.rx_airtime_us <= 0
    ):
        raise ValueError("task delivery is not joined to positive source/sink work")


class EngineeringStepEndPredictionRegistry:
    """Append-only trusted-code fold; structurally admission-ineligible."""

    __slots__ = (
        "node_count", "public_tree_sha256", "public_basis_sha256",
        "expected_decoder_compute_units", "_fold", "_decoder_values", "_rows",
    )

    def __init__(
        self,
        node_count: int,
        *,
        public_tree_sha256: str,
        public_basis_sha256: str,
        decoder_fold: StepEndDecoderFold,
        expected_decoder_compute_units: int,
    ) -> None:
        if type(node_count) is not int or node_count < 1:
            raise ValueError("node_count must be positive")
        self.node_count = node_count
        self.public_tree_sha256 = _sha256(
            public_tree_sha256, "public_tree_sha256"
        )
        self.public_basis_sha256 = _sha256(
            public_basis_sha256, "public_basis_sha256"
        )
        _non_negative_integer(
            expected_decoder_compute_units, "expected_decoder_compute_units"
        )
        if expected_decoder_compute_units == 0:
            raise ValueError("expected decoder compute must be positive")
        self.expected_decoder_compute_units = expected_decoder_compute_units
        _validate_decoder_fold(decoder_fold)
        self._fold = decoder_fold
        self._decoder_values = (0,) * node_count
        self._rows: list[StepEndPrediction] = []

    @property
    def rows(self) -> tuple[StepEndPrediction, ...]:
        return tuple(self._rows)

    def append(self, result: CausalEpisodeStepResult) -> StepEndPrediction:
        """Project and fold the unique next sealed step transactionally."""

        if not isinstance(result, CausalEpisodeStepResult):
            raise TypeError("registry accepts only a sealed episode step result")
        step = len(self._rows)
        if result.step != step:
            raise ValueError("sealed step-end results must start at zero and be consecutive")
        sink_input = project_step_end_sink_input(
            result,
            public_tree_sha256=self.public_tree_sha256,
            public_basis_sha256=self.public_basis_sha256,
            expected_decoder_compute_units=self.expected_decoder_compute_units,
        )
        if any(row.source >= self.node_count for row in sink_input.task_deliveries):
            raise ValueError("task delivery source is outside the decoder node roster")
        decoder_prior = (
            (0,) * self.node_count
            if sink_input.local_reset
            else self._decoder_values
        )
        previous = self._rows[-1] if self._rows else None
        if sink_input.consumer_compute_realized:
            decoded = _q7_tuple(
                self._fold(decoder_prior, sink_input), node_count=self.node_count
            )
            values = decoded
            age = 0
            issued_cut = STEP_END_ISSUE_CUT
            hold_reason = None
        else:
            decoded = decoder_prior
            values = previous.values_q7 if previous is not None else (0,) * self.node_count
            age = previous.application_age_steps + 1 if previous is not None else 1
            issued_cut = None
            hold_reason = STEP_END_UNAVAILABLE_HOLD
        row = StepEndPrediction(
            target_step=step,
            consumer_node=SINK_NODE,
            consumer_compute_realized=sink_input.consumer_compute_realized,
            issued=sink_input.consumer_compute_realized,
            issued_cut=issued_cut,
            hold_reason=hold_reason,
            application_age_steps=age,
            decoder_reset=sink_input.local_reset,
            transport_deadline_us=sink_input.transport_deadline_us,
            prediction_time_us=sink_input.prediction_time_us,
            public_tree_sha256=self.public_tree_sha256,
            public_basis_sha256=self.public_basis_sha256,
            values_q7=values,
        )
        self._decoder_values = decoded
        self._rows.append(row)
        return row

    def complete(self, *, expected_steps: int) -> tuple[StepEndPrediction, ...]:
        if type(expected_steps) is not int or expected_steps < 1:
            raise ValueError("expected_steps must be positive")
        if len(self._rows) != expected_steps:
            raise RuntimeError("step-end prediction registry is incomplete")
        return tuple(self._rows)


# Compatibility name for the engineering-only slice.  Scientific execution is
# required to use a future fixed-decoder/evaluator capability, never this alias.
StepEndPredictionRegistry = EngineeringStepEndPredictionRegistry


__all__ = [
    "DECODE_MARGIN_US",
    "STEP_DURATION_US",
    "STEP_END_ISSUE_CUT",
    "STEP_END_UNAVAILABLE_HOLD",
    "SINK_NODE",
    "TRANSPORT_WINDOW_US",
    "StepEndDecoderFold",
    "StepEndPrediction",
    "EngineeringStepEndPredictionRegistry",
    "StepEndPredictionRegistry",
    "StepEndSinkInput",
    "StepEndTaskDelivery",
    "project_step_end_sink_input",
]
