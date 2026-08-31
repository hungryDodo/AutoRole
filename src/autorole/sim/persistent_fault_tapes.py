"""Immutable node and link fault tapes for shared physical worlds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from autorole.sim.episode_types import FaultState as EpisodeFaultState
from autorole.sim.persistent_link_tapes import (
    PersistentLinkAvailabilitySpec,
    PersistentLinkAvailabilityTape,
    directed_link_availability_at,
    generate_persistent_link_availability_tape,
    link_available_at,
    link_index,
    validate_link_tape_graph,
)
from autorole.sim.persistent_physical_tasks import (
    _array_document_sha,
    _immutable_array,
    _non_negative_integer,
    _rng,
    _validate_sha256,
)
from autorole.sim.physical_world import PhysicalWorld


_FAULT_SENSOR_DOMAIN = 0x46534E53
_FAULT_NODE_DOMAIN = 0x464E4F44


def _probability(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return result


@dataclass(frozen=True)
class PersistentFaultSpec:
    steps: int
    fault_seed: int
    enabled: bool = True
    sensor_fault_probability: float = 0.65
    node_fault_probability: float = 0.25
    minimum_duration: int = 4
    maximum_duration: int = 12
    recovery_tail_steps: int = 4
    sensor_bias_q7: int = 24

    def __post_init__(self) -> None:
        if type(self.steps) is not int or self.steps < 4:
            raise ValueError("steps must be an integer >= 4")
        _non_negative_integer(self.fault_seed, "fault_seed")
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        for name in ("sensor_fault_probability", "node_fault_probability"):
            object.__setattr__(self, name, _probability(getattr(self, name), name))
        if type(self.minimum_duration) is not int or self.minimum_duration < 1:
            raise ValueError("minimum_duration must be a positive integer")
        if type(self.maximum_duration) is not int or (
            self.maximum_duration < self.minimum_duration
        ):
            raise ValueError("maximum_duration must be >= minimum_duration")
        if type(self.recovery_tail_steps) is not int or self.recovery_tail_steps < 1:
            raise ValueError("recovery_tail_steps must be a positive integer")
        if self.maximum_duration > self.steps - self.recovery_tail_steps - 1:
            raise ValueError(
                "maximum_duration must leave an initial step and recovery tail"
            )
        if type(self.sensor_bias_q7) is not int or not 1 <= self.sensor_bias_q7 <= 63:
            raise ValueError("sensor_bias_q7 must be in [1, 63]")


@dataclass(frozen=True)
class PersistentFaultTape:
    spec: PersistentFaultSpec
    coordinate_sha256: str
    latent_sensor_fault: np.ndarray
    latent_node_fault: np.ndarray
    latent_sensor_bias_q7: np.ndarray
    sensor_fault: np.ndarray
    node_fault: np.ndarray
    sensor_bias_q7: np.ndarray
    latent_sha256: str
    tape_sha256: str

    def __post_init__(self) -> None:
        coordinate_sha = _validate_sha256(self.coordinate_sha256, "coordinate_sha256")
        latent_sha = _validate_sha256(self.latent_sha256, "latent_sha256")
        tape_sha = _validate_sha256(self.tape_sha256, "tape_sha256")
        arrays = {
            "latent_sensor_fault": _immutable_array(self.latent_sensor_fault, np.bool_),
            "latent_node_fault": _immutable_array(self.latent_node_fault, np.bool_),
            "latent_sensor_bias_q7": _immutable_array(
                self.latent_sensor_bias_q7, np.int8
            ),
            "sensor_fault": _immutable_array(self.sensor_fault, np.bool_),
            "node_fault": _immutable_array(self.node_fault, np.bool_),
            "sensor_bias_q7": _immutable_array(self.sensor_bias_q7, np.int8),
        }
        shape = arrays["latent_sensor_fault"].shape
        if len(shape) != 2 or shape[0] != self.spec.steps:
            raise ValueError("fault arrays must have shape [steps, nodes]")
        if any(array.shape != shape for array in arrays.values()):
            raise ValueError("fault arrays have inconsistent shapes")
        _validate_fault_intervals(
            arrays["latent_sensor_fault"], self.spec, "sensor"
        )
        _validate_fault_intervals(arrays["latent_node_fault"], self.spec, "node")
        expected_bias = np.where(
            arrays["latent_sensor_fault"], arrays["latent_sensor_bias_q7"], 0
        )
        if not np.array_equal(arrays["latent_sensor_bias_q7"], expected_bias):
            raise ValueError("latent sensor bias must be zero outside sensor faults")
        if np.any(
            np.abs(arrays["latent_sensor_bias_q7"][arrays["latent_sensor_fault"]])
            != self.spec.sensor_bias_q7
        ):
            raise ValueError("latent sensor bias has the wrong q7 magnitude")
        if not self.spec.enabled and (
            np.any(arrays["sensor_fault"])
            or np.any(arrays["node_fault"])
            or np.any(arrays["sensor_bias_q7"])
        ):
            raise ValueError("disabled fault tape must apply no faults")
        if self.spec.enabled and not (
            np.array_equal(arrays["sensor_fault"], arrays["latent_sensor_fault"])
            and np.array_equal(arrays["node_fault"], arrays["latent_node_fault"])
            and np.array_equal(
                arrays["sensor_bias_q7"], arrays["latent_sensor_bias_q7"]
            )
        ):
            raise ValueError("enabled fault tape must apply its complete latent tape")
        latent_document = _fault_document(self.spec, coordinate_sha, latent=True)
        latent_arrays = (
            arrays["latent_sensor_fault"],
            arrays["latent_node_fault"],
            arrays["latent_sensor_bias_q7"],
        )
        document = _fault_document(self.spec, coordinate_sha, latent=False)
        if latent_sha != _array_document_sha(latent_document, *latent_arrays):
            raise ValueError("latent_sha256 does not match latent fault contents")
        if tape_sha != _array_document_sha(document, *arrays.values()):
            raise ValueError("tape_sha256 does not match fault contents")
        object.__setattr__(self, "coordinate_sha256", coordinate_sha)
        object.__setattr__(self, "latent_sha256", latent_sha)
        object.__setattr__(self, "tape_sha256", tape_sha)
        for name, array in arrays.items():
            object.__setattr__(self, name, array)

    def manifest(self) -> dict[str, object]:
        return {
            **_fault_document(self.spec, self.coordinate_sha256, latent=False),
            "latent_sha256": self.latent_sha256,
            "tape_sha256": self.tape_sha256,
            "fault_shape": list(self.sensor_fault.shape),
            "sensor_fault_node_steps": int(np.count_nonzero(self.sensor_fault)),
            "node_fault_node_steps": int(np.count_nonzero(self.node_fault)),
        }


@dataclass(frozen=True)
class AppliedFaultState:
    """Applied node/sample state at one tape coordinate.

    A sensor fault is a signed measurement bias and does not make the sample
    unavailable.  Only an applied node outage makes the sample unavailable.
    """

    sample_available: bool
    node_outage: bool
    sensor_fault: bool
    sensor_bias_q7: int

    def __post_init__(self) -> None:
        if any(
            type(value) is not bool
            for value in (self.sample_available, self.node_outage, self.sensor_fault)
        ):
            raise ValueError("fault state flags must be booleans")
        if self.sample_available == self.node_outage:
            raise ValueError("sample availability must be the inverse of node outage")
        if type(self.sensor_bias_q7) is not int or not -63 <= self.sensor_bias_q7 <= 63:
            raise ValueError("sensor_bias_q7 must be an integer in [-63, 63]")
        if self.sensor_fault != (self.sensor_bias_q7 != 0):
            raise ValueError("sensor fault must correspond to a nonzero signed bias")


def _fault_coordinate(
    step: int, node: int, tape: PersistentFaultTape
) -> tuple[int, int]:
    if not isinstance(tape, PersistentFaultTape):
        raise TypeError("tape must be PersistentFaultTape")
    if type(step) is not int or not 0 <= step < tape.spec.steps:
        raise ValueError("step is outside the fault tape")
    node_count = tape.sensor_fault.shape[1]
    if type(node) is not int or not 0 <= node < node_count:
        raise ValueError("node is outside the fault tape")
    return step, node


def apply_faulted_sample_q7(
    clean_q7: int | np.integer,
    step: int,
    node: int,
    tape: PersistentFaultTape,
) -> int:
    """Apply the signed sensor bias without int8 wraparound."""

    if isinstance(clean_q7, (bool, np.bool_)) or not isinstance(
        clean_q7, (int, np.integer)
    ):
        raise ValueError("clean_q7 must be an integer in [-127, 127]")
    clean_value = int(clean_q7)
    if not -127 <= clean_value <= 127:
        raise ValueError("clean_q7 must be an integer in [-127, 127]")
    coordinate = _fault_coordinate(step, node, tape)
    biased = np.int16(clean_value) + np.int16(tape.sensor_bias_q7[coordinate])
    return int(np.clip(biased, -127, 127))


def fault_state_at(
    step: int, node: int, tape: PersistentFaultTape
) -> AppliedFaultState:
    coordinate = _fault_coordinate(step, node, tape)
    node_outage = bool(tape.node_fault[coordinate])
    sensor_fault = bool(tape.sensor_fault[coordinate])
    return AppliedFaultState(
        sample_available=not node_outage,
        node_outage=node_outage,
        sensor_fault=sensor_fault,
        sensor_bias_q7=int(tape.sensor_bias_q7[coordinate]),
    )


def episode_fault_state_at(
    step: int, node: int, tape: PersistentFaultTape
) -> EpisodeFaultState:
    """Adapt hidden tape truth to the resource controller's four-way gate."""

    applied = fault_state_at(step, node, tape)
    return EpisodeFaultState.node_outage() if applied.node_outage else EpisodeFaultState()


def _fault_document(
    spec: PersistentFaultSpec, coordinate_sha256: str, *, latent: bool
) -> dict[str, object]:
    values = asdict(spec)
    if latent:
        values.pop("enabled")
    return {
        "schema": (
            "autorole.persistent-fault-latent.v1"
            if latent
            else "autorole.persistent-fault-tape.v1"
        ),
        "physical_semantics": "shared_world_v1",
        "coordinate_sha256": coordinate_sha256,
        "node_streams": "node_id_keyed_prefix_stable",
        "sensor_fault_semantics": "signed_q7_bias_int16_add_clip_-127_127",
        "sample_availability": "unavailable_iff_applied_node_outage",
        "spec": values,
    }


def _validate_fault_intervals(
    faults: np.ndarray, spec: PersistentFaultSpec, kind: str
) -> None:
    if np.any(faults[-spec.recovery_tail_steps :]):
        raise ValueError(f"{kind} faults must be absent throughout the recovery tail")
    for node in range(faults.shape[1]):
        active = np.flatnonzero(faults[:, node])
        if active.size == 0:
            continue
        if (
            active[0] == 0
            or np.any(np.diff(active) != 1)
            or not spec.minimum_duration <= active.size <= spec.maximum_duration
            or active[-1] >= spec.steps - spec.recovery_tail_steps
        ):
            raise ValueError(
                f"{kind} faults must be one persistent recoverable interval"
            )


def _fault_interval(
    rng: np.random.Generator, spec: PersistentFaultSpec, probability: float
) -> tuple[int, int] | None:
    if float(rng.random()) >= probability:
        return None
    latest_start = spec.steps - spec.recovery_tail_steps - spec.minimum_duration
    start = int(rng.integers(1, latest_start + 1))
    maximum = min(
        spec.maximum_duration, spec.steps - spec.recovery_tail_steps - start
    )
    duration = int(rng.integers(spec.minimum_duration, maximum + 1))
    return start, start + duration


def generate_persistent_fault_tape(
    world: PhysicalWorld, spec: PersistentFaultSpec
) -> PersistentFaultTape:
    if not isinstance(world, PhysicalWorld):
        raise TypeError("world must be PhysicalWorld")
    if not isinstance(spec, PersistentFaultSpec):
        raise TypeError("spec must be PersistentFaultSpec")
    shape = (spec.steps, world.spec.node_count)
    latent_sensor = np.zeros(shape, dtype=bool)
    latent_node = np.zeros(shape, dtype=bool)
    latent_bias = np.zeros(shape, dtype=np.int8)
    for node in range(world.spec.node_count):
        sensor_rng = _rng(spec.fault_seed, _FAULT_SENSOR_DOMAIN, node)
        interval = _fault_interval(sensor_rng, spec, spec.sensor_fault_probability)
        if interval is not None:
            start, stop = interval
            latent_sensor[start:stop, node] = True
            sign = 1 if float(sensor_rng.random()) < 0.5 else -1
            latent_bias[start:stop, node] = sign * spec.sensor_bias_q7
        node_rng = _rng(spec.fault_seed, _FAULT_NODE_DOMAIN, node)
        interval = _fault_interval(node_rng, spec, spec.node_fault_probability)
        if interval is not None:
            start, stop = interval
            latent_node[start:stop, node] = True
    sensor_fault = latent_sensor if spec.enabled else np.zeros_like(latent_sensor)
    node_fault = latent_node if spec.enabled else np.zeros_like(latent_node)
    bias = latent_bias if spec.enabled else np.zeros_like(latent_bias)
    latent_document = _fault_document(spec, world.coordinate_sha256, latent=True)
    document = _fault_document(spec, world.coordinate_sha256, latent=False)
    arrays = (
        latent_sensor,
        latent_node,
        latent_bias,
        sensor_fault,
        node_fault,
        bias,
    )
    return PersistentFaultTape(
        spec=spec,
        coordinate_sha256=world.coordinate_sha256,
        latent_sensor_fault=latent_sensor,
        latent_node_fault=latent_node,
        latent_sensor_bias_q7=latent_bias,
        sensor_fault=sensor_fault,
        node_fault=node_fault,
        sensor_bias_q7=bias,
        latent_sha256=_array_document_sha(
            latent_document, latent_sensor, latent_node, latent_bias
        ),
        tape_sha256=_array_document_sha(document, *arrays),
    )


__all__ = [
    "AppliedFaultState",
    "PersistentFaultSpec",
    "PersistentFaultTape",
    "PersistentLinkAvailabilitySpec",
    "PersistentLinkAvailabilityTape",
    "apply_faulted_sample_q7",
    "directed_link_availability_at",
    "episode_fault_state_at",
    "fault_state_at",
    "generate_persistent_fault_tape",
    "generate_persistent_link_availability_tape",
    "link_available_at",
    "link_index",
    "validate_link_tape_graph",
]
