"""Graph-bound persistent symmetric link-availability tapes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from autorole.sim.persistent_physical_tasks import (
    _array_document_sha,
    _immutable_array,
    _non_negative_integer,
    _rng,
    _validate_sha256,
)
from autorole.sim.physical_world import PhysicalRadioGraph
from autorole.sim.routed_event_transport_types import DirectedLinkAvailability


_FAULT_LINK_DOMAIN = 0x464C4E4B


def _probability(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return result


@dataclass(frozen=True)
class PersistentLinkAvailabilitySpec:
    steps: int
    fault_seed: int
    enabled: bool = True
    link_fault_probability: float = 0.35
    minimum_duration: int = 4
    maximum_duration: int = 12
    recovery_tail_steps: int = 4

    def __post_init__(self) -> None:
        if type(self.steps) is not int or self.steps < 4:
            raise ValueError("steps must be an integer >= 4")
        _non_negative_integer(self.fault_seed, "fault_seed")
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        object.__setattr__(
            self,
            "link_fault_probability",
            _probability(self.link_fault_probability, "link_fault_probability"),
        )
        if type(self.minimum_duration) is not int or self.minimum_duration < 1:
            raise ValueError("minimum_duration must be a positive integer")
        if type(self.maximum_duration) is not int or not (
            self.minimum_duration <= self.maximum_duration
        ):
            raise ValueError("maximum_duration must be >= minimum_duration")
        if type(self.recovery_tail_steps) is not int or self.recovery_tail_steps < 1:
            raise ValueError("recovery_tail_steps must be a positive integer")
        latest_duration = self.steps - self.recovery_tail_steps - 1
        if self.maximum_duration > latest_duration:
            raise ValueError(
                "maximum_duration must leave an initial step and recovery tail"
            )


@dataclass(frozen=True)
class PersistentLinkAvailabilityTape:
    spec: PersistentLinkAvailabilitySpec
    coordinate_sha256: str
    graph_sha256: str
    edge_endpoints: np.ndarray
    latent_link_available: np.ndarray
    link_available: np.ndarray
    latent_sha256: str
    tape_sha256: str

    def __post_init__(self) -> None:
        coordinate_sha = _validate_sha256(self.coordinate_sha256, "coordinate_sha256")
        graph_sha = _validate_sha256(self.graph_sha256, "graph_sha256")
        latent_sha = _validate_sha256(self.latent_sha256, "latent_sha256")
        tape_sha = _validate_sha256(self.tape_sha256, "tape_sha256")
        endpoints = _immutable_array(self.edge_endpoints, np.int32)
        latent = _immutable_array(self.latent_link_available, np.bool_)
        applied = _immutable_array(self.link_available, np.bool_)
        if endpoints.ndim != 2 or endpoints.shape[1:] != (2,):
            raise ValueError("edge_endpoints must have shape [edges, 2]")
        expected_shape = (self.spec.steps, endpoints.shape[0])
        if latent.shape != expected_shape or applied.shape != expected_shape:
            raise ValueError("link availability arrays have inconsistent shapes")
        canonical = tuple((int(left), int(right)) for left, right in endpoints)
        ordered = tuple(sorted(set(canonical), key=lambda edge: (edge[1], edge[0])))
        if any(left < 0 or left >= right for left, right in canonical):
            raise ValueError("edge endpoints must be canonical non-negative pairs")
        if canonical != ordered:
            raise ValueError("edge endpoints must be unique and prefix-stably ordered")
        _validate_link_intervals(latent, self.spec)
        if self.spec.enabled:
            if not np.array_equal(applied, latent):
                raise ValueError("enabled link tape must apply its latent availability")
        elif not np.all(applied):
            raise ValueError("disabled link tape must leave every graph link available")
        latent_document = _link_document(
            self.spec, coordinate_sha, graph_sha, latent=True
        )
        document = _link_document(self.spec, coordinate_sha, graph_sha, latent=False)
        if latent_sha != _array_document_sha(latent_document, endpoints, latent):
            raise ValueError("latent_sha256 does not match latent link contents")
        if tape_sha != _array_document_sha(document, endpoints, latent, applied):
            raise ValueError("tape_sha256 does not match link availability contents")
        object.__setattr__(self, "coordinate_sha256", coordinate_sha)
        object.__setattr__(self, "graph_sha256", graph_sha)
        object.__setattr__(self, "latent_sha256", latent_sha)
        object.__setattr__(self, "tape_sha256", tape_sha)
        object.__setattr__(self, "edge_endpoints", endpoints)
        object.__setattr__(self, "latent_link_available", latent)
        object.__setattr__(self, "link_available", applied)

    def manifest(self) -> dict[str, object]:
        return {
            **_link_document(
                self.spec,
                self.coordinate_sha256,
                self.graph_sha256,
                latent=False,
            ),
            "latent_sha256": self.latent_sha256,
            "tape_sha256": self.tape_sha256,
            "undirected_edge_count": int(self.edge_endpoints.shape[0]),
            "unavailable_edge_steps": int(np.count_nonzero(~self.link_available)),
        }


def _canonical_graph_edges(graph: PhysicalRadioGraph) -> np.ndarray:
    edges = {
        (min(source, destination), max(source, destination))
        for source, destination, _ in graph.directed_link_distances_m
        if source != destination
    }
    ordered = sorted(edges, key=lambda edge: (edge[1], edge[0]))
    return np.asarray(ordered, dtype=np.int32).reshape((-1, 2))


def _link_document(
    spec: PersistentLinkAvailabilitySpec,
    coordinate_sha256: str,
    graph_sha256: str,
    *,
    latent: bool,
) -> dict[str, object]:
    values = asdict(spec)
    if latent:
        values.pop("enabled")
    return {
        "schema": (
            "autorole.persistent-link-availability-latent.v1"
            if latent
            else "autorole.persistent-link-availability-tape.v1"
        ),
        "physical_semantics": "shared_world_v1",
        "coordinate_sha256": coordinate_sha256,
        "graph_sha256": graph_sha256,
        "link_streams": "canonical_endpoint_keyed_symmetric_prefix_stable",
        "fault_intervals_per_link": "zero_or_one",
        "spec": values,
    }


def _validate_link_intervals(
    availability: np.ndarray, spec: PersistentLinkAvailabilitySpec
) -> None:
    if not np.all(availability[-spec.recovery_tail_steps :]):
        raise ValueError("every link must be available throughout the recovery tail")
    for edge in range(availability.shape[1]):
        unavailable = np.flatnonzero(~availability[:, edge])
        if unavailable.size == 0:
            continue
        if (
            unavailable[0] == 0
            or np.any(np.diff(unavailable) != 1)
            or not spec.minimum_duration <= unavailable.size <= spec.maximum_duration
            or unavailable[-1] >= spec.steps - spec.recovery_tail_steps
        ):
            raise ValueError("link faults must be one persistent recoverable interval")


def _link_fault_interval(
    rng: np.random.Generator, spec: PersistentLinkAvailabilitySpec
) -> tuple[int, int] | None:
    if float(rng.random()) >= spec.link_fault_probability:
        return None
    latest_start = spec.steps - spec.recovery_tail_steps - spec.minimum_duration
    start = int(rng.integers(1, latest_start + 1))
    maximum = min(
        spec.maximum_duration, spec.steps - spec.recovery_tail_steps - start
    )
    duration = int(rng.integers(spec.minimum_duration, maximum + 1))
    return start, start + duration


def generate_persistent_link_availability_tape(
    graph: PhysicalRadioGraph, spec: PersistentLinkAvailabilitySpec
) -> PersistentLinkAvailabilityTape:
    if not isinstance(graph, PhysicalRadioGraph):
        raise TypeError("graph must be PhysicalRadioGraph")
    if not isinstance(spec, PersistentLinkAvailabilitySpec):
        raise TypeError("spec must be PersistentLinkAvailabilitySpec")
    endpoints = _canonical_graph_edges(graph)
    latent = np.ones((spec.steps, endpoints.shape[0]), dtype=bool)
    for edge_index, (left_value, right_value) in enumerate(endpoints):
        left, right = int(left_value), int(right_value)
        rng = _rng(spec.fault_seed, _FAULT_LINK_DOMAIN, left, right)
        interval = _link_fault_interval(rng, spec)
        if interval is not None:
            start, stop = interval
            latent[start:stop, edge_index] = False
    applied = latent if spec.enabled else np.ones_like(latent)
    latent_document = _link_document(
        spec, graph.coordinate_sha256, graph.graph_sha256, latent=True
    )
    document = _link_document(
        spec, graph.coordinate_sha256, graph.graph_sha256, latent=False
    )
    return PersistentLinkAvailabilityTape(
        spec=spec,
        coordinate_sha256=graph.coordinate_sha256,
        graph_sha256=graph.graph_sha256,
        edge_endpoints=endpoints,
        latent_link_available=latent,
        link_available=applied,
        latent_sha256=_array_document_sha(latent_document, endpoints, latent),
        tape_sha256=_array_document_sha(document, endpoints, latent, applied),
    )


def validate_link_tape_graph(
    tape: PersistentLinkAvailabilityTape, graph: PhysicalRadioGraph
) -> None:
    if not isinstance(tape, PersistentLinkAvailabilityTape):
        raise TypeError("tape must be PersistentLinkAvailabilityTape")
    if not isinstance(graph, PhysicalRadioGraph):
        raise TypeError("graph must be PhysicalRadioGraph")
    if (
        tape.coordinate_sha256 != graph.coordinate_sha256
        or tape.graph_sha256 != graph.graph_sha256
        or not np.array_equal(tape.edge_endpoints, _canonical_graph_edges(graph))
    ):
        raise ValueError("link availability tape is not bound to this radio graph")


def link_index(
    source: int, destination: int, tape: PersistentLinkAvailabilityTape
) -> int:
    if not isinstance(tape, PersistentLinkAvailabilityTape):
        raise TypeError("tape must be PersistentLinkAvailabilityTape")
    if type(source) is not int or type(destination) is not int:
        raise ValueError("link endpoints must be integers")
    if source == destination or source < 0 or destination < 0:
        raise ValueError("link endpoints must be distinct and non-negative")
    left, right = min(source, destination), max(source, destination)
    matches = np.flatnonzero(
        (tape.edge_endpoints[:, 0] == left)
        & (tape.edge_endpoints[:, 1] == right)
    )
    if matches.size != 1:
        raise KeyError(f"radio graph has no link between {left} and {right}")
    return int(matches[0])


def link_available_at(
    step: int,
    source: int,
    destination: int,
    tape: PersistentLinkAvailabilityTape,
) -> bool:
    if not isinstance(tape, PersistentLinkAvailabilityTape):
        raise TypeError("tape must be PersistentLinkAvailabilityTape")
    if type(step) is not int or not 0 <= step < tape.spec.steps:
        raise ValueError("step is outside the link availability tape")
    return bool(tape.link_available[step, link_index(source, destination, tape)])


def directed_link_availability_at(
    step: int,
    tape: PersistentLinkAvailabilityTape,
    graph: PhysicalRadioGraph,
) -> DirectedLinkAvailability:
    """Expand symmetric tape outages into both directed transport gates."""

    validate_link_tape_graph(tape, graph)
    if type(step) is not int or not 0 <= step < tape.spec.steps:
        raise ValueError("step is outside the link availability tape")
    unavailable: set[tuple[int, int]] = set()
    for edge_index in np.flatnonzero(~tape.link_available[step]):
        left, right = (int(value) for value in tape.edge_endpoints[edge_index])
        unavailable.add((left, right))
        unavailable.add((right, left))
    return DirectedLinkAvailability(step=step, unavailable_links=frozenset(unavailable))


__all__ = [
    "PersistentLinkAvailabilitySpec",
    "PersistentLinkAvailabilityTape",
    "directed_link_availability_at",
    "generate_persistent_link_availability_tape",
    "link_available_at",
    "link_index",
    "validate_link_tape_graph",
]
