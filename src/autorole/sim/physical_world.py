"""Shared physical geometry for causal sensing and radio experiments.

The legacy simulator intentionally keeps its named, unit-hop graph builders for
historical reproduction.  This module is the opt-in v2 boundary: node coordinates,
sensing distances, the latent field and radio candidate links all originate from
one immutable world with explicit metre units.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Iterable, Literal

import numpy as np

from autorole.graph.topology import Topology, copy_symmetric_topology


RadioGraphKind = Literal["geometric_radius", "geometric_radius_shadowed"]


@dataclass(frozen=True)
class PhysicalWorldSpec:
    node_count: int
    layout_seed: int
    extent_m: tuple[float, float] = (100.0, 100.0)
    sensing_neighbors: int = 4
    boundary_margin_fraction: float = 0.05

    def __post_init__(self) -> None:
        if type(self.node_count) is not int or self.node_count < 2:
            raise ValueError("node_count must be an integer >= 2")
        if type(self.layout_seed) is not int or self.layout_seed < 0:
            raise ValueError("layout_seed must be a non-negative integer")
        if len(self.extent_m) != 2 or any(
            not math.isfinite(float(value)) or float(value) <= 0.0
            for value in self.extent_m
        ):
            raise ValueError("extent_m must contain two finite positive values")
        extent = tuple(float(value) for value in self.extent_m)
        if not math.isfinite(math.hypot(*extent)):
            raise ValueError("the physical-world diagonal must be finite")
        if type(self.sensing_neighbors) is not int or not (
            1 <= self.sensing_neighbors < self.node_count
        ):
            raise ValueError("sensing_neighbors must be in [1, node_count)")
        if not 0.0 <= float(self.boundary_margin_fraction) < 0.5:
            raise ValueError("boundary_margin_fraction must be in [0, 0.5)")
        object.__setattr__(self, "extent_m", extent)
        object.__setattr__(
            self, "boundary_margin_fraction", float(self.boundary_margin_fraction)
        )


@dataclass(frozen=True)
class RadioGraphSpec:
    kind: RadioGraphKind = "geometric_radius"
    seed: int = 0
    max_range_m: float = 60.0
    link_retention_probability: float = 0.85

    def __post_init__(self) -> None:
        if self.kind not in ("geometric_radius", "geometric_radius_shadowed"):
            raise ValueError("unsupported radio graph kind")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("radio graph seed must be a non-negative integer")
        if not math.isfinite(float(self.max_range_m)) or float(self.max_range_m) <= 0.0:
            raise ValueError("max_range_m must be finite and positive")
        if not 0.0 <= float(self.link_retention_probability) <= 1.0:
            raise ValueError("link_retention_probability must be in [0, 1]")
        object.__setattr__(self, "max_range_m", float(self.max_range_m))
        object.__setattr__(
            self, "link_retention_probability", float(self.link_retention_probability)
        )


@dataclass(frozen=True)
class PhysicalFieldSpec:
    steps: int
    task_seed: int
    initial_center_low: float = 0.20
    initial_center_high: float = 0.80
    boundary_low: float = 0.08
    boundary_high: float = 0.92
    velocity_std: float = 0.018
    velocity_noise_std: float = 0.004
    maximum_speed: float = 0.035
    field_sigma: float = 0.22
    background_initial_std: float = 0.015
    background_noise_std: float = 0.012
    background_decay: float = 0.93

    def __post_init__(self) -> None:
        if type(self.steps) is not int or self.steps < 2:
            raise ValueError("steps must be an integer >= 2")
        if type(self.task_seed) is not int or self.task_seed < 0:
            raise ValueError("task_seed must be a non-negative integer")
        ordered = (
            0.0 < self.boundary_low < self.initial_center_low
            < self.initial_center_high < self.boundary_high < 1.0
        )
        if not ordered:
            raise ValueError("field center and boundary fractions must be strictly ordered")
        positive = (
            self.velocity_std,
            self.velocity_noise_std,
            self.maximum_speed,
            self.field_sigma,
            self.background_initial_std,
            self.background_noise_std,
        )
        if any(not math.isfinite(float(value)) or float(value) <= 0.0 for value in positive):
            raise ValueError("field scale parameters must be finite and positive")
        field_width = float(self.boundary_high - self.boundary_low)
        if any(float(value) > field_width for value in (
            self.velocity_std, self.velocity_noise_std, self.maximum_speed
        )):
            raise ValueError("velocity scales cannot exceed one normalized field width")
        if any(float(value) > 1.0 for value in (
            self.field_sigma, self.background_initial_std, self.background_noise_std
        )):
            raise ValueError("normalized field scales cannot exceed the field range")
        if not 0.0 < float(self.background_decay) < 1.0:
            raise ValueError("background_decay must be in (0, 1)")
        for name in (
            "initial_center_low", "initial_center_high", "boundary_low", "boundary_high",
            "velocity_std", "velocity_noise_std", "maximum_speed", "field_sigma",
            "background_initial_std", "background_noise_std", "background_decay",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True)
class PhysicalRadioGraph:
    topology: Topology
    world_spec: PhysicalWorldSpec
    positions_m: np.ndarray
    coordinate_sha256: str
    graph_sha256: str
    spec: RadioGraphSpec
    directed_link_distances_m: tuple[tuple[int, int, float], ...]

    def __post_init__(self) -> None:
        positions = _immutable_array(self.positions_m, np.float64)
        if positions.shape != (self.world_spec.node_count, 2):
            raise ValueError("radio graph positions do not match world_spec")
        topology = copy_symmetric_topology(
            self.topology, expected_nodes=self.world_spec.node_count
        )
        expected_coordinate = _coordinate_sha(self.world_spec, positions)
        if self.coordinate_sha256 != expected_coordinate:
            raise ValueError("radio graph coordinate hash does not match its positions")
        expected_links = _directed_physical_links(positions, topology)
        supplied_links = tuple(
            sorted((int(source), int(destination), float(distance))
                   for source, destination, distance in self.directed_link_distances_m)
        )
        if len(supplied_links) != len(expected_links) or any(
            left[:2] != right[:2]
            or not math.isclose(left[2], right[2], rel_tol=1e-12, abs_tol=1e-12)
            for left, right in zip(supplied_links, expected_links)
        ):
            raise ValueError("radio graph link distances do not match positions/topology")
        expected_graph = _radio_graph_sha(topology, expected_coordinate)
        if self.graph_sha256 != expected_graph:
            raise ValueError("radio graph hash does not match its topology")
        object.__setattr__(self, "positions_m", positions)
        object.__setattr__(self, "topology", topology)
        object.__setattr__(self, "directed_link_distances_m", expected_links)

    def manifest(self) -> dict[str, object]:
        return {
            "schema": "autorole.physical-radio-graph.v1",
            "distance_semantics": "distance_m",
            "coordinate_sha256": self.coordinate_sha256,
            "graph_sha256": self.graph_sha256,
            "spec": asdict(self.spec),
            "directed_link_count": len(self.directed_link_distances_m),
            "undirected_edge_count": len(self.directed_link_distances_m) // 2,
            "maximum_degree": int(np.max(np.sum(self.topology.neighbors >= 0, axis=1))),
        }


@dataclass(frozen=True)
class PhysicalFieldTrajectory:
    values_q7: np.ndarray
    centers_normalized: np.ndarray
    centers_m: np.ndarray
    amplitudes: np.ndarray
    backgrounds: np.ndarray
    field_sha256: str
    spec: PhysicalFieldSpec

    def __post_init__(self) -> None:
        for name in (
            "values_q7", "centers_normalized", "centers_m", "amplitudes", "backgrounds"
        ):
            object.__setattr__(self, name, _immutable_array(getattr(self, name)))

    def sample(self, node_ids: Iterable[int], step_indices: Iterable[int]) -> np.ndarray:
        nodes = np.asarray(tuple(node_ids), dtype=np.int64)
        steps = np.asarray(tuple(step_indices), dtype=np.int64)
        if nodes.shape != steps.shape:
            raise ValueError("node_ids and step_indices must have the same shape")
        if np.any(nodes < 0) or np.any(nodes >= self.values_q7.shape[1]):
            raise ValueError("node_ids contain an unknown node")
        if np.any(steps < 0) or np.any(steps >= self.values_q7.shape[0]):
            raise ValueError("step_indices contain an unknown step")
        return self.values_q7[steps, nodes].copy()

    def manifest(self) -> dict[str, object]:
        return {
            "schema": "autorole.physical-field-trajectory.v1",
            "field_sha256": self.field_sha256,
            "spec": asdict(self.spec),
            "value_shape": list(self.values_q7.shape),
            "value_dtype": str(self.values_q7.dtype),
        }


@dataclass(frozen=True)
class PhysicalWorld:
    spec: PhysicalWorldSpec
    positions_m: np.ndarray
    positions_normalized: np.ndarray
    pairwise_distances_m: np.ndarray
    sensing_topology: Topology
    coordinate_sha256: str
    sensing_graph_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "positions_m", _immutable_array(self.positions_m, np.float64))
        object.__setattr__(
            self, "positions_normalized", _immutable_array(self.positions_normalized, np.float64)
        )
        object.__setattr__(
            self, "pairwise_distances_m", _immutable_array(self.pairwise_distances_m, np.float64)
        )

    @classmethod
    def generate(cls, spec: PhysicalWorldSpec) -> "PhysicalWorld":
        if not isinstance(spec, PhysicalWorldSpec):
            raise TypeError("spec must be PhysicalWorldSpec")
        extent = np.asarray(spec.extent_m, dtype=np.float64)
        positions_normalized = np.empty((spec.node_count, 2), dtype=np.float64)
        positions_normalized[0] = (0.5, 0.5)
        margin = float(spec.boundary_margin_fraction)
        for node in range(1, spec.node_count):
            rng = np.random.default_rng(
                np.random.SeedSequence([0xA170, 0x5752, spec.layout_seed, node])
            )
            positions_normalized[node] = rng.uniform(margin, 1.0 - margin, size=2)
        positions_m = positions_normalized * extent
        pairwise = _pairwise_distances(positions_m)
        if not np.all(np.isfinite(positions_m)) or not np.all(np.isfinite(pairwise)):
            raise FloatingPointError("physical-world coordinates or distances became non-finite")
        coordinate_sha = _coordinate_sha(spec, positions_m)
        sensing = _nearest_neighbor_topology(positions_m, spec.sensing_neighbors)
        sensing_sha = _topology_sha(
            sensing,
            coordinate_sha,
            {"kind": "knn", "neighbors": spec.sensing_neighbors, "units": "m"},
        )
        return cls(
            spec=spec,
            positions_m=positions_m,
            positions_normalized=positions_normalized,
            pairwise_distances_m=pairwise,
            sensing_topology=sensing,
            coordinate_sha256=coordinate_sha,
            sensing_graph_sha256=sensing_sha,
        )

    def radio_graph(self, spec: RadioGraphSpec) -> PhysicalRadioGraph:
        if not isinstance(spec, RadioGraphSpec):
            raise TypeError("spec must be RadioGraphSpec")
        edges = {
            (left, right)
            for left in range(self.spec.node_count)
            for right in range(left + 1, self.spec.node_count)
            if float(self.pairwise_distances_m[left, right]) <= spec.max_range_m
        }
        if spec.kind == "geometric_radius_shadowed":
            retained: set[tuple[int, int]] = set()
            for left, right in sorted(edges):
                rng = np.random.default_rng(
                    np.random.SeedSequence([0xA170, 0x5241, spec.seed, left, right])
                )
                if float(rng.random()) < spec.link_retention_probability:
                    retained.add((left, right))
            edges = retained
        topology, directed = _physical_topology(self.positions_m, edges)
        topology = copy_symmetric_topology(topology, expected_nodes=self.spec.node_count)
        graph_sha = _radio_graph_sha(topology, self.coordinate_sha256)
        return PhysicalRadioGraph(
            topology=topology,
            world_spec=self.spec,
            positions_m=self.positions_m,
            coordinate_sha256=self.coordinate_sha256,
            graph_sha256=graph_sha,
            spec=spec,
            directed_link_distances_m=directed,
        )

    def field_trajectory(self, spec: PhysicalFieldSpec) -> PhysicalFieldTrajectory:
        if not isinstance(spec, PhysicalFieldSpec):
            raise TypeError("spec must be PhysicalFieldSpec")
        task_rng = np.random.default_rng(
            np.random.SeedSequence([0xA170, 0x4649, spec.task_seed, 0])
        )
        node_rngs = [
            np.random.default_rng(
                np.random.SeedSequence([0xA170, 0x4649, spec.task_seed, 1, node])
            )
            for node in range(self.spec.node_count)
        ]
        center = task_rng.uniform(spec.initial_center_low, spec.initial_center_high, size=2)
        velocity = task_rng.normal(0.0, spec.velocity_std, size=2)
        background = np.asarray(
            [rng.normal(0.0, spec.background_initial_std) for rng in node_rngs]
        )
        centers = np.empty((spec.steps, 2), dtype=np.float64)
        values = np.empty((spec.steps, self.spec.node_count), dtype=np.float64)
        amplitudes = np.empty(spec.steps, dtype=np.float64)
        backgrounds = np.empty_like(values)
        phase = float(task_rng.uniform(0.0, 2.0 * math.pi))
        for step in range(spec.steps):
            velocity = 0.94 * velocity + task_rng.normal(0.0, spec.velocity_noise_std, size=2)
            if not np.all(np.isfinite(velocity)):
                raise FloatingPointError("field velocity became non-finite")
            speed = float(np.linalg.norm(velocity))
            if speed > spec.maximum_speed:
                velocity *= spec.maximum_speed / speed
            center += velocity
            _reflect_position(center, velocity, spec.boundary_low, spec.boundary_high)
            centers[step] = center
            background = spec.background_decay * background + np.asarray(
                [rng.normal(0.0, spec.background_noise_std) for rng in node_rngs]
            )
            if not np.all(np.isfinite(background)):
                raise FloatingPointError("field background became non-finite")
            amplitude = 0.68 + 0.24 * math.sin(2.0 * math.pi * step / 53.0 + phase)
            distance2 = np.sum((self.positions_normalized - center) ** 2, axis=1)
            latent = amplitude * np.exp(-distance2 / (2.0 * spec.field_sigma**2)) + background
            if not np.all(np.isfinite(latent)):
                raise FloatingPointError("latent field became non-finite")
            values[step] = np.rint(np.clip(latent, 0.0, 1.0) * 127.0)
            amplitudes[step], backgrounds[step] = amplitude, background
        values_q7 = values.astype(np.int8)
        centers_m = centers * np.asarray(self.spec.extent_m, dtype=np.float64)
        field_sha = _array_document_sha(
            {
                "schema": "autorole.physical-field-trajectory.v1",
                "coordinate_sha256": self.coordinate_sha256,
                "spec": asdict(spec),
            },
            values_q7,
            centers,
            amplitudes,
            backgrounds,
        )
        return PhysicalFieldTrajectory(
            values_q7=values_q7,
            centers_normalized=centers,
            centers_m=centers_m,
            amplitudes=amplitudes,
            backgrounds=backgrounds,
            field_sha256=field_sha,
            spec=spec,
        )

    def manifest(self) -> dict[str, object]:
        return {
            "schema": "autorole.physical-world.v1",
            "coordinate_units": "m",
            "normalized_coordinates": "positions_m / fixed_extent_m",
            "layout_family": "node_keyed_uniform_v1",
            "spec": asdict(self.spec),
            "coordinate_sha256": self.coordinate_sha256,
            "sensing_graph_sha256": self.sensing_graph_sha256,
        }


def _reflect_position(position: np.ndarray, velocity: np.ndarray, low: float, high: float) -> None:
    for axis in range(2):
        while position[axis] < low or position[axis] > high:
            if position[axis] < low:
                position[axis] = 2.0 * low - position[axis]
                velocity[axis] = abs(velocity[axis])
            elif position[axis] > high:
                position[axis] = 2.0 * high - position[axis]
                velocity[axis] = -abs(velocity[axis])


def _nearest_neighbor_topology(positions_m: np.ndarray, neighbors: int) -> Topology:
    distances = _pairwise_distances(positions_m)
    np.fill_diagonal(distances, np.inf)
    order = np.argsort(distances, axis=1, kind="stable")[:, :neighbors]
    selected = np.take_along_axis(distances, order, axis=1)
    return _readonly_topology(order.astype(np.int32), selected.astype(np.float64))


def _physical_topology(
    positions_m: np.ndarray, edges: set[tuple[int, int]]
) -> tuple[Topology, tuple[tuple[int, int, float], ...]]:
    node_count = int(positions_m.shape[0])
    adjacency = [set() for _ in range(node_count)]
    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    width = max(max((len(row) for row in adjacency), default=0), 1)
    neighbors = np.full((node_count, width), -1, dtype=np.int32)
    distances = np.full((node_count, width), np.inf, dtype=np.float64)
    directed: list[tuple[int, int, float]] = []
    for receiver, sources in enumerate(adjacency):
        for slot, source in enumerate(sorted(sources)):
            delta = positions_m[source] - positions_m[receiver]
            distance = math.hypot(float(delta[0]), float(delta[1]))
            neighbors[receiver, slot] = source
            distances[receiver, slot] = distance
            directed.append((source, receiver, distance))
    return _readonly_topology(neighbors, distances), tuple(sorted(directed))


def _readonly_topology(neighbors: np.ndarray, distances: np.ndarray) -> Topology:
    return Topology(
        neighbors=_immutable_array(neighbors, np.int32),
        distances=_immutable_array(distances, np.float64),
    )


def _coordinate_sha(spec: PhysicalWorldSpec, positions_m: np.ndarray) -> str:
    return _array_document_sha(
        {
            "schema": "autorole.physical-coordinates.v1",
            "units": "m",
            "node_count": spec.node_count,
            "layout_seed": spec.layout_seed,
            "extent_m": spec.extent_m,
            "boundary_margin_fraction": spec.boundary_margin_fraction,
        },
        positions_m,
    )


def _pairwise_distances(positions_m: np.ndarray) -> np.ndarray:
    delta = positions_m[:, None, :] - positions_m[None, :, :]
    return np.hypot(delta[..., 0], delta[..., 1])


def _radio_graph_sha(topology: Topology, coordinate_sha: str) -> str:
    """Hash graph content without inert generator parameters."""

    return _topology_sha(topology, coordinate_sha, {"distance_semantics": "distance_m"})


def _directed_physical_links(
    positions_m: np.ndarray, topology: Topology
) -> tuple[tuple[int, int, float], ...]:
    links = []
    for receiver in range(topology.num_nodes):
        for slot, source_value in enumerate(topology.neighbors[receiver]):
            source = int(source_value)
            if source < 0:
                continue
            delta = positions_m[source] - positions_m[receiver]
            distance = math.hypot(float(delta[0]), float(delta[1]))
            if not math.isclose(
                distance, float(topology.distances[receiver, slot]),
                rel_tol=1e-12, abs_tol=1e-12,
            ):
                raise ValueError("topology distance does not match physical coordinates")
            links.append((source, receiver, distance))
    return tuple(sorted(links))


def _immutable_array(array: np.ndarray, dtype=None) -> np.ndarray:
    contiguous = np.ascontiguousarray(array, dtype=dtype)
    return np.frombuffer(contiguous.tobytes(), dtype=contiguous.dtype).reshape(contiguous.shape)


def _topology_sha(topology: Topology, coordinate_sha: str, spec: dict[str, object]) -> str:
    return _array_document_sha(
        {
            "schema": "autorole.geometry-topology.v1",
            "coordinate_sha256": coordinate_sha,
            "spec": spec,
        },
        topology.neighbors,
        topology.distances,
    )


def _array_document_sha(document: dict[str, object], *arrays: np.ndarray) -> str:
    digest = hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode())
        digest.update(np.asarray(contiguous.shape, dtype="<i8").tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


__all__ = [
    "PhysicalFieldSpec",
    "PhysicalFieldTrajectory",
    "PhysicalRadioGraph",
    "PhysicalWorld",
    "PhysicalWorldSpec",
    "RadioGraphKind",
    "RadioGraphSpec",
]
