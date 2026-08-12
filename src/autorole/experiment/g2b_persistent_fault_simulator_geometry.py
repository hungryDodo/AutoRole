"""Immutable graph, route, reflection, and sensing geometry for G2b."""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import Final

import numpy as np

from autorole.experiment.g2b_persistent_fault_contract import PATH_TABLE


NODE_IDS: Final = (0, 1, 2, 3, 4)
NODE_POSITIONS: Final = (
    (0.10, 0.50),
    (0.30, 0.50),
    (0.65, 0.80),
    (0.65, 0.20),
    (0.90, 0.50),
)
PATH_IDS: Final = tuple(str(row["path_id"]) for row in PATH_TABLE)
PATH_BY_ID: Final = MappingProxyType(
    {
        str(row["path_id"]): MappingProxyType(
            {
                "path_id": str(row["path_id"]),
                "source": int(row["source"]),
                "destination": int(row["destination"]),
                "hops": int(row["hops"]),
                "nodes": tuple(int(node) for node in row["nodes"]),
            }
        )
        for row in PATH_TABLE
    }
)
CANONICAL_EDGES: Final = ((0, 1), (1, 2), (2, 4), (1, 3), (3, 4))
EDGE_INDEX: Final = MappingProxyType(
    {edge: index for index, edge in enumerate(CANONICAL_EDGES)}
)
PATH_INDEX: Final = MappingProxyType(
    {path_id: index for index, path_id in enumerate(PATH_IDS)}
)
ROUTE_TABLE_SHA256: Final = "8311d760b7c039511dfa356fda2e5fabf06825873df78fc93d7645e57b980bbb"
GRAPH_SHA256: Final = "baf3efa138fd98a9ae29957a2ca41c3b1381b3ddcb3b1920407e41682a056ce5"


def _exact_int(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _finite_float(value: object, name: str) -> float:
    if type(value) not in (int, float) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    output = float(value)
    if not math.isfinite(output):
        raise ValueError(f"{name} must be a finite number")
    return output


def _canonical_edge(edge: tuple[int, int] | list[int]) -> tuple[int, int]:
    if not isinstance(edge, (tuple, list)) or len(edge) != 2:
        raise ValueError("edge must contain exactly two node IDs")
    left = _exact_int(edge[0], "edge source")
    right = _exact_int(edge[1], "edge destination")
    canonical = (min(left, right), max(left, right))
    if canonical not in EDGE_INDEX:
        raise ValueError("edge is not registered in the static graph")
    return canonical


def reflect_coordinate(position: float, displacement: float) -> tuple[float, float]:
    """Apply the frozen period-two reflection, including repeated overshoot."""

    coordinate = _finite_float(position, "position")
    velocity = _finite_float(displacement, "displacement")
    if not 0.0 <= coordinate <= 1.0:
        raise ValueError("position must be in [0, 1]")
    folded = (coordinate + velocity) % 2.0
    if folded <= 1.0:
        return folded, velocity
    return 2.0 - folded, -velocity


def fixed_neighbors(node_id: int) -> tuple[int, ...]:
    """Return the immutable neighbor table derived from the registered graph."""

    node = _exact_int(node_id, "node_id")
    if node not in NODE_IDS:
        raise ValueError("node_id is not in the static graph")
    neighbors = {
        other
        for left, right in CANONICAL_EDGES
        for other in ((right,) if node == left else (left,) if node == right else ())
    }
    return tuple(sorted(neighbors))


def path_nodes(path_id: str, *, reverse: bool = False) -> tuple[int, ...]:
    """Resolve one frozen path; no route discovery or neighbor rebuilding occurs."""

    if type(path_id) is not str or path_id not in PATH_BY_ID:
        raise ValueError("path_id is not in the frozen path table")
    if type(reverse) is not bool:
        raise ValueError("reverse must be bool")
    nodes = tuple(PATH_BY_ID[path_id]["nodes"])
    return tuple(reversed(nodes)) if reverse else nodes


def path_edges(path_id: str, *, reverse: bool = False) -> tuple[tuple[int, int], ...]:
    nodes = path_nodes(path_id, reverse=reverse)
    return tuple((nodes[index], nodes[index + 1]) for index in range(len(nodes) - 1))


def compute_sensor_values(
    source_xy: np.ndarray,
    node_positions: np.ndarray,
    noise: np.ndarray,
    observed_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute clipped range/bearing observations in a node-permutation-equivariant way."""

    source = np.asarray(source_xy)
    nodes = np.asarray(node_positions)
    perturbation = np.asarray(noise)
    mask = np.asarray(observed_mask)
    if source.dtype != np.float64 or source.ndim != 2 or source.shape[1:] != (2,):
        raise ValueError("source_xy must be float64 with shape [steps, 2]")
    if nodes.dtype != np.float64 or nodes.ndim != 2 or nodes.shape[1:] != (2,):
        raise ValueError("node_positions must be float64 with shape [nodes, 2]")
    expected = (source.shape[0], nodes.shape[0], 2)
    if perturbation.dtype != np.float64 or perturbation.shape != expected:
        raise ValueError("noise must be float64 with shape [steps, nodes, 2]")
    if mask.dtype != np.bool_ or mask.shape != expected[:2]:
        raise ValueError("observed_mask must be bool with shape [steps, nodes]")
    if not (
        np.isfinite(source).all()
        and np.isfinite(nodes).all()
        and np.isfinite(perturbation).all()
    ):
        raise ValueError("sensor inputs must be finite")
    delta = source[:, None, :] - nodes[None, :, :]
    distance = np.sqrt(np.sum(delta * delta, axis=2))
    true_values = np.stack(
        (
            1.0 / (0.05 + distance**2.0),
            (np.arctan2(delta[:, :, 1], delta[:, :, 0]) + math.pi)
            % (2.0 * math.pi)
            - math.pi,
        ),
        axis=2,
    )
    observed = np.clip(true_values + perturbation, -4.0, 4.0)
    return true_values, np.where(mask[:, :, None], observed, 0.0)


__all__ = [
    "CANONICAL_EDGES",
    "EDGE_INDEX",
    "GRAPH_SHA256",
    "NODE_IDS",
    "NODE_POSITIONS",
    "PATH_BY_ID",
    "PATH_IDS",
    "PATH_INDEX",
    "ROUTE_TABLE_SHA256",
    "compute_sensor_values",
    "fixed_neighbors",
    "path_edges",
    "path_nodes",
    "reflect_coordinate",
]
