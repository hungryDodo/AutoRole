"""Pure deterministic schedule generator for the frozen G2b mechanism task.

This module materializes only synthetic, in-memory schedules.  It deliberately has no
file, dataset, training, result-publication, network, or hardware entry point.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Final, Literal

import numpy as np

from autorole.experiment.g2b_persistent_fault_contract import (
    derive_stream_seed,
    reference_motion_step,
)
from autorole.experiment.g2b_persistent_fault_simulator_geometry import (
    CANONICAL_EDGES,
    EDGE_INDEX,
    GRAPH_SHA256,
    NODE_IDS,
    NODE_POSITIONS,
    PATH_BY_ID,
    PATH_IDS,
    PATH_INDEX,
    ROUTE_TABLE_SHA256,
    _canonical_edge,
    compute_sensor_values,
    fixed_neighbors,
    path_edges,
    path_nodes,
    reflect_coordinate,
)


CONTRACT_ID: Final = "g2b_actor_observable_persistent_fault_v1"
EPISODE_STEPS: Final = 256
FAULT_ONSET_STEP: Final = 64
MAX_RETRIES: Final = 2
FAULT_CLASSES: Final = (
    "no_fault",
    "persistent_sensor_dropout",
    "persistent_link_impairment",
)
FAULT_CLASS_PROBABILITIES: Final = (0.20, 0.40, 0.40)
SENSOR_FAULT_NODES: Final = (0, 1, 2, 3)
LINK_FAULT_EDGES: Final = ((1, 2), (2, 4), (1, 3), (3, 4))
FaultClass = Literal[
    "no_fault", "persistent_sensor_dropout", "persistent_link_impairment"
]


def _exact_int(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _readonly(array: object, *, dtype: np.dtype, name: str) -> np.ndarray:
    if not isinstance(array, np.ndarray) or array.dtype != dtype:
        raise ValueError(f"{name} must be an ndarray with dtype {dtype}")
    output = np.array(array, dtype=dtype, order="C", copy=True)
    immutable = np.frombuffer(output.tobytes(order="C"), dtype=dtype).reshape(output.shape)
    immutable.setflags(write=False)
    return immutable


def _hash_arrays(label: str, *arrays: np.ndarray) -> str:
    digest = sha256(label.encode("ascii") + b"\0")
    for array in arrays:
        little = np.ascontiguousarray(array).astype(array.dtype.newbyteorder("<"), copy=False)
        digest.update(json.dumps(list(little.shape), separators=(",", ":")).encode("ascii"))
        digest.update(b"\0" + little.dtype.str.encode("ascii") + b"\0")
        digest.update(little.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class EpisodeFault:
    fault_class: FaultClass
    target_node: int | None
    target_edge: tuple[int, int] | None
    onset_step: int = FAULT_ONSET_STEP

    def __post_init__(self) -> None:
        if self.fault_class not in FAULT_CLASSES:
            raise ValueError("unknown fault class")
        _exact_int(self.onset_step, "onset_step")
        if self.onset_step != FAULT_ONSET_STEP:
            raise ValueError("fault onset must remain at step 64")
        if self.fault_class == "no_fault":
            if self.target_node is not None or self.target_edge is not None:
                raise ValueError("no_fault cannot carry a target")
        elif self.fault_class == "persistent_sensor_dropout":
            if type(self.target_node) is not int or self.target_node not in SENSOR_FAULT_NODES:
                raise ValueError("sensor fault target is not eligible")
            if self.target_edge is not None:
                raise ValueError("sensor fault cannot carry an edge target")
        else:
            if self.target_node is not None or self.target_edge not in LINK_FAULT_EDGES:
                raise ValueError("link fault target is not eligible")

    def as_dict(self) -> dict[str, object]:
        return {
            "fault_class": self.fault_class,
            "target_node": self.target_node,
            "target_edge": list(self.target_edge) if self.target_edge is not None else None,
            "onset_step": self.onset_step,
            "persistent_until_episode_end": True,
        }


@dataclass(frozen=True)
class EpisodeSchedule:
    phase: Literal["preflight", "formal"]
    seed: int
    episode_id: int
    stream_seeds: tuple[tuple[str, int], ...]
    source_xy: np.ndarray
    source_heading: np.ndarray
    true_sensor_value: np.ndarray
    background_sensor_value: np.ndarray
    background_sensor_mask: np.ndarray
    sensor_value: np.ndarray
    sensor_mask: np.ndarray
    link_uniform: np.ndarray
    policy_uniform: np.ndarray
    fault: EpisodeFault
    scene_schedule_sha256: str
    fault_schedule_sha256: str
    link_schedule_sha256: str
    policy_schedule_sha256: str
    environment_schedule_sha256: str
    route_table_sha256: str = ROUTE_TABLE_SHA256
    graph_sha256: str = GRAPH_SHA256

    def __post_init__(self) -> None:
        for name, dtype in (
            ("source_xy", np.dtype("<f8")),
            ("source_heading", np.dtype("<f8")),
            ("true_sensor_value", np.dtype("<f8")),
            ("background_sensor_value", np.dtype("<f8")),
            ("background_sensor_mask", np.dtype("?")),
            ("sensor_value", np.dtype("<f8")),
            ("sensor_mask", np.dtype("?")),
            ("link_uniform", np.dtype("<f8")),
            ("policy_uniform", np.dtype("<f8")),
        ):
            object.__setattr__(
                self, name, _readonly(getattr(self, name), dtype=dtype, name=name)
            )
        if self.phase not in ("preflight", "formal"):
            raise ValueError("unknown schedule phase")
        _exact_int(self.seed, "seed")
        _exact_int(self.episode_id, "episode_id")
        if not isinstance(self.fault, EpisodeFault):
            raise ValueError("fault must be EpisodeFault")
        expected_stream_seeds = tuple(
            (
                name,
                derive_stream_seed(
                    CONTRACT_ID, self.phase, self.seed, self.episode_id, name
                ),
            )
            for name in ("scene", "noise", "mask", "fault", "link", "policy")
        )
        if self.stream_seeds != expected_stream_seeds:
            raise ValueError("keyed stream seed evidence mismatch")
        if self.source_xy.shape != (EPISODE_STEPS, 2):
            raise ValueError("source_xy shape changed")
        if self.source_heading.shape != (EPISODE_STEPS,):
            raise ValueError("source_heading shape changed")
        if self.sensor_value.shape != (EPISODE_STEPS, len(NODE_IDS), 2):
            raise ValueError("sensor_value shape changed")
        if self.true_sensor_value.shape != self.sensor_value.shape:
            raise ValueError("true_sensor_value shape changed")
        if self.background_sensor_value.shape != self.sensor_value.shape:
            raise ValueError("background_sensor_value shape changed")
        if self.background_sensor_mask.shape != self.sensor_mask.shape:
            raise ValueError("background_sensor_mask shape changed")
        if self.sensor_mask.shape != (EPISODE_STEPS, len(NODE_IDS)):
            raise ValueError("sensor_mask shape changed")
        if self.link_uniform.shape != (
            len(CANONICAL_EDGES), len(PATH_IDS), EPISODE_STEPS, MAX_RETRIES + 1
        ):
            raise ValueError("link_uniform shape changed")
        if self.policy_uniform.shape != (len(NODE_IDS), EPISODE_STEPS):
            raise ValueError("policy_uniform shape changed")
        for digest in (
            self.scene_schedule_sha256,
            self.fault_schedule_sha256,
            self.link_schedule_sha256,
            self.policy_schedule_sha256,
            self.environment_schedule_sha256,
            self.route_table_sha256,
            self.graph_sha256,
        ):
            if type(digest) is not str or len(digest) != 64:
                raise ValueError("schedule hashes must be SHA-256 hex strings")
        if not (
            np.isfinite(self.source_xy).all()
            and np.isfinite(self.source_heading).all()
            and np.isfinite(self.true_sensor_value).all()
            and np.isfinite(self.background_sensor_value).all()
            and np.isfinite(self.sensor_value).all()
            and np.isfinite(self.link_uniform).all()
            and np.isfinite(self.policy_uniform).all()
        ):
            raise ValueError("schedule arrays must be finite")
        if not ((0.0 <= self.source_xy).all() and (self.source_xy <= 1.0).all()):
            raise ValueError("source positions must remain within [0, 1]")
        if not (
            (-math.pi <= self.source_heading).all()
            and (self.source_heading < math.pi).all()
        ):
            raise ValueError("source headings must remain in [-pi, pi)")
        expected_mask = self.background_sensor_mask.copy()
        if self.fault.fault_class == "persistent_sensor_dropout":
            if self.fault.target_node is None:
                raise ValueError("validated sensor fault lost its target")
            expected_mask[FAULT_ONSET_STEP:, self.fault.target_node] = False
        expected_sensor = np.where(
            expected_mask[:, :, None], self.background_sensor_value, 0.0
        )
        if not np.array_equal(self.sensor_mask, expected_mask) or not np.array_equal(
            self.sensor_value, expected_sensor
        ):
            raise ValueError("realized sensor fault does not match the persistent fault schedule")
        scene_hash = _hash_arrays(
            "g2b.scene.v1",
            self.source_xy,
            self.source_heading,
            self.true_sensor_value,
            self.background_sensor_value,
            self.background_sensor_mask,
        )
        fault_hash = sha256(
            b"g2b.fault.v1\0"
            + json.dumps(
                self.fault.as_dict(), sort_keys=True, separators=(",", ":")
            ).encode("ascii")
        ).hexdigest()
        link_hash = _hash_arrays("g2b.link.v1", self.link_uniform)
        policy_hash = _hash_arrays("g2b.policy.v1", self.policy_uniform)
        environment_hash = sha256(
            (
                scene_hash
                + fault_hash
                + link_hash
                + policy_hash
                + GRAPH_SHA256
                + ROUTE_TABLE_SHA256
            ).encode("ascii")
        ).hexdigest()
        if (
            self.scene_schedule_sha256 != scene_hash
            or self.fault_schedule_sha256 != fault_hash
            or self.link_schedule_sha256 != link_hash
            or self.policy_schedule_sha256 != policy_hash
            or self.environment_schedule_sha256 != environment_hash
            or self.route_table_sha256 != ROUTE_TABLE_SHA256
            or self.graph_sha256 != GRAPH_SHA256
        ):
            raise ValueError("schedule array, fault, or route hash mismatch")

    @property
    def matched_schedule_identity(self) -> tuple[str, str, str, str, str, str]:
        return (
            self.scene_schedule_sha256,
            self.fault_schedule_sha256,
            self.link_schedule_sha256,
            self.policy_schedule_sha256,
            self.graph_sha256,
            self.route_table_sha256,
        )

    @property
    def common_counterfactual_identity(self) -> tuple[object, ...]:
        """Identity shared by faulted/no-fault recovery pairs.

        The fault stream seed remains part of the immutable keyed schedule evidence, but
        the realized fault digest does not: the counterfactual intentionally replaces
        only that realization.  Scene/noise/mask are jointly covered by the scene hash.
        """

        stream_seed = dict(self.stream_seeds)
        return (
            self.phase,
            self.seed,
            self.episode_id,
            stream_seed["scene"],
            stream_seed["noise"],
            stream_seed["mask"],
            stream_seed["link"],
            stream_seed["policy"],
            self.scene_schedule_sha256,
            self.link_schedule_sha256,
            self.policy_schedule_sha256,
            self.graph_sha256,
            self.route_table_sha256,
        )

    def sensor_at(self, step: int, node_id: int) -> tuple[tuple[float, float], bool]:
        time = _exact_int(step, "step")
        node = _exact_int(node_id, "node_id")
        if time >= EPISODE_STEPS or node not in NODE_IDS:
            raise ValueError("sensor index is outside the episode or graph")
        return tuple(float(value) for value in self.sensor_value[time, node]), bool(
            self.sensor_mask[time, node]
        )

    def delivery_probability(self, step: int, edge: tuple[int, int]) -> float:
        time = _exact_int(step, "step")
        canonical = _canonical_edge(edge)
        if time >= EPISODE_STEPS:
            raise ValueError("step is outside the episode")
        impaired = (
            self.fault.fault_class == "persistent_link_impairment"
            and time >= self.fault.onset_step
            and canonical == self.fault.target_edge
        )
        return 0.20 if impaired else 0.98

    def link_draw(
        self, path_id: str, step: int, hop_index: int, retry_index: int
    ) -> tuple[tuple[int, int], float]:
        time = _exact_int(step, "step")
        hop = _exact_int(hop_index, "hop_index")
        retry = _exact_int(retry_index, "retry_index")
        edges = path_edges(path_id)
        if time >= EPISODE_STEPS or hop >= len(edges) or retry > MAX_RETRIES:
            raise ValueError("link draw index is outside the frozen schedule")
        edge = _canonical_edge(edges[hop])
        return edge, float(
            self.link_uniform[EDGE_INDEX[edge], PATH_INDEX[path_id], time, retry]
        )


def _make_fault(rng: np.random.Generator) -> EpisodeFault:
    class_draw = float(rng.random())
    if class_draw < FAULT_CLASS_PROBABILITIES[0]:
        return EpisodeFault("no_fault", None, None)
    if class_draw < sum(FAULT_CLASS_PROBABILITIES[:2]):
        target = SENSOR_FAULT_NODES[int(rng.integers(0, len(SENSOR_FAULT_NODES)))]
        return EpisodeFault("persistent_sensor_dropout", target, None)
    target_edge = LINK_FAULT_EDGES[int(rng.integers(0, len(LINK_FAULT_EDGES)))]
    return EpisodeFault("persistent_link_impairment", None, target_edge)


def generate_episode_schedule(
    *, phase: Literal["preflight", "formal"], seed: int, episode_id: int
) -> EpisodeSchedule:
    """Generate one immutable schedule using all six disjoint frozen keyed streams."""

    if type(phase) is not str:
        raise ValueError("phase must be preflight or formal")
    seed = _exact_int(seed, "seed")
    episode_id = _exact_int(episode_id, "episode_id")
    streams = ("scene", "noise", "mask", "fault", "link", "policy")
    stream_seeds = tuple(
        (name, derive_stream_seed(CONTRACT_ID, phase, seed, episode_id, name))
        for name in streams
    )
    rngs = {
        name: np.random.Generator(np.random.PCG64DXSM(stream_seed))
        for name, stream_seed in stream_seeds
    }

    scene_rng = rngs["scene"]
    source_xy = np.empty((EPISODE_STEPS, 2), dtype=np.float64)
    source_heading = np.empty(EPISODE_STEPS, dtype=np.float64)
    source_xy[0] = scene_rng.uniform(0.0, 1.0, size=2)
    source_heading[0] = scene_rng.uniform(-math.pi, math.pi)
    for step in range(1, EPISODE_STEPS):
        x, y, heading = reference_motion_step(
            float(source_xy[step - 1, 0]),
            float(source_xy[step - 1, 1]),
            float(source_heading[step - 1]),
            float(scene_rng.standard_normal()),
        )
        source_xy[step] = (x, y)
        source_heading[step] = heading

    noise_node_major = rngs["noise"].standard_normal(
        (len(NODE_IDS), EPISODE_STEPS, 2)
    )
    noise_node_major[:, :, 0] *= 0.02
    noise_node_major[:, :, 1] *= math.pi / 180.0
    noise = np.transpose(noise_node_major, (1, 0, 2)).copy()
    background_mask = np.transpose(
        rngs["mask"].random((len(NODE_IDS), EPISODE_STEPS)) >= 0.02,
        (1, 0),
    ).copy()
    true_sensor, background_sensor = compute_sensor_values(
        source_xy,
        np.asarray(NODE_POSITIONS, dtype=np.float64),
        noise,
        background_mask,
    )
    mask = background_mask.copy()
    fault = _make_fault(rngs["fault"])
    if fault.fault_class == "persistent_sensor_dropout":
        if fault.target_node is None:
            raise RuntimeError("validated sensor fault lost its target")
        mask[FAULT_ONSET_STEP:, fault.target_node] = False
    sensor = np.where(mask[:, :, None], background_sensor, 0.0)

    link_uniform = rngs["link"].random(
        (len(CANONICAL_EDGES), len(PATH_IDS), EPISODE_STEPS, MAX_RETRIES + 1)
    )
    policy_uniform = rngs["policy"].random((len(NODE_IDS), EPISODE_STEPS))
    scene_hash = _hash_arrays(
        "g2b.scene.v1",
        source_xy,
        source_heading,
        true_sensor,
        background_sensor,
        background_mask,
    )
    fault_payload = json.dumps(
        fault.as_dict(), sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    fault_hash = sha256(b"g2b.fault.v1\0" + fault_payload).hexdigest()
    link_hash = _hash_arrays("g2b.link.v1", link_uniform)
    policy_hash = _hash_arrays("g2b.policy.v1", policy_uniform)
    environment_hash = sha256(
        (
            scene_hash
            + fault_hash
            + link_hash
            + policy_hash
            + GRAPH_SHA256
            + ROUTE_TABLE_SHA256
        ).encode("ascii")
    ).hexdigest()
    return EpisodeSchedule(
        phase=phase,
        seed=seed,
        episode_id=episode_id,
        stream_seeds=stream_seeds,
        source_xy=source_xy,
        source_heading=source_heading,
        true_sensor_value=true_sensor,
        background_sensor_value=background_sensor,
        background_sensor_mask=background_mask,
        sensor_value=sensor,
        sensor_mask=mask,
        link_uniform=link_uniform,
        policy_uniform=policy_uniform,
        fault=fault,
        scene_schedule_sha256=scene_hash,
        fault_schedule_sha256=fault_hash,
        link_schedule_sha256=link_hash,
        policy_schedule_sha256=policy_hash,
        environment_schedule_sha256=environment_hash,
    )


def build_no_fault_counterfactual(schedule: EpisodeSchedule) -> EpisodeSchedule:
    """Replace only the realized fault while preserving common random schedules."""

    if not isinstance(schedule, EpisodeSchedule):
        raise ValueError("counterfactual source must be an EpisodeSchedule")
    if schedule.fault.fault_class == "no_fault":
        raise ValueError("counterfactual source must contain a persistent fault")
    fault = EpisodeFault("no_fault", None, None)
    fault_payload = json.dumps(
        fault.as_dict(), sort_keys=True, separators=(",", ":")
    ).encode("ascii")
    fault_hash = sha256(b"g2b.fault.v1\0" + fault_payload).hexdigest()
    environment_hash = sha256(
        (
            schedule.scene_schedule_sha256
            + fault_hash
            + schedule.link_schedule_sha256
            + schedule.policy_schedule_sha256
            + schedule.graph_sha256
            + schedule.route_table_sha256
        ).encode("ascii")
    ).hexdigest()
    return EpisodeSchedule(
        phase=schedule.phase,
        seed=schedule.seed,
        episode_id=schedule.episode_id,
        stream_seeds=schedule.stream_seeds,
        source_xy=schedule.source_xy,
        source_heading=schedule.source_heading,
        true_sensor_value=schedule.true_sensor_value,
        background_sensor_value=schedule.background_sensor_value,
        background_sensor_mask=schedule.background_sensor_mask,
        sensor_value=schedule.background_sensor_value,
        sensor_mask=schedule.background_sensor_mask,
        link_uniform=schedule.link_uniform,
        policy_uniform=schedule.policy_uniform,
        fault=fault,
        scene_schedule_sha256=schedule.scene_schedule_sha256,
        fault_schedule_sha256=fault_hash,
        link_schedule_sha256=schedule.link_schedule_sha256,
        policy_schedule_sha256=schedule.policy_schedule_sha256,
        environment_schedule_sha256=environment_hash,
        route_table_sha256=schedule.route_table_sha256,
        graph_sha256=schedule.graph_sha256,
    )


__all__ = [
    "CANONICAL_EDGES",
    "CONTRACT_ID",
    "EDGE_INDEX",
    "EPISODE_STEPS",
    "EpisodeFault",
    "EpisodeSchedule",
    "FAULT_ONSET_STEP",
    "GRAPH_SHA256",
    "MAX_RETRIES",
    "NODE_POSITIONS",
    "PATH_IDS",
    "ROUTE_TABLE_SHA256",
    "build_no_fault_counterfactual",
    "compute_sensor_values",
    "fixed_neighbors",
    "generate_episode_schedule",
    "path_edges",
    "path_nodes",
    "reflect_coordinate",
]
