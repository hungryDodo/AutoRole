"""Immutable task tapes for persistent shared-geometry experiments.

This module deliberately stops at physical task truth.  It does not choose
actions, execute transport, or define an experimental roster.  Every random
stream is domain-separated, and every node-local stream is additionally keyed
by node id so adding nodes cannot change an existing node's tape.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np

from autorole.sim.physical_world import PhysicalWorld


_MOTION_DOMAIN = 0x4D4F544E
_AMPLITUDE_DOMAIN = 0x414D504C
_BACKGROUND_GLOBAL_DOMAIN = 0x4247474C
_BACKGROUND_NODE_DOMAIN = 0x42474E44
_REGION_MOTION_DOMAIN = 0x52474D54
_REGION_TIMING_DOMAIN = 0x5247544D


def _non_negative_integer(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _rng(seed: int, domain: int, *keys: int) -> np.random.Generator:
    value = _non_negative_integer(seed, "seed")
    key_values = [_non_negative_integer(key, "seed key") for key in keys]
    material = json.dumps(
        {
            "schema": "autorole.persistent-task-rng.v1",
            "seed": value,
            "domain": domain,
            "keys": key_values,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    words = np.frombuffer(hashlib.sha256(material).digest(), dtype="<u4")
    return np.random.default_rng(np.random.SeedSequence(words.tolist()))


def _immutable_array(values, dtype=None) -> np.ndarray:
    contiguous = np.ascontiguousarray(values, dtype=dtype)
    return np.frombuffer(contiguous.tobytes(), dtype=contiguous.dtype).reshape(
        contiguous.shape
    )


def _validate_sha256(value: str, name: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise ValueError(f"{name} must be a hexadecimal SHA-256")
    try:
        canonical = bytes.fromhex(text).hex()
    except ValueError as error:
        raise ValueError(f"{name} must be a hexadecimal SHA-256") from error
    if len(canonical) != 64:
        raise ValueError(f"{name} must be a hexadecimal SHA-256")
    return canonical


def _array_document_sha(document: dict[str, object], *arrays: np.ndarray) -> str:
    digest = hashlib.sha256(
        json.dumps(
            document, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    )
    for values in arrays:
        contiguous = np.ascontiguousarray(values)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype="<i8").tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _reflect(position: np.ndarray, velocity: np.ndarray, extent: np.ndarray) -> None:
    if not (
        np.isfinite(position).all()
        and np.isfinite(velocity).all()
        and np.isfinite(extent).all()
    ):
        raise ValueError("motion state and extent must be finite")
    low = 0.06 * extent
    high = 0.94 * extent
    for axis in range(2):
        if low[axis] <= position[axis] <= high[axis]:
            continue
        span = high[axis] - low[axis]
        phase = math.fmod(float(position[axis] - low[axis]), 2.0 * span)
        if phase < 0.0:
            phase += 2.0 * span
        if phase <= span:
            position[axis] = low[axis] + phase
        else:
            position[axis] = high[axis] - (phase - span)
            velocity[axis] = -velocity[axis]
    if not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise ValueError("reflection produced a non-finite motion state")


def _validate_world_scales(
    values: tuple[tuple[str, float], ...], *, upper_bound_m: float
) -> None:
    for name, value in values:
        if value > upper_bound_m:
            raise ValueError(f"{name} cannot exceed {upper_bound_m:g} m in this world")


@dataclass(frozen=True)
class SignedMultiEventSpec:
    steps: int
    event_seed: int
    background_seed: int
    event_count: int = 4
    event_sigma_m: float = 18.0
    velocity_std_m: float = 1.2
    velocity_noise_std_m: float = 0.18
    maximum_speed_m: float = 2.0
    background_decay: float = 0.97
    background_scale: float = 0.035

    def __post_init__(self) -> None:
        if type(self.steps) is not int or self.steps < 4:
            raise ValueError("steps must be an integer >= 4")
        _non_negative_integer(self.event_seed, "event_seed")
        _non_negative_integer(self.background_seed, "background_seed")
        if type(self.event_count) is not int or not 2 <= self.event_count <= 8:
            raise ValueError("event_count must be in [2, 8]")
        for name in (
            "event_sigma_m",
            "velocity_std_m",
            "velocity_noise_std_m",
            "maximum_speed_m",
            "background_scale",
        ):
            object.__setattr__(self, name, _positive_finite(getattr(self, name), name))
        if self.background_scale > 1.0:
            raise ValueError("background_scale cannot exceed the normalized field range")
        decay = float(self.background_decay)
        if not math.isfinite(decay) or not 0.0 < decay < 1.0:
            raise ValueError("background_decay must be in (0, 1)")
        object.__setattr__(self, "background_decay", decay)


@dataclass(frozen=True)
class SignedMultiEventTape:
    spec: SignedMultiEventSpec
    coordinate_sha256: str
    values: np.ndarray
    values_q7: np.ndarray
    event_centers_m: np.ndarray
    event_amplitudes: np.ndarray
    event_sigmas_m: np.ndarray
    backgrounds: np.ndarray
    tape_sha256: str

    def __post_init__(self) -> None:
        coordinate_sha = _validate_sha256(self.coordinate_sha256, "coordinate_sha256")
        tape_sha = _validate_sha256(self.tape_sha256, "tape_sha256")
        arrays = {
            "values": _immutable_array(self.values, np.float32),
            "values_q7": _immutable_array(self.values_q7, np.int8),
            "event_centers_m": _immutable_array(self.event_centers_m, np.float64),
            "event_amplitudes": _immutable_array(self.event_amplitudes, np.float64),
            "event_sigmas_m": _immutable_array(self.event_sigmas_m, np.float64),
            "backgrounds": _immutable_array(self.backgrounds, np.float64),
        }
        steps, nodes = arrays["values"].shape
        expected = (self.spec.steps, self.spec.event_count)
        if steps != self.spec.steps or arrays["values_q7"].shape != (steps, nodes):
            raise ValueError("signed field values have inconsistent shape")
        if arrays["event_centers_m"].shape != expected + (2,):
            raise ValueError("event_centers_m has inconsistent shape")
        if arrays["event_amplitudes"].shape != expected:
            raise ValueError("event_amplitudes has inconsistent shape")
        if arrays["event_sigmas_m"].shape != (self.spec.event_count,):
            raise ValueError("event_sigmas_m has inconsistent shape")
        if arrays["backgrounds"].shape != (steps, nodes):
            raise ValueError("backgrounds has inconsistent shape")
        if not all(np.isfinite(array).all() for array in arrays.values()):
            raise ValueError("signed field tape contains non-finite values")
        if np.any(arrays["values"] < -1.0) or np.any(arrays["values"] > 1.0):
            raise ValueError("signed field values must be in [-1, 1]")
        decoded_q7 = arrays["values_q7"].astype(np.float32) / np.float32(127.0)
        if not np.array_equal(arrays["values"], decoded_q7):
            raise ValueError("signed field values must exactly decode values_q7")
        if not (
            np.any(arrays["event_amplitudes"] < 0.0)
            and np.any(arrays["event_amplitudes"] > 0.0)
        ):
            raise ValueError("signed event amplitudes must include both signs")
        document = _signed_field_document(self.spec, coordinate_sha)
        expected_sha = _array_document_sha(document, *arrays.values())
        if tape_sha != expected_sha:
            raise ValueError("tape_sha256 does not match signed field contents")
        object.__setattr__(self, "coordinate_sha256", coordinate_sha)
        object.__setattr__(self, "tape_sha256", tape_sha)
        for name, array in arrays.items():
            object.__setattr__(self, name, array)

    def manifest(self) -> dict[str, object]:
        return {
            **_signed_field_document(self.spec, self.coordinate_sha256),
            "tape_sha256": self.tape_sha256,
            "value_shape": list(self.values.shape),
            "value_dtype": str(self.values.dtype),
            "q7_dtype": str(self.values_q7.dtype),
        }


def _signed_field_document(
    spec: SignedMultiEventSpec, coordinate_sha256: str
) -> dict[str, object]:
    return {
        "schema": "autorole.persistent-signed-multi-event-tape.v1",
        "physical_semantics": "shared_world_v1",
        "coordinate_sha256": coordinate_sha256,
        "normalization": "pointwise_clip_no_cross_node_centering",
        "spec": asdict(spec),
    }


def generate_signed_multi_event_tape(
    world: PhysicalWorld, spec: SignedMultiEventSpec
) -> SignedMultiEventTape:
    if not isinstance(world, PhysicalWorld):
        raise TypeError("world must be PhysicalWorld")
    if not isinstance(spec, SignedMultiEventSpec):
        raise TypeError("spec must be SignedMultiEventSpec")
    extent = np.asarray(world.spec.extent_m, dtype=np.float64)
    world_diagonal = math.hypot(float(extent[0]), float(extent[1]))
    _validate_world_scales(
        (
            ("velocity_std_m", spec.velocity_std_m),
            ("velocity_noise_std_m", spec.velocity_noise_std_m),
            ("maximum_speed_m", spec.maximum_speed_m),
        ),
        upper_bound_m=0.88 * float(np.min(extent)),
    )
    _validate_world_scales(
        (("event_sigma_m", spec.event_sigma_m),),
        upper_bound_m=world_diagonal,
    )
    centers = np.empty((spec.steps, spec.event_count, 2), dtype=np.float64)
    amplitudes = np.empty((spec.steps, spec.event_count), dtype=np.float64)
    sigmas = np.linspace(0.82, 1.18, spec.event_count) * spec.event_sigma_m
    components = np.zeros((spec.steps, world.spec.node_count), dtype=np.float64)
    for event in range(spec.event_count):
        motion_rng = _rng(spec.event_seed, _MOTION_DOMAIN, event)
        amplitude_rng = _rng(spec.event_seed, _AMPLITUDE_DOMAIN, event)
        angle = 2.0 * math.pi * event / spec.event_count + math.pi / 4.0
        center = (0.5 + 0.29 * np.asarray((math.cos(angle), math.sin(angle)))) * extent
        center += motion_rng.uniform(-0.025, 0.025, size=2) * extent
        velocity = motion_rng.normal(0.0, spec.velocity_std_m, size=2)
        base = float(amplitude_rng.uniform(0.58, 0.78))
        phase = float(amplitude_rng.uniform(0.0, 2.0 * math.pi))
        sign = 1.0 if event % 2 == 0 else -1.0
        for step in range(spec.steps):
            velocity = 0.94 * velocity + motion_rng.normal(
                0.0, spec.velocity_noise_std_m, size=2
            )
            speed = math.hypot(float(velocity[0]), float(velocity[1]))
            if speed > spec.maximum_speed_m:
                velocity *= spec.maximum_speed_m / speed
            center += velocity
            _reflect(center, velocity, extent)
            magnitude = base * (1.0 + 0.18 * math.sin(2.0 * math.pi * step / 41.0 + phase))
            centers[step, event] = center
            amplitudes[step, event] = sign * magnitude
            delta = world.positions_m - center
            distance = np.hypot(delta[:, 0], delta[:, 1])
            with np.errstate(over="ignore"):
                components[step] += sign * magnitude * np.exp(
                    -0.5 * np.square(distance / sigmas[event])
                )

    global_rng = _rng(spec.background_seed, _BACKGROUND_GLOBAL_DOMAIN)
    basis_centers = global_rng.uniform((0.1, 0.1), (0.9, 0.9), size=(3, 2)) * extent
    basis_widths = global_rng.uniform(0.22, 0.38, size=3) * world_diagonal
    basis = np.stack(
        [
            np.exp(
                -0.5
                * np.square(
                    np.hypot(
                        world.positions_m[:, 0] - center[0],
                        world.positions_m[:, 1] - center[1],
                    )
                    / width
                )
            )
            for center, width in zip(basis_centers, basis_widths)
        ],
        axis=0,
    )
    coefficients = global_rng.normal(0.0, spec.background_scale, size=3)
    node_state = np.asarray(
        [
            _rng(spec.background_seed, _BACKGROUND_NODE_DOMAIN, node).normal(
                0.0, spec.background_scale / 3.0
            )
            for node in range(world.spec.node_count)
        ]
    )
    node_rngs = [
        _rng(spec.background_seed, _BACKGROUND_NODE_DOMAIN, node, 1)
        for node in range(world.spec.node_count)
    ]
    backgrounds = np.empty_like(components)
    for step in range(spec.steps):
        coefficients = spec.background_decay * coefficients + global_rng.normal(
            0.0, spec.background_scale * 0.25, size=3
        )
        node_state = spec.background_decay * node_state + np.asarray(
            [rng.normal(0.0, spec.background_scale * 0.08) for rng in node_rngs]
        )
        backgrounds[step] = np.sum(coefficients[:, None] * basis, axis=0) + node_state
    latent = np.clip(components + backgrounds, -1.0, 1.0)
    values_q7 = np.rint(latent * 127.0).astype(np.int8)
    values = values_q7.astype(np.float32) / np.float32(127.0)
    arrays = (values, values_q7, centers, amplitudes, sigmas, backgrounds)
    document = _signed_field_document(spec, world.coordinate_sha256)
    return SignedMultiEventTape(
        spec=spec,
        coordinate_sha256=world.coordinate_sha256,
        values=values,
        values_q7=values_q7,
        event_centers_m=centers,
        event_amplitudes=amplitudes,
        event_sigmas_m=sigmas,
        backgrounds=backgrounds,
        tape_sha256=_array_document_sha(document, *arrays),
    )


@dataclass(frozen=True)
class EventRegionSpec:
    steps: int
    event_seed: int
    region_radius_m: float = 24.0
    event_sigma_m: float = 15.0
    velocity_std_m: float = 0.8
    maximum_speed_m: float = 1.5

    def __post_init__(self) -> None:
        if type(self.steps) is not int or self.steps < 4:
            raise ValueError("steps must be an integer >= 4")
        _non_negative_integer(self.event_seed, "event_seed")
        for name in (
            "region_radius_m",
            "event_sigma_m",
            "velocity_std_m",
            "maximum_speed_m",
        ):
            object.__setattr__(self, name, _positive_finite(getattr(self, name), name))


@dataclass(frozen=True)
class EventRegionTape:
    spec: EventRegionSpec
    coordinate_sha256: str
    event_active: np.ndarray
    center_valid: np.ndarray
    event_centers_m: np.ndarray
    event_region: np.ndarray
    signal: np.ndarray
    signal_q7: np.ndarray
    tape_sha256: str

    def __post_init__(self) -> None:
        coordinate_sha = _validate_sha256(self.coordinate_sha256, "coordinate_sha256")
        tape_sha = _validate_sha256(self.tape_sha256, "tape_sha256")
        arrays = {
            "event_active": _immutable_array(self.event_active, np.bool_),
            "center_valid": _immutable_array(self.center_valid, np.bool_),
            "event_centers_m": _immutable_array(self.event_centers_m, np.float64),
            "event_region": _immutable_array(self.event_region, np.bool_),
            "signal": _immutable_array(self.signal, np.float32),
            "signal_q7": _immutable_array(self.signal_q7, np.int8),
        }
        steps = self.spec.steps
        if arrays["event_active"].shape != (steps,) or arrays["center_valid"].shape != (steps,):
            raise ValueError("event activity arrays have inconsistent shape")
        if arrays["event_centers_m"].shape != (steps, 2):
            raise ValueError("event_centers_m has inconsistent shape")
        if arrays["event_region"].ndim != 2:
            raise ValueError("event_region must have shape [steps, nodes]")
        nodes = arrays["event_region"].shape[1]
        if arrays["event_region"].shape != (steps, nodes):
            raise ValueError("event_region has inconsistent shape")
        if arrays["signal"].shape != (steps, nodes) or arrays["signal_q7"].shape != (steps, nodes):
            raise ValueError("event signal arrays have inconsistent shape")
        if not np.isfinite(arrays["event_centers_m"]).all() or not np.isfinite(arrays["signal"]).all():
            raise ValueError("event region tape contains non-finite values")
        if not np.array_equal(arrays["event_active"], arrays["center_valid"]):
            raise ValueError("center_valid must equal event_active")
        active_steps = np.flatnonzero(arrays["event_active"])
        if (
            active_steps.size == 0
            or active_steps[0] == 0
            or active_steps[-1] == steps - 1
            or np.any(np.diff(active_steps) != 1)
        ):
            raise ValueError("event activity must be one interior contiguous interval")
        absent = ~arrays["event_active"]
        if (
            np.any(arrays["event_region"][absent])
            or np.any(arrays["signal"][absent])
            or np.any(arrays["signal_q7"][absent])
        ):
            raise ValueError("event truth must be zero while the event is absent")
        if np.any(arrays["signal"] < 0.0) or np.any(arrays["signal"] > 1.0):
            raise ValueError("event signal must be in [0, 1]")
        document = _event_region_document(self.spec, coordinate_sha)
        if tape_sha != _array_document_sha(document, *arrays.values()):
            raise ValueError("tape_sha256 does not match event region contents")
        object.__setattr__(self, "coordinate_sha256", coordinate_sha)
        object.__setattr__(self, "tape_sha256", tape_sha)
        for name, array in arrays.items():
            object.__setattr__(self, name, array)

    def manifest(self) -> dict[str, object]:
        active_steps = np.flatnonzero(self.event_active)
        return {
            **_event_region_document(self.spec, self.coordinate_sha256),
            "tape_sha256": self.tape_sha256,
            "event_region_shape": list(self.event_region.shape),
            "active_steps": int(np.count_nonzero(self.event_active)),
            "active_start_step": int(active_steps[0]),
            "active_stop_step_exclusive": int(active_steps[-1]) + 1,
        }


def _event_region_document(
    spec: EventRegionSpec, coordinate_sha256: str
) -> dict[str, object]:
    return {
        "schema": "autorole.persistent-event-region-tape.v1",
        "physical_semantics": "shared_world_v1",
        "coordinate_sha256": coordinate_sha256,
        "absent_center_encoding": "finite_path_plus_center_valid_false",
        "activation_schedule": (
            "seeded_single_contiguous_interval_with_absent_prefix_and_suffix"
        ),
        "activation_seed_domain": "REGION_TIMING_V1",
        "spec": asdict(spec),
    }


def generate_event_region_tape(
    world: PhysicalWorld, spec: EventRegionSpec
) -> EventRegionTape:
    if not isinstance(world, PhysicalWorld):
        raise TypeError("world must be PhysicalWorld")
    if not isinstance(spec, EventRegionSpec):
        raise TypeError("spec must be EventRegionSpec")
    extent = np.asarray(world.spec.extent_m, dtype=np.float64)
    world_diagonal = math.hypot(float(extent[0]), float(extent[1]))
    _validate_world_scales(
        (
            ("velocity_std_m", spec.velocity_std_m),
            ("maximum_speed_m", spec.maximum_speed_m),
        ),
        upper_bound_m=0.88 * float(np.min(extent)),
    )
    _validate_world_scales(
        (
            ("region_radius_m", spec.region_radius_m),
            ("event_sigma_m", spec.event_sigma_m),
        ),
        upper_bound_m=world_diagonal,
    )
    rng = _rng(spec.event_seed, _REGION_MOTION_DOMAIN)
    center = (np.asarray((0.5, 0.5)) + rng.uniform(-0.02, 0.02, size=2)) * extent
    velocity = rng.normal(0.0, spec.velocity_std_m, size=2)
    centers = np.empty((spec.steps, 2), dtype=np.float64)
    for step in range(spec.steps):
        velocity = 0.95 * velocity + rng.normal(0.0, 0.12, size=2)
        speed = math.hypot(float(velocity[0]), float(velocity[1]))
        if speed > spec.maximum_speed_m:
            velocity *= spec.maximum_speed_m / speed
        center += velocity
        _reflect(center, velocity, extent)
        centers[step] = center
    timing_rng = _rng(spec.event_seed, _REGION_TIMING_DOMAIN)
    minimum_duration = max(1, spec.steps // 3)
    maximum_duration = min(spec.steps - 2, max(minimum_duration, 2 * spec.steps // 3))
    duration = int(timing_rng.integers(minimum_duration, maximum_duration + 1))
    start = int(timing_rng.integers(1, spec.steps - duration))
    stop = start + duration
    active = np.zeros(spec.steps, dtype=bool)
    active[start:stop] = True
    delta = centers[:, None, :] - world.positions_m[None, :, :]
    distance = np.hypot(delta[:, :, 0], delta[:, :, 1])
    region = (distance <= spec.region_radius_m) & active[:, None]
    with np.errstate(over="ignore"):
        signal = (
            np.exp(-0.5 * np.square(distance / spec.event_sigma_m))
            * active[:, None]
        )
    signal_q7 = np.rint(np.clip(signal, 0.0, 1.0) * 127.0).astype(np.int8)
    arrays = (active, active, centers, region, signal.astype(np.float32), signal_q7)
    document = _event_region_document(spec, world.coordinate_sha256)
    return EventRegionTape(
        spec=spec,
        coordinate_sha256=world.coordinate_sha256,
        event_active=active,
        center_valid=active,
        event_centers_m=centers,
        event_region=region,
        signal=signal,
        signal_q7=signal_q7,
        tape_sha256=_array_document_sha(document, *arrays),
    )


__all__ = [
    "EventRegionSpec",
    "EventRegionTape",
    "SignedMultiEventSpec",
    "SignedMultiEventTape",
    "generate_event_region_tape",
    "generate_signed_multi_event_tape",
]
