"""Immutable, prefix-stable energy-harvest regimes for causal episodes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np

from autorole.sim.physical_world import PhysicalWorld


_RESOURCE_NODE_DOMAIN = 0x52534E44


def _positive_integer(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _probability(value: object, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return result


def _node_rng(seed: int, node: int) -> np.random.Generator:
    if type(seed) is not int or seed < 0:
        raise ValueError("resource_seed must be a non-negative integer")
    if type(node) is not int or node < 0:
        raise ValueError("node must be a non-negative integer")
    encoded = json.dumps(
        {
            "schema": "autorole.persistent-resource-rng.v1",
            "seed": seed,
            "domain": _RESOURCE_NODE_DOMAIN,
            "node": node,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    words = np.frombuffer(hashlib.sha256(encoded).digest(), dtype="<u4")
    return np.random.default_rng(np.random.SeedSequence(words.tolist()))


def _immutable(values, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _document_sha(document: dict[str, object], *arrays: np.ndarray) -> str:
    digest = hashlib.sha256(
        json.dumps(
            document, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    )
    for values in arrays:
        array = np.ascontiguousarray(values)
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class PersistentResourceSpec:
    steps: int
    resource_seed: int
    cadence_steps: int = 8
    enabled: bool = True
    scarcity_probability: float = 0.65
    minimum_scarce_epochs: int = 2
    maximum_scarce_epochs: int = 5
    recovery_tail_epochs: int = 1
    normal_harvest_units: int = 4
    scarce_harvest_units: int = 1
    initial_battery_units: int = 32
    battery_capacity_units: int = 64

    def __post_init__(self) -> None:
        for name in (
            "steps",
            "cadence_steps",
            "minimum_scarce_epochs",
            "maximum_scarce_epochs",
            "recovery_tail_epochs",
            "normal_harvest_units",
            "scarce_harvest_units",
            "initial_battery_units",
            "battery_capacity_units",
        ):
            _positive_integer(getattr(self, name), name)
        if type(self.resource_seed) is not int or self.resource_seed < 0:
            raise ValueError("resource_seed must be a non-negative integer")
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be boolean")
        object.__setattr__(
            self,
            "scarcity_probability",
            _probability(self.scarcity_probability, "scarcity_probability"),
        )
        if self.steps % self.cadence_steps:
            raise ValueError("steps must be divisible by cadence_steps")
        epochs = self.steps // self.cadence_steps
        if not self.minimum_scarce_epochs <= self.maximum_scarce_epochs:
            raise ValueError("scarce epoch bounds are reversed")
        if self.maximum_scarce_epochs + self.recovery_tail_epochs >= epochs:
            raise ValueError("scarcity interval must leave prefix and recovery epochs")
        if self.scarce_harvest_units >= self.normal_harvest_units:
            raise ValueError("scarce harvest must be lower than normal harvest")
        if self.initial_battery_units > self.battery_capacity_units:
            raise ValueError("initial battery cannot exceed capacity")


@dataclass(frozen=True)
class PersistentResourceTape:
    spec: PersistentResourceSpec
    coordinate_sha256: str
    latent_scarce_epochs: np.ndarray
    scarce_epochs: np.ndarray
    harvest_units: np.ndarray
    latent_sha256: str
    tape_sha256: str

    def __post_init__(self) -> None:
        coordinate = _canonical_sha(self.coordinate_sha256, "coordinate_sha256")
        latent_sha = _canonical_sha(self.latent_sha256, "latent_sha256")
        tape_sha = _canonical_sha(self.tape_sha256, "tape_sha256")
        latent = _immutable(self.latent_scarce_epochs, np.bool_)
        scarce = _immutable(self.scarce_epochs, np.bool_)
        harvest = _immutable(self.harvest_units, np.int32)
        epochs = self.spec.steps // self.spec.cadence_steps
        if latent.shape != scarce.shape or latent.ndim != 2 or latent.shape[0] != epochs:
            raise ValueError("resource epoch arrays must have shape [epochs, nodes]")
        if harvest.shape != (self.spec.steps, latent.shape[1]):
            raise ValueError("harvest_units must have shape [steps, nodes]")
        expected_scarce = latent if self.spec.enabled else np.zeros_like(latent)
        if not np.array_equal(scarce, expected_scarce):
            raise ValueError("enabled state does not match the latent resource tape")
        expected_harvest = np.where(
            np.repeat(scarce, self.spec.cadence_steps, axis=0),
            self.spec.scarce_harvest_units,
            self.spec.normal_harvest_units,
        ).astype(np.int32)
        if not np.array_equal(harvest, expected_harvest):
            raise ValueError("harvest values do not match the resource regimes")
        latent_document = _resource_document(self.spec, coordinate, latent=True)
        document = _resource_document(self.spec, coordinate, latent=False)
        if latent_sha != _document_sha(latent_document, latent):
            raise ValueError("latent_sha256 does not match latent resource regimes")
        if tape_sha != _document_sha(document, latent, scarce, harvest):
            raise ValueError("tape_sha256 does not match resource tape contents")
        object.__setattr__(self, "coordinate_sha256", coordinate)
        object.__setattr__(self, "latent_sha256", latent_sha)
        object.__setattr__(self, "tape_sha256", tape_sha)
        object.__setattr__(self, "latent_scarce_epochs", latent)
        object.__setattr__(self, "scarce_epochs", scarce)
        object.__setattr__(self, "harvest_units", harvest)

    @property
    def node_count(self) -> int:
        return int(self.scarce_epochs.shape[1])

    def harvest_after_step(self, step: int) -> np.ndarray:
        if type(step) is not int or not 0 <= step < self.spec.steps:
            raise ValueError("step is outside the resource tape")
        return self.harvest_units[step].copy()

    def manifest(self) -> dict[str, object]:
        return {
            **_resource_document(self.spec, self.coordinate_sha256, latent=False),
            "latent_sha256": self.latent_sha256,
            "tape_sha256": self.tape_sha256,
            "epoch_shape": list(self.scarce_epochs.shape),
            "scarce_node_epochs": int(np.count_nonzero(self.scarce_epochs)),
        }


def _canonical_sha(value: object, name: str) -> str:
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


def _resource_document(
    spec: PersistentResourceSpec, coordinate_sha256: str, *, latent: bool
) -> dict[str, object]:
    values = asdict(spec)
    if latent:
        values.pop("enabled")
    return {
        "schema": (
            "autorole.persistent-resource-latent.v1"
            if latent
            else "autorole.persistent-resource-tape.v1"
        ),
        "physical_semantics": "shared_world_v1",
        "coordinate_sha256": coordinate_sha256,
        "node_streams": "node_id_keyed_prefix_stable",
        "actor_visibility": "battery_only_regime_hidden",
        "harvest_timing": "credited_after_step_for_next_step",
        "spec": values,
    }


def generate_persistent_resource_tape(
    world: PhysicalWorld, spec: PersistentResourceSpec
) -> PersistentResourceTape:
    if not isinstance(world, PhysicalWorld):
        raise TypeError("world must be PhysicalWorld")
    if not isinstance(spec, PersistentResourceSpec):
        raise TypeError("spec must be PersistentResourceSpec")
    epochs = spec.steps // spec.cadence_steps
    latent = np.zeros((epochs, world.spec.node_count), dtype=bool)
    for node in range(world.spec.node_count):
        rng = _node_rng(spec.resource_seed, node)
        if float(rng.random()) >= spec.scarcity_probability:
            continue
        duration = int(
            rng.integers(spec.minimum_scarce_epochs, spec.maximum_scarce_epochs + 1)
        )
        latest_start = epochs - spec.recovery_tail_epochs - duration
        start = int(rng.integers(1, latest_start + 1))
        latent[start : start + duration, node] = True
    scarce = latent if spec.enabled else np.zeros_like(latent)
    harvest = np.where(
        np.repeat(scarce, spec.cadence_steps, axis=0),
        spec.scarce_harvest_units,
        spec.normal_harvest_units,
    ).astype(np.int32)
    latent_document = _resource_document(spec, world.coordinate_sha256, latent=True)
    document = _resource_document(spec, world.coordinate_sha256, latent=False)
    return PersistentResourceTape(
        spec=spec,
        coordinate_sha256=world.coordinate_sha256,
        latent_scarce_epochs=latent,
        scarce_epochs=scarce,
        harvest_units=harvest,
        latent_sha256=_document_sha(latent_document, latent),
        tape_sha256=_document_sha(document, latent, scarce, harvest),
    )


__all__ = [
    "PersistentResourceSpec",
    "PersistentResourceTape",
    "generate_persistent_resource_tape",
]
