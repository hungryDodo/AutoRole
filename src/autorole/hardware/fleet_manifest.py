"""Strict, versioned host-side manifests for future fleet updates."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import yaml

from autorole.hardware.fleet_artifact import mcuboot_image_sha256


FLEET_SCHEMA = "autorole.fleet.v1"
UPDATE_SCHEMA = "autorole.fleet-update.v2"
TRANSPORT_CAPABILITIES = ("wired_usb_dfu", "ble_smp", "mesh_blob")
MAX_BATCH_SIZE = 5

_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_TRANSPORT_ORDER = {name: index for index, name in enumerate(TRANSPORT_CAPABILITIES)}


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects ambiguous duplicate mapping keys."""

    def construct_mapping(self, node, deep: bool = False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in result
            except TypeError as exc:
                raise ValueError("manifest mapping keys must be scalar and hashable") from exc
            if duplicate:
                raise ValueError(f"manifest contains duplicate YAML key: {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping")
    return dict(value)


def _records(value: Any, context: str) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{context} must be a list")
    return [_mapping(item, f"{context}[{index}]") for index, item in enumerate(value)]


def _keys(
    value: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] = frozenset(),
    context: str,
) -> None:
    missing = required.difference(value)
    unknown = set(value).difference(required | optional)
    if missing:
        raise ValueError(f"{context} is missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{context} has unknown fields: {sorted(unknown)}")


def _text(value: Any, field: str) -> str:
    if value is None or isinstance(value, (bool, float, dict, list, tuple)):
        raise ValueError(f"{field} must be a non-empty scalar")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field} must be a non-empty scalar")
    return text


def _positive_integer(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _sha256(value: Any, field: str) -> str:
    digest = _text(value, field).lower()
    if _SHA256.fullmatch(digest) is None:
        raise ValueError(f"{field} must be a 64-character SHA-256 digest")
    return digest


def _transports(value: Any, field: str, *, preserve_order: bool) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field} must be a non-empty list")
    transports = tuple(_text(item, field) for item in value)
    if not transports:
        raise ValueError(f"{field} must be a non-empty list")
    unknown = set(transports).difference(TRANSPORT_CAPABILITIES)
    if unknown:
        raise ValueError(f"{field} contains unsupported transports: {sorted(unknown)}")
    if len(set(transports)) != len(transports):
        raise ValueError(f"{field} contains duplicate transports")
    if preserve_order:
        return transports
    return tuple(sorted(transports, key=_TRANSPORT_ORDER.__getitem__))


def node_sort_key(node_id: str) -> tuple[int, int | str, str]:
    if node_id.isdecimal():
        return (0, int(node_id), node_id)
    return (1, node_id, node_id)


def _load_yaml_mapping(path: str | Path, context: str) -> tuple[Path, dict[str, Any]]:
    source = Path(path).resolve()
    raw = yaml.load(source.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    return source, _mapping(raw, context)


@dataclass(frozen=True)
class FleetNode:
    node_id: str
    hardware_uid: str
    current_image_sha256: str
    transport_capabilities: tuple[str, ...]
    probe_serial: str | None = None
    # Host artifact bytes and an MCUboot image digest are different values.  The
    # optional field preserves v1 manifests for the host-only simulator.
    current_mcuboot_image_sha256: str | None = None

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "node_id": self.node_id,
            "hardware_uid": self.hardware_uid,
            "current_image_sha256": self.current_image_sha256,
            "transport_capabilities": list(self.transport_capabilities),
        }
        if self.probe_serial is not None:
            result["probe_serial"] = self.probe_serial
        if self.current_mcuboot_image_sha256 is not None:
            result["current_mcuboot_image_sha256"] = self.current_mcuboot_image_sha256
        return result


@dataclass(frozen=True)
class FleetManifest:
    fleet_id: str
    revision: int
    nodes: tuple[FleetNode, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": FLEET_SCHEMA,
            "fleet_id": self.fleet_id,
            "revision": self.revision,
            "nodes": [node.as_dict() for node in self.nodes],
        }

    @property
    def manifest_sha256(self) -> str:
        return canonical_sha256(self.as_dict())


@dataclass(frozen=True)
class ImageArtifact:
    image_id: str
    version: str
    artifact_path: str
    resolved_path: Path
    sha256: str
    size_bytes: int
    mcuboot_image_sha256: str | None = None

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "image_id": self.image_id,
            "version": self.version,
            "artifact_path": self.artifact_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }
        if self.mcuboot_image_sha256 is not None:
            result["mcuboot_image_sha256"] = self.mcuboot_image_sha256
        return result


@dataclass(frozen=True)
class TargetAssignment:
    node_id: str
    hardware_uid: str
    expected_current_image_sha256: str
    image_id: str
    rollback_image_id: str
    expected_current_mcuboot_image_sha256: str | None = None

    def as_dict(self) -> dict[str, str]:
        result = {
            "node_id": self.node_id,
            "hardware_uid": self.hardware_uid,
            "expected_current_image_sha256": self.expected_current_image_sha256,
            "image_id": self.image_id,
            "rollback_image_id": self.rollback_image_id,
        }
        if self.expected_current_mcuboot_image_sha256 is not None:
            result["expected_current_mcuboot_image_sha256"] = (
                self.expected_current_mcuboot_image_sha256
            )
        return result


@dataclass(frozen=True)
class RolloutPolicy:
    batch_size: int
    transport_preference: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "canary_size": 1,
            "transport_preference": list(self.transport_preference),
            "require_test_boot": True,
            "require_self_test": True,
            "require_confirmation": True,
            "rollback_on_failure": True,
            "halt_on_failure": True,
        }


@dataclass(frozen=True)
class UpdateManifest:
    update_id: str
    revision: int
    fleet_id: str
    fleet_revision: int
    images: tuple[ImageArtifact, ...]
    targets: tuple[TargetAssignment, ...]
    rollout: RolloutPolicy

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": UPDATE_SCHEMA,
            "update_id": self.update_id,
            "revision": self.revision,
            "fleet_id": self.fleet_id,
            "fleet_revision": self.fleet_revision,
            "images": [image.as_dict() for image in self.images],
            "targets": [target.as_dict() for target in self.targets],
            "rollout": self.rollout.as_dict(),
        }

    @property
    def manifest_sha256(self) -> str:
        return canonical_sha256(self.as_dict())


def load_fleet_manifest(path: str | Path) -> FleetManifest:
    _, raw = _load_yaml_mapping(path, "fleet manifest")
    _keys(
        raw,
        required={"schema", "fleet_id", "revision", "nodes"},
        context="fleet manifest",
    )
    if raw["schema"] != FLEET_SCHEMA:
        raise ValueError(f"unsupported fleet schema: {raw['schema']!r}")
    nodes = []
    for index, record in enumerate(_records(raw["nodes"], "fleet nodes")):
        context = f"fleet nodes[{index}]"
        _keys(
            record,
            required={
                "node_id",
                "hardware_uid",
                "current_image_sha256",
                "transport_capabilities",
            },
            optional={"probe_serial", "current_mcuboot_image_sha256"},
            context=context,
        )
        nodes.append(
            FleetNode(
                node_id=_text(record["node_id"], f"{context}.node_id"),
                hardware_uid=_text(record["hardware_uid"], f"{context}.hardware_uid"),
                current_image_sha256=_sha256(
                    record["current_image_sha256"],
                    f"{context}.current_image_sha256",
                ),
                transport_capabilities=_transports(
                    record["transport_capabilities"],
                    f"{context}.transport_capabilities",
                    preserve_order=False,
                ),
                probe_serial=(
                    _text(record["probe_serial"], f"{context}.probe_serial")
                    if "probe_serial" in record
                    else None
                ),
                current_mcuboot_image_sha256=(
                    _sha256(
                        record["current_mcuboot_image_sha256"],
                        f"{context}.current_mcuboot_image_sha256",
                    )
                    if "current_mcuboot_image_sha256" in record
                    else None
                ),
            )
        )
    if not nodes:
        raise ValueError("fleet manifest requires at least one node")
    for field, values in (
        ("node_id", [node.node_id for node in nodes]),
        ("hardware_uid", [node.hardware_uid for node in nodes]),
        ("probe_serial", [node.probe_serial for node in nodes if node.probe_serial]),
    ):
        if len(values) != len(set(values)):
            raise ValueError(f"fleet manifest contains duplicate {field}")
    return FleetManifest(
        fleet_id=_text(raw["fleet_id"], "fleet_id"),
        revision=_positive_integer(raw["revision"], "fleet revision"),
        nodes=tuple(sorted(nodes, key=lambda node: node_sort_key(node.node_id))),
    )


def _load_rollout_policy(raw: Any) -> RolloutPolicy:
    record = _mapping(raw, "rollout policy")
    gate_fields = {
        "require_test_boot",
        "require_self_test",
        "require_confirmation",
        "rollback_on_failure",
        "halt_on_failure",
    }
    _keys(
        record,
        required={"batch_size", "canary_size", "transport_preference", *gate_fields},
        context="rollout policy",
    )
    batch_size = _positive_integer(record["batch_size"], "rollout.batch_size")
    if batch_size > MAX_BATCH_SIZE:
        raise ValueError(f"rollout.batch_size exceeds fail-closed cap {MAX_BATCH_SIZE}")
    if _positive_integer(record["canary_size"], "rollout.canary_size") != 1:
        raise ValueError("rollout.canary_size must be exactly 1")
    disabled = sorted(field for field in gate_fields if record[field] is not True)
    if disabled:
        raise ValueError(f"fail-closed rollout gates must be true: {disabled}")
    return RolloutPolicy(
        batch_size=batch_size,
        transport_preference=_transports(
            record["transport_preference"],
            "rollout.transport_preference",
            preserve_order=True,
        ),
    )


def load_update_manifest(path: str | Path) -> UpdateManifest:
    source, raw = _load_yaml_mapping(path, "update manifest")
    _keys(
        raw,
        required={
            "schema",
            "update_id",
            "revision",
            "fleet_id",
            "fleet_revision",
            "images",
            "targets",
            "rollout",
        },
        context="update manifest",
    )
    if raw["schema"] != UPDATE_SCHEMA:
        raise ValueError(f"unsupported update schema: {raw['schema']!r}")
    images = []
    for index, record in enumerate(_records(raw["images"], "update images")):
        context = f"update images[{index}]"
        _keys(
            record,
            required={"image_id", "version", "artifact_path", "sha256", "size_bytes"},
            optional={"mcuboot_image_sha256"},
            context=context,
        )
        declared_path = _text(record["artifact_path"], f"{context}.artifact_path")
        artifact = (source.parent / declared_path).resolve()
        if not artifact.is_file():
            raise ValueError(f"{context}.artifact_path is not a regular file: {declared_path}")
        declared_hash = _sha256(record["sha256"], f"{context}.sha256")
        if _file_sha256(artifact) != declared_hash:
            raise ValueError(f"{context} artifact SHA-256 does not match manifest")
        size_bytes = _positive_integer(record["size_bytes"], f"{context}.size_bytes")
        if artifact.stat().st_size != size_bytes:
            raise ValueError(f"{context} artifact size does not match manifest")
        declared_mcuboot = (
            _sha256(
                record["mcuboot_image_sha256"],
                f"{context}.mcuboot_image_sha256",
            )
            if "mcuboot_image_sha256" in record
            else None
        )
        if declared_mcuboot is not None:
            derived_mcuboot = mcuboot_image_sha256(artifact)
            if derived_mcuboot != declared_mcuboot:
                raise ValueError(
                    f"{context} MCUboot image SHA-256 does not match signed artifact"
                )
        images.append(
            ImageArtifact(
                image_id=_text(record["image_id"], f"{context}.image_id"),
                version=_text(record["version"], f"{context}.version"),
                artifact_path=declared_path,
                resolved_path=artifact,
                sha256=declared_hash,
                size_bytes=size_bytes,
                mcuboot_image_sha256=declared_mcuboot,
            )
        )
    if not images:
        raise ValueError("update manifest requires at least one image")
    if len({image.image_id for image in images}) != len(images):
        raise ValueError("update manifest contains duplicate image_id")

    targets = []
    for index, record in enumerate(_records(raw["targets"], "update targets")):
        context = f"update targets[{index}]"
        _keys(
            record,
            required={
                "node_id",
                "hardware_uid",
                "expected_current_image_sha256",
                "image_id",
                "rollback_image_id",
            },
            optional={"expected_current_mcuboot_image_sha256"},
            context=context,
        )
        targets.append(
            TargetAssignment(
                node_id=_text(record["node_id"], f"{context}.node_id"),
                hardware_uid=_text(record["hardware_uid"], f"{context}.hardware_uid"),
                expected_current_image_sha256=_sha256(
                    record["expected_current_image_sha256"],
                    f"{context}.expected_current_image_sha256",
                ),
                image_id=_text(record["image_id"], f"{context}.image_id"),
                rollback_image_id=_text(
                    record["rollback_image_id"], f"{context}.rollback_image_id"
                ),
                expected_current_mcuboot_image_sha256=(
                    _sha256(
                        record["expected_current_mcuboot_image_sha256"],
                        f"{context}.expected_current_mcuboot_image_sha256",
                    )
                    if "expected_current_mcuboot_image_sha256" in record
                    else None
                ),
            )
        )
    if not targets:
        raise ValueError("update manifest requires at least one target")
    if len({target.node_id for target in targets}) != len(targets):
        raise ValueError("update manifest contains duplicate target node_id")
    known_images = {image.image_id for image in images}
    referenced_images = {
        image_id
        for target in targets
        for image_id in (target.image_id, target.rollback_image_id)
    }
    missing_images = sorted(referenced_images - known_images)
    if missing_images:
        raise ValueError(f"update targets reference unknown images: {missing_images}")
    return UpdateManifest(
        update_id=_text(raw["update_id"], "update_id"),
        revision=_positive_integer(raw["revision"], "update revision"),
        fleet_id=_text(raw["fleet_id"], "update fleet_id"),
        fleet_revision=_positive_integer(raw["fleet_revision"], "update fleet_revision"),
        images=tuple(sorted(images, key=lambda image: image.image_id)),
        targets=tuple(sorted(targets, key=lambda target: node_sort_key(target.node_id))),
        rollout=_load_rollout_policy(raw["rollout"]),
    )


def verify_update_artifacts(update: UpdateManifest) -> None:
    """Recheck immutable artifacts immediately before a plan or future execution."""

    for image in update.images:
        if not image.resolved_path.is_file():
            raise ValueError(f"update artifact disappeared: {image.artifact_path}")
        if image.resolved_path.stat().st_size != image.size_bytes:
            raise ValueError(f"update artifact size changed: {image.artifact_path}")
        if _file_sha256(image.resolved_path) != image.sha256:
            raise ValueError(f"update artifact SHA-256 changed: {image.artifact_path}")


__all__ = [
    "FLEET_SCHEMA",
    "MAX_BATCH_SIZE",
    "TRANSPORT_CAPABILITIES",
    "UPDATE_SCHEMA",
    "FleetManifest",
    "FleetNode",
    "ImageArtifact",
    "RolloutPolicy",
    "TargetAssignment",
    "UpdateManifest",
    "canonical_sha256",
    "load_fleet_manifest",
    "load_update_manifest",
    "node_sort_key",
    "verify_update_artifacts",
]
