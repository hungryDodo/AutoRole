"""Observable train/validation cycles for the bounded N0 UCI proxy screen.

The pinned NPZ is traversed sequentially.  Only train/validation ``x`` and
``mask`` rows are decoded into NumPy arrays.  Test bytes are consumed solely so
the compressed members reach EOF/CRC validation; their values are never decoded,
selected, summarized, normalized, or returned.  Label members are never opened.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from typing import Any, BinaryIO, Iterator, Mapping
from zipfile import BadZipFile, ZipFile

import numpy as np

from autorole.data.n1_anchor_manifests import (
    PROJECT_DATA_ROOT,
    build_source_manifest,
    build_split_manifest,
    build_static_graph_manifest,
    canonical_sha256,
)
from autorole.data.n1_anchor_provenance import _normalization_evidence, _uci_spans


_DATASET = "uci_hydraulic_ps1"
_PREPARED_SHAPE = (132300, 6, 1)
_NPZ_MEMBERS = (
    "x.npy", "mask.npy", "timestamps.npy", "node_ids.npy", "channel_names.npy",
    "label__event.npy", "label__cooler_condition.npy", "label__valve_condition.npy",
    "label__pump_leakage.npy", "label__accumulator_pressure.npy", "label__stable_flag.npy",
)
_EXPECTED_PINS = {
    "source_manifest_sha256": "e3dc56dec50613bb24e52223e2e447b9dae261b30a5fb03c7823114a9dc19c05",
    "split_manifest_sha256": "c880b664f244db345c8bc3de3223daac239e03e9e57878f2b30615e3d764ad2d",
    "graph_manifest_sha256": "8526657ffa17db61a710a9e03b3c3eb25bb4bf89f47953ccce24bb8554ca198d",
    "normalization_manifest_sha256": "562e2f7c4c5804c6699db52c1ffa5d99e9fd43877bfc9acca038e27f32875d97",
    "anchor_bundle_sha256": "5573053b3d070dea5610d18139c790a82c690a7a68922aef67c50c3e11b27677",
    "prepared_data_sha256": "677db02b9f5146939c758e674bbca829631f56c6f7672c68c8dc1a10d9581970",
    "prepared_metadata_sha256": "2e8292568237ffb5319df3ca31a2a31add71f1d5c37c52fa1bd7435c3cb0268e",
}


def _readonly(array: np.ndarray, *, dtype: np.dtype[Any]) -> np.ndarray:
    value = np.ascontiguousarray(array, dtype=dtype)
    return np.frombuffer(value.tobytes(), dtype=dtype).reshape(value.shape)


def _strict_json(raw: bytes) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate metadata key {key!r}")
            result[key] = value
        return result

    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("UCI prepared metadata must be strict UTF-8 JSON") from error
    if not isinstance(value, dict):
        raise ValueError("UCI prepared metadata must be an object")
    return value


@contextmanager
def _open_pinned(path: Path, expected_sha256: str) -> Iterator[BinaryIO]:
    """Hold and hash one canonical regular input through the consuming read."""

    expected_parent = path.parent.resolve()
    if expected_parent != path.parent or any(parent.is_symlink() for parent in path.parents):
        raise ValueError("UCI prepared input path contains a symlink")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ValueError("UCI prepared input is unavailable") from error
    source = os.fdopen(descriptor, "rb")
    try:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("UCI prepared input must be a regular file")
        digest = sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        after_hash = os.fstat(source.fileno())
        if (
            digest.hexdigest() != expected_sha256
            or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after_hash.st_dev, after_hash.st_ino, after_hash.st_size, after_hash.st_mtime_ns)
        ):
            raise ValueError("UCI prepared input identity or hash changed")
        source.seek(0)
        yield source
        after_use = os.fstat(source.fileno())
        if (
            before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns
        ) != (
            after_use.st_dev, after_use.st_ino, after_use.st_size, after_use.st_mtime_ns
        ):
            raise ValueError("UCI prepared input changed while it was used")
    finally:
        source.close()


def _read_npy_header(member: BinaryIO, label: str) -> tuple[int, ...]:
    try:
        version = np.lib.format.read_magic(member)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(member)
        else:
            raise ValueError("unsupported NPY header version")
    except (EOFError, ValueError) as error:
        raise ValueError(f"UCI {label} NPY header is malformed") from error
    if tuple(shape) != _PREPARED_SHAPE or fortran or dtype != np.dtype("<f4"):
        raise ValueError(f"UCI {label} NPY shape/layout/dtype changed")
    return tuple(shape)


def _read_exact(member: BinaryIO, size: int, label: str) -> bytes:
    raw = member.read(size)
    if len(raw) != size:
        raise ValueError(f"UCI {label} member ended early")
    return raw


def _decode_observable_cycle(
    value_raw: bytes, mask_raw: bytes, *, split: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode exactly one allowed train/validation cycle, never a test cycle."""

    if split not in {"train", "val"}:
        raise ValueError("test or unknown UCI cycle cannot be decoded")
    expected = 60 * 6 * np.dtype("<f4").itemsize
    if len(value_raw) != expected or len(mask_raw) != expected:
        raise ValueError("UCI observable cycle byte count changed")
    values = np.frombuffer(value_raw, dtype="<f4").reshape(60, 6, 1).copy()
    raw_mask = np.frombuffer(mask_raw, dtype="<f4").reshape(60, 6, 1)
    if not np.isin(raw_mask, (0.0, 1.0)).all():
        raise ValueError("UCI observable mask is not binary")
    mask = raw_mask.astype(np.bool_, copy=True)
    if not np.isfinite(values[mask]).all():
        raise ValueError("UCI observable cycle contains non-finite values")
    return values, mask


def _config_pins(config: Mapping[str, Any]) -> dict[str, str]:
    data = config.get("data")
    if not isinstance(data, Mapping):
        raise ValueError("UCI proxy config lacks data bindings")
    pins = {key: data.get(key) for key in _EXPECTED_PINS}
    if pins != _EXPECTED_PINS:
        raise ValueError("UCI proxy config evidence pins changed")
    return dict(_EXPECTED_PINS)


def _reconstruct_evidence(
    metadata: Mapping[str, Any], raw_values: np.ndarray, raw_mask: np.ndarray,
) -> tuple[dict[str, Any], list[Mapping[str, Any]]]:
    source = build_source_manifest(_DATASET)
    if source["manifest_sha256"] != _EXPECTED_PINS["source_manifest_sha256"]:
        raise ValueError("UCI source manifest changed")
    spans = _uci_spans(metadata, _PREPARED_SHAPE[0])
    split = build_split_manifest(_DATASET, spans)
    graph = build_static_graph_manifest(
        _DATASET, node_ids=("PS1", "PS2", "PS3", "PS4", "PS5", "PS6")
    )
    normalization_evidence = _normalization_evidence(
        raw_values, raw_mask.astype(np.float32), split, _EXPECTED_PINS["prepared_data_sha256"]
    )
    normalization = normalization_evidence["normalization_manifest"]
    bundle: dict[str, Any] = {
        "schema": "autorole.n1.uci-hydraulic-anchor-bundle.v1",
        "source_manifest": source,
        "split_manifest": split,
        "graph_manifest": graph,
        "normalization_manifest": normalization,
        "normalization_evidence": normalization_evidence,
        "prepared_metadata_sha256": _EXPECTED_PINS["prepared_metadata_sha256"],
    }
    bundle["bundle_sha256"] = canonical_sha256(bundle)
    actual = {
        "source_manifest_sha256": source["manifest_sha256"],
        "split_manifest_sha256": split["manifest_sha256"],
        "graph_manifest_sha256": graph["manifest_sha256"],
        "normalization_manifest_sha256": normalization["manifest_sha256"],
        "anchor_bundle_sha256": bundle["bundle_sha256"],
        "prepared_data_sha256": _EXPECTED_PINS["prepared_data_sha256"],
        "prepared_metadata_sha256": _EXPECTED_PINS["prepared_metadata_sha256"],
    }
    if actual != _EXPECTED_PINS:
        raise ValueError("local UCI evidence differs from the frozen proxy bindings")
    return normalization, list(split["spans"])


@dataclass(frozen=True)
class UciProxyCycles:
    train_values: np.ndarray
    train_mask: np.ndarray
    train_cycle_ids: tuple[str, ...]
    validation_values: np.ndarray
    validation_mask: np.ndarray
    validation_cycle_ids: tuple[str, ...]
    evidence: Mapping[str, str]

    def __post_init__(self) -> None:
        for split, values, mask, ids in (
            ("train", self.train_values, self.train_mask, self.train_cycle_ids),
            ("validation", self.validation_values, self.validation_mask, self.validation_cycle_ids),
        ):
            if (
                values.dtype != np.float32
                or values.ndim != 4
                or values.shape[1:] != (60, 6, 1)
                or mask.dtype != np.bool_
                or mask.shape != values.shape
                or len(ids) != len(values)
                or len(set(ids)) != len(ids)
                or not np.isfinite(values[mask]).all()
                or values.flags.writeable
                or mask.flags.writeable
            ):
                raise ValueError(f"{split} UCI proxy cycles are malformed")
        if set(self.train_cycle_ids).intersection(self.validation_cycle_ids):
            raise ValueError("UCI proxy train/validation cycle IDs overlap")
        if dict(self.evidence) != _EXPECTED_PINS:
            raise ValueError("UCI proxy evidence pins changed")


def load_uci_proxy_cycles(config: Mapping[str, Any]) -> UciProxyCycles:
    """Stream pinned inputs and return only normalized train/validation cycles."""

    pins = _config_pins(config)
    prepared_root = PROJECT_DATA_ROOT / "processed" / "official" / "uci_hydraulic_pressure"
    metadata_path, data_path = prepared_root / "metadata.json", prepared_root / "data.npz"
    with _open_pinned(metadata_path, pins["prepared_metadata_sha256"]) as held_metadata:
        metadata = _strict_json(held_metadata.read())
    spans = _uci_spans(metadata, _PREPARED_SHAPE[0])
    values_full = np.zeros(_PREPARED_SHAPE, dtype=np.float32)
    mask_full = np.zeros(_PREPARED_SHAPE, dtype=np.bool_)
    selected_values: dict[str, list[np.ndarray]] = {"train": [], "val": []}
    selected_mask: dict[str, list[np.ndarray]] = {"train": [], "val": []}
    identifiers: dict[str, list[str]] = {"train": [], "val": []}
    cycle_bytes = 60 * 6 * np.dtype("<f4").itemsize
    try:
        with _open_pinned(data_path, pins["prepared_data_sha256"]) as held_data, ZipFile(held_data) as archive:
            names = tuple(item.filename for item in archive.infolist())
            if names != _NPZ_MEMBERS or len(set(names)) != len(names):
                raise ValueError("UCI prepared NPZ member roster changed")
            with archive.open("x.npy", "r") as value_member, archive.open("mask.npy", "r") as mask_member:
                _read_npy_header(value_member, "value")
                _read_npy_header(mask_member, "mask")
                cursor = 0
                for span in spans:
                    if span.start != cursor or span.stop - span.start != 60:
                        raise ValueError("UCI split spans do not form exact complete cycles")
                    value_raw = _read_exact(value_member, cycle_bytes, "value")
                    mask_raw = _read_exact(mask_member, cycle_bytes, "mask")
                    if span.split in selected_values:
                        values, mask = _decode_observable_cycle(
                            value_raw, mask_raw, split=span.split
                        )
                        values_full[span.start:span.stop] = values
                        mask_full[span.start:span.stop] = mask
                        selected_values[span.split].append(values)
                        selected_mask[span.split].append(mask)
                        identifiers[span.split].append(span.group_id)
                    elif span.split != "test":
                        raise ValueError("UCI split contains an unknown namespace")
                    cursor = span.stop
                if cursor != _PREPARED_SHAPE[0] or value_member.read(1) or mask_member.read(1):
                    raise ValueError("UCI x/mask members contain trailing or missing rows")
    except (BadZipFile, KeyError, OSError) as error:
        raise ValueError("canonical UCI x/mask streams are unavailable") from error

    normalization, reconstructed_spans = _reconstruct_evidence(metadata, values_full, mask_full)
    if [dict(row) for row in reconstructed_spans] != [
        {"group_id": row.group_id, "split": row.split, "start": row.start,
         "stop": row.stop, "reset_id": row.reset_id}
        for row in spans
    ]:
        raise ValueError("UCI reconstructed split evidence changed")
    center = np.asarray(normalization["center"], dtype=np.float32)
    denominator = np.asarray(normalization["denominator"], dtype=np.float32)

    def normalized(split: str) -> tuple[np.ndarray, np.ndarray]:
        raw = np.stack(selected_values[split])
        mask = np.stack(selected_mask[split])
        values = np.where(mask, (raw - center) / denominator, 0.0).astype(np.float32)
        return _readonly(values, dtype=np.dtype(np.float32)), _readonly(mask, dtype=np.dtype(np.bool_))

    train_values, train_mask = normalized("train")
    validation_values, validation_mask = normalized("val")
    return UciProxyCycles(
        train_values=train_values,
        train_mask=train_mask,
        train_cycle_ids=tuple(identifiers["train"]),
        validation_values=validation_values,
        validation_mask=validation_mask,
        validation_cycle_ids=tuple(identifiers["val"]),
        evidence=pins,
    )


__all__ = ["UciProxyCycles", "load_uci_proxy_cycles"]
