"""Deterministic create-once publication for reviewed N1 prepared-v2 bundles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import struct
from typing import Any, Final

import numpy as np

from autorole.data.n1_prepared_v2 import (
    AccessRecord,
    ObservablePreparedV2,
    PreparedGroup,
    _freeze_array,
    canonical_sha256,
)
from autorole.data.n1_prepared_v2_validation import validate_observable_prepared_v2
from autorole.data.n1_real_prepare import (
    _keys,
    _publication_source_identities,
    _restore_plan,
    _validate_publication_sources,
)
from autorole.data.n1_real_sources import (
    BoundRawRoster,
    _lock_tree,
    _open_file_below,
    _open_parent,
    _remove_tree,
    _rename_noreplace,
    _validate_staged_tree,
    _verify_bound_tree,
    _verify_parent,
    _write_tree,
)
from autorole.experiment import n1_indoor_intel_prepared_v2_contract as _frozen_contract


MAX_FILE_BYTES: Final[int] = 64 * 1024 * 1024
_SAFE_NAME: Final = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


@dataclass(frozen=True)
class PublishedFileBinding:
    relative_path: str
    device: int
    inode: int
    size_bytes: int
    mode: int
    ctime_ns: int
    sha256: str


@dataclass(frozen=True)
class PublicationReceipt:
    directory: Path
    root_device: int
    root_inode: int
    root_ctime_ns: int
    manifest_file_sha256: str
    source_roster_file_sha256: str
    files: tuple[PublishedFileBinding, ...]
    receipt_sha256: str


def _receipt_payload(receipt: PublicationReceipt) -> dict[str, Any]:
    return {
        "schema": "autorole.n1.prepared-v2-publication-receipt.v1",
        "directory": str(receipt.directory), "root_device": receipt.root_device,
        "root_inode": receipt.root_inode, "root_ctime_ns": receipt.root_ctime_ns,
        "manifest_file_sha256": receipt.manifest_file_sha256,
        "source_roster_file_sha256": receipt.source_roster_file_sha256,
        "files": [asdict(item) for item in receipt.files],
    }


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode() + b"\n"


def _npy_bytes(array: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.save(stream, np.ascontiguousarray(array), allow_pickle=False)
    return stream.getvalue()


def _path_parts(value: object) -> tuple[str, ...]:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("publication path must be non-empty NUL-free text")
    path = PurePosixPath(value)
    if path.is_absolute() or str(path) != value or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("publication path must be canonical and relative")
    return tuple(path.parts)


def _safe_leaf(value: object) -> str:
    if (
        not isinstance(value, str) or not value or len(value) > 240
        or value in {".", ".."} or set(value) - _SAFE_NAME
    ):
        raise ValueError("publication directory name is unsafe")
    return value


def _test_roster(bundle: ObservablePreparedV2) -> list[str]:
    return [row.row_id for group in bundle.plan.groups if group.split == "test" for row in group.rows]


def _json_file(files: Mapping[str, bytes], path: str, expected: type) -> Any:
    try:
        value = json.loads(files[path].decode("utf-8"))
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"publication {path} must be canonical JSON") from error
    if type(value) is not expected or _json_bytes(value) != files[path]:
        raise ValueError(f"publication {path} has noncanonical JSON or wrong type")
    return value


def _load_npy(files: Mapping[str, bytes], path: str) -> np.ndarray:
    try:
        array = np.load(io.BytesIO(files[path]), allow_pickle=False)
    except (KeyError, ValueError, OSError) as error:
        raise ValueError(f"publication {path} is not a safe NPY array") from error
    if not isinstance(array, np.ndarray) or _npy_bytes(array) != files[path]:
        raise ValueError(f"publication {path} is noncanonical or contains trailing bytes")
    return _freeze_array(array)


def _restore_observable(
    files: Mapping[str, bytes], manifest: Mapping[str, Any], trusted_roster: BoundRawRoster | None,
) -> ObservablePreparedV2:
    plan_value = _json_file(files, "metadata/plan.json", dict)
    plan = _restore_plan(plan_value)
    graph = _json_file(files, "metadata/graph.json", dict)
    normalization = _json_file(files, "metadata/normalization.json", dict)
    diagnostics = _json_file(files, "metadata/diagnostics.json", dict)
    artifact = _json_file(files, "metadata/artifact.json", dict)
    group_index = _json_file(files, "metadata/groups.json", list)
    access_value = _json_file(files, "metadata/access_log.json", list)
    sources = _json_file(files, "metadata/source_identities.json", list)
    if graph != dict(plan.graph_manifest):
        raise ValueError("publication graph differs from the validated plan")
    if trusted_roster is not None:
        _validate_publication_sources(sources, plan, trusted_roster)
    expected_plans = tuple(group for group in plan.groups if group.split != "test")
    if len(group_index) != len(expected_plans):
        raise ValueError("publication observable group index is incomplete")
    groups: list[PreparedGroup] = []
    expected_paths = {
        "metadata/plan.json", "metadata/graph.json", "metadata/normalization.json",
        "metadata/diagnostics.json", "metadata/artifact.json", "metadata/groups.json",
        "metadata/access_log.json", "metadata/source_identities.json",
    }
    for index, (item, planned) in enumerate(zip(group_index, expected_plans, strict=True)):
        row = _keys(item, {
            "index", "group_id", "reset_id", "split", "timestamps_us", "window_starts", "prefix",
        }, "observable group index")
        prefix = f"observable/group_{index:06d}"
        if row != {
            "index": index, "group_id": planned.group_id, "reset_id": planned.reset_id,
            "split": planned.split, "timestamps_us": list(planned.timestamps_us),
            "window_starts": list(planned.window_starts), "prefix": prefix,
        }:
            raise ValueError("observable group index differs from the plan")
        values_path, mask_path = f"{prefix}/values.npy", f"{prefix}/mask.npy"
        expected_paths.update((values_path, mask_path))
        labels: tuple[tuple[object | None, ...], ...] | None = None
        if plan.dataset_id == "indoor_fire":
            label_path = f"{prefix}/labels.json"; expected_paths.add(label_path)
            labels_value = _json_file(files, label_path, list)
            labels = tuple(tuple(item) if isinstance(item, list) else () for item in labels_value)
        groups.append(PreparedGroup(
            planned.group_id, planned.reset_id, planned.split, planned.timestamps_us,
            _load_npy(files, values_path), _load_npy(files, mask_path), labels, planned.window_starts,
        ))
    visible = {path for path in files if path != "manifest.json" and not path.startswith("sealed_test/")}
    if visible != expected_paths:
        raise ValueError("publication visible file roster differs from the reconstructed bundle")
    access = tuple(AccessRecord(**_keys(item, {"row_id", "split", "kind", "purpose"}, "access record"))
                   for item in access_value)
    bundle = ObservablePreparedV2(plan, tuple(groups), normalization, diagnostics, artifact, access)
    validate_observable_prepared_v2(bundle)
    if (
        manifest["dataset_id"] != plan.dataset_id
        or manifest["plan_sha256"] != plan.plan_manifest["plan_sha256"]
        or manifest["artifact_manifest_sha256"] != artifact["manifest_sha256"]
    ):
        raise ValueError("publication outer manifest differs from reconstructed evidence")
    return bundle


def _validate_sealed_frames(
    files: Mapping[str, bytes], bundle: ObservablePreparedV2, trusted_roster: BoundRawRoster,
) -> None:
    index = _json_file(files, "sealed_test/index.json", list)
    blob = files.get("sealed_test/rows.bin")
    if not isinstance(blob, bytes):
        raise ValueError("publication sealed test blob is missing")
    expected = _test_roster(bundle)
    if [item.get("row_id") if isinstance(item, dict) else None for item in index] != expected:
        raise ValueError("sealed test index differs from plan membership")
    source_path = (
        bundle.plan.source_structure["raw_relative_path"] if bundle.plan.dataset_id == "indoor_fire"
        else bundle.plan.source_structure["data_relative_path"]
    )
    identities = _json_file(files, "metadata/source_identities.json", list)
    identity = next((item for item in identities if item["relative_path"] == source_path), None)
    if identity is None:
        raise ValueError("sealed row source is absent from the source identity roster")
    tag = sha256(source_path.encode()).hexdigest()[:16]
    cursor = 0
    ranges: set[tuple[int, int]] = set()
    for item in index:
        row = _keys(item, {"row_id", "frame_offset", "raw_size_bytes", "raw_sha256"}, "sealed index")
        if type(row["frame_offset"]) is not int or row["frame_offset"] != cursor or cursor + 4 > len(blob):
            raise ValueError("sealed test frame offset changed")
        row_id_size = struct.unpack_from("<I", blob, cursor)[0]; cursor += 4
        if cursor + row_id_size + 8 > len(blob):
            raise ValueError("sealed test frame is truncated")
        try:
            row_id = blob[cursor:cursor + row_id_size].decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("sealed test row ID is not UTF-8") from error
        cursor += row_id_size
        raw_size = struct.unpack_from("<Q", blob, cursor)[0]; cursor += 8
        raw = blob[cursor:cursor + raw_size]; cursor += raw_size
        parts = row_id.split(":")
        try:
            offset, bound_size = int(parts[2]), int(parts[3])
        except (IndexError, ValueError) as error:
            raise ValueError("sealed test row ID range is malformed") from error
        if (
            len(parts) != 5 or parts[:2] != ["n1row-v1", tag]
            or parts[2] != str(offset) or parts[3] != str(bound_size)
            or row_id != row["row_id"] or bound_size != raw_size or raw_size != row["raw_size_bytes"]
            or offset < 0 or offset + raw_size > identity["size_bytes"] or (offset, raw_size) in ranges
            or not raw.endswith(b"\n") or sha256(raw).hexdigest() != parts[4]
            or row["raw_sha256"] != parts[4]
        ):
            raise ValueError("sealed test frame differs from its source-bound plan row ID")
        try:
            pinned_raw = trusted_roster[source_path].read_row(row_id)
        except ValueError as error:
            raise ValueError("sealed test membership is absent from the pinned whole source") from error
        if pinned_raw != raw:
            raise ValueError("sealed test bytes differ from the trusted pinned source reader")
        ranges.add((offset, raw_size))
    if cursor != len(blob):
        raise ValueError("sealed test blob has unindexed trailing bytes")


def build_publication_files(
    bundle: ObservablePreparedV2,
    *,
    trusted_roster: BoundRawRoster,
    sealed_test: Sequence[tuple[str, bytes]],
) -> dict[str, bytes]:
    """Serialize one validated bundle; test records remain opaque framed bytes."""

    _frozen_contract.load_contract()
    validate_observable_prepared_v2(bundle)
    identities = _publication_source_identities(trusted_roster)
    _validate_publication_sources(identities, bundle.plan, trusted_roster)
    expected_test = _test_roster(bundle)
    if not isinstance(sealed_test, Sequence) or isinstance(sealed_test, (str, bytes)):
        raise ValueError("sealed test records must be a sequence")
    if [item[0] for item in sealed_test] != expected_test:
        raise ValueError("sealed test row roster differs from the plan")

    files: dict[str, bytes] = {
        "metadata/plan.json": _json_bytes(bundle.plan.plan_manifest),
        "metadata/graph.json": _json_bytes(bundle.plan.graph_manifest),
        "metadata/normalization.json": _json_bytes(bundle.normalization_manifest),
        "metadata/diagnostics.json": _json_bytes(bundle.diagnostics_manifest),
        "metadata/artifact.json": _json_bytes(bundle.artifact_manifest),
        "metadata/access_log.json": _json_bytes([asdict(row) for row in bundle.access_log]),
        "metadata/source_identities.json": _json_bytes(identities),
    }
    group_index: list[dict[str, Any]] = []
    for index, group in enumerate(bundle.groups):
        prefix = f"observable/group_{index:06d}"
        files[f"{prefix}/values.npy"] = _npy_bytes(group.values)
        files[f"{prefix}/mask.npy"] = _npy_bytes(group.mask)
        if group.labels is not None:
            files[f"{prefix}/labels.json"] = _json_bytes(group.labels)
        group_index.append({
            "index": index, "group_id": group.group_id, "reset_id": group.reset_id,
            "split": group.split, "timestamps_us": list(group.timestamps_us),
            "window_starts": list(group.window_starts), "prefix": prefix,
        })
    files["metadata/groups.json"] = _json_bytes(group_index)

    sealed_blob = bytearray()
    sealed_index: list[dict[str, Any]] = []
    for row_id, data in sealed_test:
        if not isinstance(row_id, str) or not isinstance(data, bytes) or not data.endswith(b"\n"):
            raise ValueError("sealed test records require text IDs and complete raw lines")
        encoded = row_id.encode("utf-8")
        offset = len(sealed_blob)
        sealed_blob.extend(struct.pack("<I", len(encoded))); sealed_blob.extend(encoded)
        sealed_blob.extend(struct.pack("<Q", len(data))); sealed_blob.extend(data)
        sealed_index.append({
            "row_id": row_id, "frame_offset": offset,
            "raw_size_bytes": len(data), "raw_sha256": sha256(data).hexdigest(),
        })
    if len(sealed_blob) > MAX_FILE_BYTES:
        raise ValueError("sealed test payload exceeds the 64 MiB publication file bound")
    files["sealed_test/rows.bin"] = bytes(sealed_blob)
    files["sealed_test/index.json"] = _json_bytes(sealed_index)

    records = [{
        "relative_path": path, "size_bytes": len(data), "sha256": sha256(data).hexdigest(),
        "scope": "sealed_test_opaque" if path.startswith("sealed_test/") else "observable_or_metadata",
    } for path, data in sorted(files.items())]
    manifest: dict[str, Any] = {
        "schema": "autorole.n1.prepared-v2-publication.v1",
        "dataset_id": bundle.plan.dataset_id,
        "plan_sha256": bundle.plan.plan_manifest["plan_sha256"],
        "artifact_manifest_sha256": bundle.artifact_manifest["manifest_sha256"],
        "contract_raw_sha256": _frozen_contract.EXPECTED_CONFIG_RAW_SHA256,
        "contract_semantic_sha256": _frozen_contract.EXPECTED_CONFIG_SEMANTIC_SHA256,
        "create_once": True, "test_payload_training_visible": False,
        "files": records,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    files["manifest.json"] = _json_bytes(manifest)
    validate_publication_files(files, trusted_roster=trusted_roster)
    return files


def validate_publication_files(
    files: Mapping[str, bytes], *, trusted_roster: BoundRawRoster,
) -> dict[str, Any]:
    _frozen_contract.load_contract()
    if not isinstance(files, Mapping) or "manifest.json" not in files:
        raise ValueError("publication requires manifest.json")
    checked: dict[str, bytes] = {}
    for path, data in files.items():
        _path_parts(path)
        if not isinstance(data, bytes) or len(data) > MAX_FILE_BYTES:
            raise ValueError("publication files must be bounded immutable bytes")
        checked[path] = data
    manifest = _json_file(checked, "manifest.json", dict)
    required = {
        "schema", "dataset_id", "plan_sha256", "artifact_manifest_sha256",
        "contract_raw_sha256", "contract_semantic_sha256", "create_once",
        "test_payload_training_visible", "files", "manifest_sha256",
    }
    if not isinstance(manifest, dict) or set(manifest) != required:
        raise ValueError("publication manifest schema changed")
    if (
        manifest["schema"] != "autorole.n1.prepared-v2-publication.v1"
        or manifest["dataset_id"] not in {"indoor_fire", "intel_lab"}
        or manifest["create_once"] is not True
        or manifest["test_payload_training_visible"] is not False
        or manifest["contract_raw_sha256"] != _frozen_contract.EXPECTED_CONFIG_RAW_SHA256
        or manifest["contract_semantic_sha256"] != _frozen_contract.EXPECTED_CONFIG_SEMANTIC_SHA256
    ):
        raise ValueError("publication manifest identity changed")
    unsigned = {key: manifest[key] for key in manifest if key != "manifest_sha256"}
    if manifest["manifest_sha256"] != canonical_sha256(unsigned):
        raise ValueError("publication manifest SHA-256 mismatch")
    records = manifest["files"]
    if not isinstance(records, list):
        raise ValueError("publication file roster must be a list")
    expected_paths = set(checked) - {"manifest.json"}
    actual_paths: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or set(record) != {"relative_path", "size_bytes", "sha256", "scope"}:
            raise ValueError("publication file record schema changed")
        path = record["relative_path"]
        _path_parts(path)
        if path in actual_paths or path not in expected_paths:
            raise ValueError("publication file roster is duplicate or incomplete")
        data = checked[path]
        expected_scope = "sealed_test_opaque" if path.startswith("sealed_test/") else "observable_or_metadata"
        if (
            record["scope"] != expected_scope or type(record["size_bytes"]) is not int
            or record["size_bytes"] != len(data) or record["sha256"] != sha256(data).hexdigest()
        ):
            raise ValueError("publication file identity changed")
        actual_paths.add(path)
    if actual_paths != expected_paths:
        raise ValueError("publication manifest does not cover every file exactly once")
    try:
        bundle = _restore_observable(checked, manifest, trusted_roster)
        _validate_sealed_frames(checked, bundle, trusted_roster)
        trusted_roster.verify()
    except (KeyError, TypeError, AttributeError, StopIteration, struct.error) as error:
        raise ValueError("publication inner evidence is malformed") from error
    return manifest


def _exists(parent_fd: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=parent_fd, follow_symlinks=False); return True
    except FileNotFoundError:
        return False


def _make_receipt(parent_fd: int, final: str, directory: Path, files: Mapping[str, bytes]) -> PublicationReceipt:
    verified = _validate_staged_tree(parent_fd, final, files)  # Reopens every byte after rename.
    root_fd = os.open(final, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent_fd)
    try:
        root = os.fstat(root_fd)
        bindings = tuple(
            PublishedFileBinding(
                path, info.st_dev, info.st_ino, info.st_size, stat.S_IMODE(info.st_mode),
                info.st_ctime_ns, digest,
            )
            for path in sorted(files)
            for info, digest in (verified[path],)
        )
    finally:
        os.close(root_fd)
    draft = PublicationReceipt(
        directory, root.st_dev, root.st_ino, root.st_ctime_ns,
        verified["manifest.json"][1], verified["metadata/source_identities.json"][1], bindings, "",
    )
    return PublicationReceipt(**{**draft.__dict__, "receipt_sha256": canonical_sha256(_receipt_payload(draft))})


def publish_directory_create_once(
    parent: Path,
    final_name: str,
    files: Mapping[str, bytes],
    *,
    trusted_roster: BoundRawRoster,
    before_publish: Any | None = None,
) -> PublicationReceipt:
    """Lease, stage, fsync, then atomically rename without replacement."""

    _frozen_contract.load_contract(); validate_publication_files(files, trusted_roster=trusted_roster)
    final = _safe_leaf(final_name)
    parent_fd, parent_stat = _open_parent(parent)
    lease = f".{final}.lease"
    stage = f".{final}.staging.{os.getpid()}.{os.urandom(8).hex()}"
    lease_created = False
    stage_created = False
    final_created = False
    try:
        if _exists(parent_fd, final):
            raise FileExistsError("prepared-v2 destination already exists")
        lease_fd = os.open(
            lease, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600, dir_fd=parent_fd,
        )
        lease_created = True
        try:
            os.write(lease_fd, _json_bytes({"schema": "autorole.n1.publish-lease.v1", "pid": os.getpid()}))
            os.fsync(lease_fd)
        finally:
            os.close(lease_fd)
        os.mkdir(stage, 0o700, dir_fd=parent_fd); stage_created = True
        _write_tree(parent_fd, stage, files)
        _verify_parent(parent, parent_stat)
        if before_publish is not None:
            before_publish()
        _verify_parent(parent, parent_stat)
        _validate_staged_tree(parent_fd, stage, files)
        stage_fd = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent_fd)
        try:
            _lock_tree(stage_fd); os.fchmod(stage_fd, 0o500); os.fsync(stage_fd)
        finally:
            os.close(stage_fd)
        _rename_noreplace(parent_fd, stage, final)
        stage_created = False; final_created = True
        os.fsync(parent_fd)
        _verify_parent(parent, parent_stat)
        receipt = _make_receipt(parent_fd, final, parent / final, files)
        os.unlink(lease, dir_fd=parent_fd); lease_created = False
        os.fsync(parent_fd)
        _verify_parent(parent, parent_stat)
        return receipt
    except BaseException:
        if final_created:
            _remove_tree(parent_fd, final)
        elif stage_created:
            _remove_tree(parent_fd, stage)
        if lease_created:
            os.unlink(lease, dir_fd=parent_fd)
        os.fsync(parent_fd)
        raise
    finally:
        os.close(parent_fd)


def audit_training_visible_files(receipt: PublicationReceipt) -> dict[str, Any]:
    """Verify visible bytes and boundary-check sealed inode/stat without opening sealed files."""

    _frozen_contract.load_contract()
    if type(receipt) is not PublicationReceipt or receipt.receipt_sha256 != canonical_sha256(_receipt_payload(receipt)):
        raise ValueError("training audit requires an intact external publication receipt")
    directory = receipt.directory
    root_fd, held = _open_parent(directory)
    try:
        bindings = {item.relative_path: item for item in receipt.files}
        if len(bindings) != len(receipt.files):
            raise ValueError("publication receipt contains duplicate file bindings")
        root_binding = (receipt.root_device, receipt.root_inode, receipt.root_ctime_ns, 0o500)
        file_bindings = {
            path: (item.device, item.inode, item.size_bytes, item.mode, item.ctime_ns)
            for path, item in bindings.items()
        }
        _verify_bound_tree(root_fd, root_binding, file_bindings)
        descriptor = _open_file_below(root_fd, ("manifest.json",))
        with os.fdopen(descriptor, "rb") as stream:
            manifest_bytes = stream.read(MAX_FILE_BYTES + 1)
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if (
            _json_bytes(manifest) != manifest_bytes
            or sha256(manifest_bytes).hexdigest() != receipt.manifest_file_sha256
            or bindings["metadata/source_identities.json"].sha256 != receipt.source_roster_file_sha256
        ):
            raise ValueError("publication manifest is noncanonical")
        required = {
            "schema", "dataset_id", "plan_sha256", "artifact_manifest_sha256", "contract_raw_sha256",
            "contract_semantic_sha256", "create_once", "test_payload_training_visible", "files", "manifest_sha256",
        }
        _keys(manifest, required, "publication manifest")
        unsigned = {key: manifest[key] for key in manifest if key != "manifest_sha256"}
        if (
            manifest["schema"] != "autorole.n1.prepared-v2-publication.v1"
            or manifest["contract_raw_sha256"] != _frozen_contract.EXPECTED_CONFIG_RAW_SHA256
            or manifest["contract_semantic_sha256"] != _frozen_contract.EXPECTED_CONFIG_SEMANTIC_SHA256
            or manifest["create_once"] is not True or manifest["test_payload_training_visible"] is not False
            or manifest["manifest_sha256"] != canonical_sha256(unsigned) or not isinstance(manifest["files"], list)
        ):
            raise ValueError("publication manifest identity changed")
        expected_records = set(bindings) - {"manifest.json"}
        visible: dict[str, bytes] = {"manifest.json": manifest_bytes}; opened = ["manifest.json"]
        sealed: set[str] = set()
        for record in manifest["files"]:
            row = _keys(record, {"relative_path", "size_bytes", "sha256", "scope"}, "file record")
            path = row["relative_path"]; parts = _path_parts(path); binding = bindings.get(path)
            if binding is None or row["size_bytes"] != binding.size_bytes or row["sha256"] != binding.sha256:
                raise ValueError("manifest file record differs from the external receipt")
            if row["scope"] == "sealed_test_opaque":
                if not path.startswith("sealed_test/"):
                    raise ValueError("sealed scope escaped its directory")
                sealed.add(path); continue
            if row["scope"] != "observable_or_metadata" or path.startswith("sealed_test/"):
                raise ValueError("publication file scope changed")
            descriptor = _open_file_below(root_fd, parts)
            with os.fdopen(descriptor, "rb") as stream:
                data = stream.read(MAX_FILE_BYTES + 1)
            if len(data) != row["size_bytes"] or sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("training-visible file identity changed")
            visible[path] = data; opened.append(path)
        if {item["relative_path"] for item in manifest["files"]} != expected_records or sealed != {
            "sealed_test/rows.bin", "sealed_test/index.json",
        }:
            raise ValueError("publication tree contains an unmanifested or missing member")
        _restore_observable(visible, manifest, None)
        _verify_parent(directory, held)
        _verify_bound_tree(root_fd, root_binding, file_bindings)
        evidence: dict[str, Any] = {
            "schema": "autorole.n1.training-visible-audit.v1",
            "opened_paths": opened, "sealed_test_paths_opened": [],
            "sealed_test_hash_policy": "receipt_stat_binding_checked_before_and_after_visible_reads",
            "concurrency_scope": "no claim for mutation beginning after the final receipt binding check",
            "manifest_sha256": manifest.get("manifest_sha256"),
        }
        evidence["audit_sha256"] = canonical_sha256(evidence)
        return evidence
    finally:
        os.close(root_fd)


def execute_real_publication(dataset_id: object = None, *, data_root: object = None) -> Path:
    """Fail before source/output access until an independently reviewed contract enables it."""

    contract = _frozen_contract.load_contract()
    del dataset_id, data_root
    reason = "disabled pending independent review" if contract["execution"]["execute_authorized"] is not True else "streaming executor not reviewed"
    raise PermissionError(f"real prepared-v2 publication is {reason}")


__all__ = [
    "PublicationReceipt", "PublishedFileBinding", "audit_training_visible_files",
    "build_publication_files", "execute_real_publication", "publish_directory_create_once", "validate_publication_files",
]
