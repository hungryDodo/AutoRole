"""Fail-closed temporal-pretraining initialization edges for official training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from autorole.data.types import SensorGraphData, validated_split_info
from autorole.train.checkpoints import (
    processed_fingerprint,
    sha256_file,
    split_fingerprint,
)


PRETRAIN_CHECKPOINT_SCHEMA = "autorole.multitask-pretrain.v3"
SOURCE_CONTRACT_SCHEMA = "autorole.pretrain-source.v2"
TRAINING_VIEW_SCHEMA = "autorole.pretrain-training-view.v1"
INITIALIZATION_EDGE_SCHEMA = "autorole.initialization-edge.v1"
PRETRAIN_TASK = "temporal_multitask"
PRETRAIN_CLAIM_SCOPE = "exploratory_pretraining_not_downstream_or_deployment_quality"
SHARED_TRUNK_PREFIXES = (
    "sensor_encoder.",
    "message_encoder.",
    "state_update.",
)
ALLOWED_VIEW_KINDS = frozenset({"dataset_native", "online_causal_virtual_views"})


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"provenance contains unsupported value type {type(value).__name__}")


def provenance_sha256(value: Any) -> str:
    encoded = json.dumps(
        _jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _with_hash(record: Mapping[str, Any], key: str) -> dict[str, Any]:
    output = _jsonable(record)
    output[key] = provenance_sha256(output)
    return output


def _verify_hash(record: Mapping[str, Any], key: str, label: str) -> dict[str, Any]:
    output = _jsonable(record)
    declared = output.pop(key, None)
    if not isinstance(declared, str) or provenance_sha256(output) != declared:
        raise ValueError(f"{label} embedded SHA-256 is missing or invalid")
    output[key] = declared
    return output


def _integer_indices(raw: Any, label: str) -> np.ndarray:
    values = np.asarray(raw)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{label} must be a one-dimensional integer vector")
    indices = values.astype(np.int64, copy=False)
    if not len(indices) or np.any(indices < 0):
        raise ValueError(f"{label} must be non-empty and non-negative")
    if len(indices) > 1 and np.any(np.diff(indices) <= 0):
        raise ValueError(f"{label} must be strictly increasing")
    return indices


def _require_subset(indices: np.ndarray, allowed: np.ndarray) -> None:
    offsets = np.searchsorted(allowed, indices)
    bounded = np.minimum(offsets, max(len(allowed) - 1, 0))
    if not len(allowed) or np.any(offsets >= len(allowed)) or np.any(allowed[bounded] != indices):
        raise ValueError("pretraining source indices are not a subset of the declared split")


def _update_array_digest(digest, name: str, raw: Any) -> None:
    values = np.asarray(raw)
    digest.update(name.encode("utf-8"))
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
    if values.dtype.hasobject:
        digest.update(
            json.dumps(_jsonable(values), sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        )
    else:
        digest.update(np.ascontiguousarray(values).tobytes())


def build_training_view_evidence(
    data: SensorGraphData, indices: np.ndarray
) -> dict[str, Any]:
    """Fingerprint exactly the in-memory rows and graph consumed by pretraining."""

    local = _integer_indices(indices, "pretraining view indices")
    if int(local[-1]) >= int(data.x.shape[0]):
        raise ValueError("pretraining view indices exceed the in-memory data")
    normalization = None
    if data.normalization is not None:
        normalization = {
            "mean": _jsonable(data.normalization.mean),
            "std": _jsonable(data.normalization.std),
            "channel_names": list(data.normalization.channel_names),
        }
    descriptor = {
        "node_ids": list(data.node_ids),
        "channel_names": list(data.channel_names),
        "metadata": _jsonable(data.metadata),
        "normalization": normalization,
    }
    digest = hashlib.sha256(
        json.dumps(descriptor, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    )
    _update_array_digest(digest, "x", data.x[local])
    _update_array_digest(digest, "mask", data.mask[local])
    _update_array_digest(digest, "timestamps", data.timestamps[local])
    for name in ("coords", "edge_index", "edge_weight"):
        value = getattr(data, name)
        if value is not None:
            _update_array_digest(digest, name, value)
    for name, value in sorted(data.labels.items()):
        array = np.asarray(value)
        selected = array[local] if array.ndim and len(array) == len(data.x) else array
        _update_array_digest(digest, f"label:{name}", selected)
    record = {
        "schema": TRAINING_VIEW_SCHEMA,
        "local_indices": local.tolist(),
        "local_indices_sha256": split_fingerprint(local),
        "local_indices_count": int(len(local)),
        "shape": [int(len(local)), *[int(value) for value in data.x.shape[1:]]],
        "data_sha256": digest.hexdigest(),
    }
    return _with_hash(record, "evidence_sha256")


def build_pretrain_source_contract(
    data: SensorGraphData,
    processed: str | Path,
    *,
    split: str,
    source_indices: np.ndarray,
    view_kind: str,
    view_provenance: Mapping[str, Any] | None = None,
    training_view: SensorGraphData | None = None,
    training_view_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Bind a pretraining view to its immutable processed source and split."""

    if data.split is None:
        raise ValueError("pretraining source contract requires an explicit split")
    if split not in {"train", "val", "test"}:
        raise ValueError("pretraining source split must be train, val, or test")
    if view_kind not in ALLOWED_VIEW_KINDS:
        raise ValueError(f"unsupported pretraining view kind {view_kind!r}")
    checked = validated_split_info(data.split, int(data.x.shape[0]))
    allowed = np.asarray(getattr(checked, split), dtype=np.int64)
    indices = _integer_indices(source_indices, "pretraining source indices")
    _require_subset(indices, allowed)
    if training_view is None:
        if view_kind != "dataset_native":
            raise ValueError("virtual pretraining requires the materialized training view")
        training_view = data
    local_indices = indices if training_view_indices is None else training_view_indices
    training_evidence = build_training_view_evidence(training_view, local_indices)
    if training_evidence["local_indices_count"] != len(indices):
        raise ValueError("training view and source index counts differ")
    provenance = _jsonable(view_provenance or {})
    record = {
        "schema": SOURCE_CONTRACT_SCHEMA,
        "processed": str(Path(processed)),
        "data_fingerprint": processed_fingerprint(processed),
        "split": split,
        "split_id": split_fingerprint(allowed),
        "source_indices": indices.tolist(),
        "source_indices_count": int(len(indices)),
        "source_indices_bounds": [int(indices[0]), int(indices[-1])],
        "source_indices_sha256": split_fingerprint(indices),
        "view_kind": view_kind,
        "view_provenance": provenance,
        "training_view": training_evidence,
    }
    return _with_hash(record, "contract_sha256")


def validate_pretrain_source_contract_integrity(
    raw: Any,
    *,
    data_fingerprint: str,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("pretraining checkpoint is missing its source contract")
    contract = _verify_hash(raw, "contract_sha256", "pretraining source contract")
    if contract.get("schema") != SOURCE_CONTRACT_SCHEMA:
        raise ValueError("unsupported pretraining source contract schema")
    if contract.get("data_fingerprint") != data_fingerprint:
        raise ValueError("pretraining parent data fingerprint differs from current processed data")
    if contract.get("split") != "train":
        raise ValueError("an initialization-eligible pretraining parent must use the train split")
    indices = _integer_indices(contract.get("source_indices"), "pretraining source indices")
    if contract.get("source_indices_count") != len(indices):
        raise ValueError("pretraining source index count is inconsistent")
    if contract.get("source_indices_bounds") != [int(indices[0]), int(indices[-1])]:
        raise ValueError("pretraining source index bounds are inconsistent")
    if contract.get("source_indices_sha256") != split_fingerprint(indices):
        raise ValueError("pretraining source index SHA-256 is inconsistent")
    kind = contract.get("view_kind")
    if kind not in ALLOWED_VIEW_KINDS:
        raise ValueError("pretraining source has an unsupported view kind")
    view = contract.get("view_provenance")
    if not isinstance(view, Mapping):
        raise ValueError("pretraining source view provenance is malformed")
    training_view = contract.get("training_view")
    if not isinstance(training_view, Mapping):
        raise ValueError("pretraining source is missing its training view evidence")
    training_view = _verify_hash(
        training_view, "evidence_sha256", "pretraining training view"
    )
    if training_view.get("schema") != TRAINING_VIEW_SCHEMA:
        raise ValueError("unsupported pretraining training view schema")
    local = _integer_indices(
        training_view.get("local_indices"), "pretraining view indices"
    )
    if training_view.get("local_indices_count") != len(local):
        raise ValueError("pretraining view index count is inconsistent")
    if training_view.get("local_indices_sha256") != split_fingerprint(local):
        raise ValueError("pretraining view index SHA-256 is inconsistent")
    if len(local) != len(indices) or not isinstance(training_view.get("data_sha256"), str):
        raise ValueError("pretraining source and training view evidence differ")
    if kind == "online_causal_virtual_views":
        required = {
            "replay_kind": "online_causal_virtual_views",
            "split": "train",
            "causality_contract": "lag_source_within_same_reset_safe_split_segment",
        }
        if any(view.get(key) != value for key, value in required.items()):
            raise ValueError("online virtual parent has an incompatible causality contract")
        if "not_physical" not in str(view.get("node_construction", "")):
            raise ValueError("online virtual parent does not disclaim physical sensor identity")
        if "not_physical" not in str(view.get("topology_claim", "")):
            raise ValueError("online virtual parent does not disclaim physical topology")
        if not isinstance(view.get("boundary_provenance"), list) or not view.get(
            "boundary_provenance"
        ):
            raise ValueError("online virtual parent is missing reset/split boundary provenance")
        if not isinstance(view.get("virtual_view_config"), Mapping):
            raise ValueError("online virtual parent is missing its virtual-view configuration")
        if (
            view.get("source_start") != int(indices[0])
            or view.get("source_stop") != int(indices[-1]) + 1
            or view.get("source_length") != len(indices)
        ):
            raise ValueError("online virtual parent window provenance differs from source indices")
        if not (
            int(view.get("source_segment_start", -1)) <= int(indices[0])
            and int(view.get("source_segment_stop", -1)) > int(indices[-1])
        ):
            raise ValueError("online virtual parent window escapes its reset-safe segment")
        virtual_cfg = view["virtual_view_config"]
        nodes = virtual_cfg.get("num_nodes")
        if isinstance(nodes, bool) or not isinstance(nodes, int) or nodes <= 1:
            raise ValueError("online virtual parent node count is invalid")
        lags = view.get("virtual_lags")
        gains = view.get("virtual_gains")
        if not isinstance(lags, list) or len(lags) != nodes:
            raise ValueError("online virtual parent lag provenance is malformed")
        if not isinstance(gains, list) or len(gains) != nodes:
            raise ValueError("online virtual parent gain provenance is malformed")
    return contract


def validate_pretrain_source_contract(
    raw: Any,
    *,
    data_fingerprint: str,
    split_id: str,
    train_indices: np.ndarray,
) -> dict[str, Any]:
    contract = validate_pretrain_source_contract_integrity(
        raw, data_fingerprint=data_fingerprint
    )
    if contract.get("split_id") != split_id:
        raise ValueError("pretraining parent train split fingerprint differs from current split")
    indices = _integer_indices(contract["source_indices"], "pretraining source indices")
    current_train = _integer_indices(train_indices, "current train indices")
    _require_subset(indices, current_train)
    return contract


def _architecture(cfg: Mapping[str, Any]) -> dict[str, Any]:
    model = cfg.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("pretraining checkpoint cfg.model is missing")
    quantization = model.get("quantization", {})
    if not isinstance(quantization, Mapping):
        raise ValueError("pretraining quantization configuration is malformed")
    return {
        "sensor_dim": int(model["sensor_dim"]),
        "hidden_dim": int(model["hidden_dim"]),
        "message_dim": int(model["message_dim"]),
        "meta_dim": int(model.get("meta_dim", 4)),
        "sensor_embed_dim": int(model.get("sensor_embed_dim", 16)),
        "msg_embed_dim": int(model.get("msg_embed_dim", 16)),
        "state_depth": int(model.get("state_depth", 2)),
        "quantization_mode": str(quantization.get("mode", "float")),
    }


def build_shared_trunk_manifest(
    state: Mapping[str, torch.Tensor], cfg: Mapping[str, Any]
) -> dict[str, Any]:
    tensors = {}
    for name, value in state.items():
        if not any(name.startswith(prefix) for prefix in SHARED_TRUNK_PREFIXES):
            continue
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"shared trunk state {name!r} is not a tensor")
        tensors[name] = {"shape": list(value.shape), "dtype": str(value.dtype)}
    if not tensors:
        raise ValueError("checkpoint contains no transferable shared trunk tensors")
    record = {
        "schema": "autorole.shared-trunk-manifest.v1",
        "prefixes": list(SHARED_TRUNK_PREFIXES),
        "architecture": _architecture(cfg),
        "tensors": dict(sorted(tensors.items())),
    }
    return _with_hash(record, "manifest_sha256")


def pretrain_checkpoint_contract_fields(
    *,
    model_state: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    source_contract: Mapping[str, Any],
    task_provenance: Mapping[str, Any],
    training_topology_schedule: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return producer fields required for an eligible initialization parent."""

    transfer = {
        "target_stages": ["student"],
        "state_payload": "model",
        "allowed_prefixes": list(SHARED_TRUNK_PREFIXES),
        "excluded_payload_keys": ["auxiliary_heads"],
    }
    return {
        "checkpoint_schema": PRETRAIN_CHECKPOINT_SCHEMA,
        "pretraining_task": PRETRAIN_TASK,
        "source_contract": _jsonable(source_contract),
        "task_provenance_sha256": provenance_sha256(task_provenance),
        "training_topology_schedule_sha256": (
            None
            if training_topology_schedule is None
            else provenance_sha256(training_topology_schedule)
        ),
        "shared_trunk_manifest": build_shared_trunk_manifest(model_state, cfg),
        "transfer_contract": transfer,
    }


def _validate_training_topology_schedule(
    schedule: Any,
    declared_sha256: Any,
    task_provenance: Mapping[str, Any],
) -> None:
    if schedule is None:
        if declared_sha256 is not None:
            raise ValueError("pretraining topology schedule hash has no schedule")
        return
    if (
        not isinstance(schedule, Mapping)
        or schedule.get("schema") != "autorole.pretrain-topology-schedule.v1"
        or schedule.get("split") != "train"
        or schedule.get("unit") != "whole_epoch_single_graph"
        or declared_sha256 != provenance_sha256(schedule)
    ):
        raise ValueError("pretraining topology schedule contract is invalid")
    spec = schedule.get("spec")
    epochs = schedule.get("epochs")
    if not isinstance(spec, Mapping) or not isinstance(epochs, Sequence) or not epochs:
        raise ValueError("pretraining topology schedule is incomplete")
    expected = f"training_topology_schedule:{spec.get('mode')}:seed={spec.get('topology_seed')}"
    if task_provenance.get("topology") != expected:
        raise ValueError("pretraining task and topology schedule provenance differ")
    held_out = set(spec.get("held_out_families", ()))
    for row in epochs:
        if (
            not isinstance(row, Mapping)
            or row.get("split", "train") != "train"
            or row.get("family") in held_out
            or not isinstance(row.get("graph_hash"), str)
            or len(row["graph_hash"]) != 64
        ):
            raise ValueError("pretraining topology schedule epoch is invalid")


def initialize_student_from_pretrain_parent(
    model: torch.nn.Module,
    target_cfg: Mapping[str, Any],
    path: str | Path,
    *,
    expected_sha256: str,
    data_fingerprint: str,
    split_id: str,
    train_indices: np.ndarray,
    seed: int,
    device: str,
) -> dict[str, Any]:
    """Validate the complete parent edge before copying only shared trunk tensors."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("pretraining parent requires an explicit SHA-256")
    try:
        int(expected_sha256, 16)
    except ValueError as error:
        raise ValueError("pretraining parent SHA-256 is malformed") from error
    actual_sha256 = sha256_file(source)
    if actual_sha256 != expected_sha256.lower():
        raise ValueError("pretraining parent checkpoint SHA-256 does not match")
    payload = torch.load(source, map_location=device, weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("pretraining parent checkpoint payload is malformed")
    if payload.get("checkpoint_schema") != PRETRAIN_CHECKPOINT_SCHEMA:
        raise ValueError("unsupported pretraining parent checkpoint schema")
    if payload.get("stage") != "multitask_pretrain":
        raise ValueError("initialization parent must be a multitask_pretrain checkpoint")
    if payload.get("pretraining_task") != PRETRAIN_TASK:
        raise ValueError("initialization parent crosses an unsupported task boundary")
    if payload.get("claim_scope") != PRETRAIN_CLAIM_SCOPE:
        raise ValueError("initialization parent claim scope is incompatible")
    if payload.get("seed") != int(seed):
        raise ValueError("pretraining parent seed differs from the official student seed")
    if payload.get("data_fingerprint") != data_fingerprint:
        raise ValueError("pretraining parent data fingerprint differs from current data")
    if payload.get("split_id") != split_id:
        raise ValueError("pretraining parent split fingerprint differs from current train split")
    source_contract = validate_pretrain_source_contract(
        payload.get("source_contract"),
        data_fingerprint=data_fingerprint,
        split_id=split_id,
        train_indices=train_indices,
    )
    task_provenance = payload.get("task_provenance")
    if not isinstance(task_provenance, Mapping) or task_provenance.get("split") != "train":
        raise ValueError("pretraining parent task provenance is missing the train boundary")
    if payload.get("task_provenance_sha256") != provenance_sha256(task_provenance):
        raise ValueError("pretraining parent task provenance SHA-256 is invalid")
    if task_provenance.get("seed") != int(seed):
        raise ValueError("pretraining parent task provenance seed differs from its stage seed")
    required_task_provenance = {
        "segments",
        "mask_ratio",
        "mask_mode",
        "forecast_horizon",
        "topology",
    }
    if not required_task_provenance.issubset(task_provenance):
        raise ValueError("pretraining parent temporal task provenance is incomplete")
    if task_provenance.get("mask_mode") not in {
        "point",
        "temporal_block",
        "node_block",
    }:
        raise ValueError("pretraining parent mask task is unsupported")
    mask_channels = task_provenance.get("mask_channels")
    if (
        not isinstance(mask_channels, list)
        or not mask_channels
        or any(not isinstance(channel, int) or channel < 0 for channel in mask_channels)
        or len(set(mask_channels)) != len(mask_channels)
    ):
        raise ValueError("pretraining parent mask-channel provenance is invalid")
    if int(task_provenance["segments"]) <= 0 or int(task_provenance["forecast_horizon"]) <= 0:
        raise ValueError("pretraining parent temporal task boundary is invalid")
    _validate_training_topology_schedule(
        payload.get("training_topology_schedule"),
        payload.get("training_topology_schedule_sha256"),
        task_provenance,
    )
    task_weights = payload.get("task_weights")
    expected_tasks = {"reconstruction", "forecast", "aggregation", "event"}
    if not isinstance(task_weights, Mapping) or set(task_weights) != expected_tasks:
        raise ValueError("pretraining parent task-head boundary is malformed")
    weights = np.asarray([task_weights[name] for name in sorted(expected_tasks)], dtype=float)
    if not np.isfinite(weights).all() or np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("pretraining parent task weights are invalid")
    auxiliary = payload.get("auxiliary_heads")
    if not isinstance(auxiliary, Mapping) or not auxiliary:
        raise ValueError("pretraining parent auxiliary-head boundary is missing")
    expected_auxiliary = {
        f"{head}.{parameter}"
        for head in ("reconstruction", "forecast", "aggregation")
        for parameter in ("weight", "bias")
    }
    if set(auxiliary) != expected_auxiliary:
        raise ValueError("pretraining parent auxiliary-head state is incompatible")
    expected_transfer = {
        "target_stages": ["student"],
        "state_payload": "model",
        "allowed_prefixes": list(SHARED_TRUNK_PREFIXES),
        "excluded_payload_keys": ["auxiliary_heads"],
    }
    if payload.get("transfer_contract") != expected_transfer:
        raise ValueError("pretraining parent transfer contract is incompatible")
    state = payload.get("model")
    cfg = payload.get("cfg")
    if not isinstance(state, Mapping) or not isinstance(cfg, Mapping):
        raise ValueError("pretraining parent is missing model or config")
    if any("auxiliary" in str(name) for name in state):
        raise ValueError("auxiliary head tensors must not appear in the shared model state")
    declared_manifest = payload.get("shared_trunk_manifest")
    if not isinstance(declared_manifest, Mapping):
        raise ValueError("pretraining parent is missing its shared trunk manifest")
    manifest = build_shared_trunk_manifest(state, cfg)
    if _jsonable(declared_manifest) != manifest:
        raise ValueError("pretraining parent shared trunk manifest is inconsistent")
    target_state = model.state_dict()
    target_manifest = build_shared_trunk_manifest(target_state, target_cfg)
    if manifest["architecture"] != target_manifest["architecture"]:
        raise ValueError("pretraining parent shared trunk architecture is incompatible")
    if manifest["tensors"] != target_manifest["tensors"]:
        raise ValueError("pretraining parent shared trunk tensor shapes are incompatible")
    transferred = sorted(manifest["tensors"])
    copied_state = dict(target_state)
    for name in transferred:
        copied_state[name] = state[name]
    model.load_state_dict(copied_state, strict=True)
    excluded = sorted(name for name in state if name not in transferred)
    return {
        "schema": INITIALIZATION_EDGE_SCHEMA,
        "kind": "multitask_shared_trunk_initialization",
        "checkpoint": str(source.resolve()),
        "checkpoint_sha256": actual_sha256,
        "source_stage": "multitask_pretrain",
        "target_stage": "student",
        "source_contract_sha256": source_contract["contract_sha256"],
        "task_provenance_sha256": payload["task_provenance_sha256"],
        "training_topology_schedule_sha256": payload.get(
            "training_topology_schedule_sha256"
        ),
        "shared_trunk_manifest_sha256": manifest["manifest_sha256"],
        "transferred_prefixes": list(SHARED_TRUNK_PREFIXES),
        "transferred_tensors": transferred,
        "excluded_model_tensors": excluded,
        "excluded_payload_keys": ["auxiliary_heads"],
    }


__all__ = [
    "INITIALIZATION_EDGE_SCHEMA",
    "PRETRAIN_CHECKPOINT_SCHEMA",
    "PRETRAIN_CLAIM_SCOPE",
    "PRETRAIN_TASK",
    "SHARED_TRUNK_PREFIXES",
    "build_pretrain_source_contract",
    "build_training_view_evidence",
    "build_shared_trunk_manifest",
    "initialize_student_from_pretrain_parent",
    "pretrain_checkpoint_contract_fields",
    "provenance_sha256",
    "validate_pretrain_source_contract",
    "validate_pretrain_source_contract_integrity",
]
