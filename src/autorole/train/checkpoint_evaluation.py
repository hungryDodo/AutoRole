"""Fail-closed reevaluation of saved official-stage checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from autorole.data.types import load_sensor_graph
from autorole.models.cell import AutoRoleCell
from autorole.models.teacher import CentralizedTeacher
from autorole.train.checkpoints import (
    config_fingerprint,
    processed_fingerprint,
    sha256_file,
    split_fingerprint,
)
from autorole.train.evaluation import EVALUATION_PROTOCOL, evaluate_model_splits
from autorole.train.staged_training import make_task_arrays


PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DIRECT_FIELDS = (
    "stage",
    "task",
    "seed",
    "data_fingerprint",
    "split_id",
    "chain_id",
    "config_fingerprint",
)


def _recorded_path(value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("run manifest contains an invalid artifact path")
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def evaluation_protocol_current(path: str | Path) -> bool:
    """Return whether every split records the causal recurrent v2 protocol."""

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(payload, Mapping) and all(
        isinstance(payload.get(split), Mapping)
        and payload[split].get("evaluation_protocol") == EVALUATION_PROTOCOL
        for split in ("train", "val", "test")
    )


def reevaluate_stage_checkpoint(
    checkpoint: str | Path,
    *,
    device: str,
    max_steps_per_split: int | None = None,
) -> dict[str, object]:
    """Recompute evaluation.json without changing checkpoint parameters."""

    checkpoint_path = Path(checkpoint).resolve()
    manifest_path = checkpoint_path.parent / "run_manifest.json"
    evaluation_path = checkpoint_path.parent / "evaluation.json"
    if not checkpoint_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(checkpoint_path if not checkpoint_path.is_file() else manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("run manifest root must be an object")
    if _recorded_path(manifest.get("checkpoint")) != checkpoint_path:
        raise ValueError("run manifest checkpoint path disagrees with reevaluation target")
    if _recorded_path(manifest.get("evaluation")) != evaluation_path:
        raise ValueError("run manifest evaluation path is not checkpoint-local")
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != manifest.get("checkpoint_sha256"):
        raise ValueError("checkpoint SHA-256 disagrees with its run manifest")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("cfg"), dict):
        raise ValueError("stage checkpoint is missing its resolved config")
    cfg = payload["cfg"]
    if config_fingerprint(cfg) != payload.get("config_fingerprint"):
        raise ValueError("checkpoint config fingerprint is inconsistent")
    if any(payload.get(name) != manifest.get(name) for name in _DIRECT_FIELDS):
        raise ValueError("checkpoint and run-manifest lineage disagree")

    processed = _recorded_path(manifest.get("processed"))
    data = load_sensor_graph(processed)
    if processed_fingerprint(processed) != payload.get("data_fingerprint"):
        raise ValueError("processed data fingerprint disagrees with checkpoint")
    if split_fingerprint(data.split.train) != payload.get("split_id"):
        raise ValueError("processed train split fingerprint disagrees with checkpoint")
    x, mask, target, target_mask, mode = make_task_arrays(
        data, cfg, str(payload["task"])
    )
    stage = str(payload["stage"])
    model: torch.nn.Module
    if stage == "teacher":
        model = CentralizedTeacher(cfg)
    elif stage in {"student", "autorole", "qat"}:
        model = AutoRoleCell(cfg)
    else:
        raise ValueError(f"unsupported checkpoint stage: {stage}")
    model.load_state_dict(payload["model"], strict=True)
    model.to(device)

    class_weights = manifest.get("class_weights")
    if mode == "classification":
        if not isinstance(class_weights, list) or len(class_weights) != 2:
            raise ValueError("classification reevaluation needs recorded class weights")
        weight_array = np.asarray(class_weights, dtype=np.float32)
    else:
        weight_array = None
    if max_steps_per_split is None and manifest.get("run_kind") != "official":
        max_steps_per_split = int(
            cfg.get("evaluation", {}).get("max_steps_per_split", 512)
        )
    evaluation = evaluate_model_splits(
        model,
        stage=stage,
        data=data,
        cfg=cfg,
        x=x,
        mask=mask,
        target=target,
        target_mask=target_mask,
        mode=mode,
        device=device,
        class_weights=weight_array,
        max_steps_per_split=max_steps_per_split,
    )
    previous_sha256 = sha256_file(evaluation_path) if evaluation_path.is_file() else None
    evaluation_path.write_text(
        json.dumps(evaluation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    evaluation_sha256 = sha256_file(evaluation_path)
    if previous_sha256 is not None and previous_sha256 != evaluation_sha256:
        manifest.setdefault("superseded_evaluation_sha256", previous_sha256)
    manifest.update(
        {
            "evaluation_protocol": EVALUATION_PROTOCOL,
            "evaluation_sha256": evaluation_sha256,
            "evaluation_checkpoint_sha256": checkpoint_sha256,
            "evaluation_recomputed_from_checkpoint": True,
        }
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "evaluation": str(evaluation_path),
        "evaluation_sha256": evaluation_sha256,
        "previous_evaluation_sha256": previous_sha256,
        "evaluation_protocol": EVALUATION_PROTOCOL,
        "max_steps_per_split": max_steps_per_split,
        "metrics": evaluation,
    }


__all__ = ["evaluation_protocol_current", "reevaluate_stage_checkpoint"]
