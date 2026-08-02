"""Weight-source provenance for capacity and deployment firmware builds."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import torch

from autorole.hardware.capacity_estimates import deployment_config_sha256
from autorole.hardware.capacity_space import shape_from_config
from autorole.train.checkpoint_evaluation import evaluation_protocol_current
from autorole.train.evaluation import EVALUATION_PROTOCOL
from autorole.utils.provenance import file_evidence


def bind_checkpoint_sensor_input(cfg: dict, checkpoint: Path) -> dict:
    """Bind the data-fitted front-end without trusting other checkpoint config fields."""

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    checkpoint_cfg = payload.get("cfg")
    if not isinstance(checkpoint_cfg, dict):
        raise ValueError("checkpoint is missing its resolved config")
    source_quantization = checkpoint_cfg.get("model", {}).get("quantization", {})
    if "sensor_input" not in source_quantization:
        return cfg
    bound = deepcopy(cfg)
    target_quantization = bound.setdefault("model", {}).setdefault(
        "quantization", {}
    )
    target_quantization["sensor_input"] = deepcopy(source_quantization["sensor_input"])
    return bound


def checkpoint_weight_source(
    checkpoint: Path, expected_cfg: dict
) -> tuple[dict[str, object], dict[str, object]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    checkpoint_cfg = payload.get("cfg")
    if (
        payload.get("stage") != "qat"
        or not isinstance(checkpoint_cfg, dict)
        or shape_from_config(checkpoint_cfg) != shape_from_config(expected_cfg)
        or deployment_config_sha256(checkpoint_cfg)
        != deployment_config_sha256(expected_cfg)
        or checkpoint_cfg.get("model", {}).get("quantization", {}).get("mode")
        != "qat_q7"
    ):
        raise ValueError("checkpoint is not a shape- and deployment-matched QAT artifact")
    manifest_path = checkpoint.parent / "run_manifest.json"
    evaluation_path = checkpoint.parent / "evaluation.json"
    checkpoint_record = file_evidence(
        checkpoint, purpose="qat_checkpoint_weight_source", reproducible=False
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evaluation_record = file_evidence(
        evaluation_path, purpose="quality_evaluation", reproducible=False
    )
    direct_fields = (
        "stage",
        "task",
        "seed",
        "data_fingerprint",
        "split_id",
        "chain_id",
        "config_fingerprint",
    )
    if (
        checkpoint_record["sha256"] != manifest.get("checkpoint_sha256")
        or any(payload.get(name) != manifest.get(name) for name in direct_fields)
        or not evaluation_protocol_current(evaluation_path)
        or manifest.get("evaluation_protocol") != EVALUATION_PROTOCOL
        or manifest.get("evaluation_sha256") != evaluation_record["sha256"]
        or manifest.get("evaluation_checkpoint_sha256")
        != checkpoint_record["sha256"]
    ):
        raise ValueError("checkpoint evaluation/lineage contract is stale or inconsistent")
    identity = {
        "schema": "autorole.capacity-weight-source-v1",
        "kind": "qat_checkpoint",
        "checkpoint_sha256": checkpoint_record["sha256"],
        "stage": payload.get("stage"),
        "data_fingerprint": payload.get("data_fingerprint"),
        "split_id": payload.get("split_id"),
        "chain_id": payload.get("chain_id"),
        "config_fingerprint": payload.get("config_fingerprint"),
    }
    return (
        {
            **identity,
            "checkpoint": checkpoint_record,
            "run_manifest": file_evidence(
                manifest_path, purpose="training_lineage_manifest", reproducible=False
            ),
            "evaluation": evaluation_record,
        },
        identity,
    )


__all__ = ["bind_checkpoint_sensor_input", "checkpoint_weight_source"]
