"""Explicit float-parent to Q7 graph conversion for reconstruction evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

from autorole.data.types import SensorGraphData
from autorole.models.sensor_quantization import build_affine_q7_sensor_contract


def ptq_q7_reconstruction_payload(
    data: SensorGraphData, checkpoint: Mapping
) -> dict:
    """Return an in-memory PTQ-Q7 view without rewriting the float checkpoint."""

    source_stage = checkpoint.get("stage")
    if source_stage not in {"multitask_pretrain", "neighbor_recovery_finetune"}:
        raise ValueError("PTQ reconstruction requires a float multi-task parent")
    if checkpoint.get("deployable_reconstruction_head") is not True:
        raise ValueError("PTQ reconstruction requires the deployable task head")
    source_cfg = checkpoint.get("cfg")
    state = checkpoint.get("model")
    if not isinstance(source_cfg, Mapping) or not isinstance(state, Mapping):
        raise ValueError("PTQ reconstruction parent is missing cfg/model")
    source_mode = (
        source_cfg.get("model", {}).get("quantization", {}).get("mode", "float")
    )
    if source_mode != "float":
        raise ValueError("PTQ reconstruction parent is not a float checkpoint")
    output = deepcopy(dict(checkpoint))
    cfg = deepcopy(dict(source_cfg))
    quantization = cfg["model"].setdefault("quantization", {})
    quantization.update(
        enabled=True,
        mode="qat_q7",
        int_bits=8,
        sensor_input=build_affine_q7_sensor_contract(data),
    )
    output["cfg"] = cfg
    output["stage"] = "multitask_ptq"
    output["quantization_transform"] = {
        "schema": "autorole.reconstruction-ptq-transform.v1",
        "source_stage": str(source_stage),
        "source_quantization_mode": "float",
        "evaluation_quantization_mode": "qat_q7",
        "weights_updated": False,
        "source_checkpoint_immutable": True,
    }
    return output


__all__ = ["ptq_q7_reconstruction_payload"]
