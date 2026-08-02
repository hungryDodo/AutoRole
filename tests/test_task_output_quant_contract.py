from __future__ import annotations

from copy import deepcopy

import pytest

from autorole.export.deploy_graph import lower_autorole_cell
from autorole.hardware.capacity_estimates import (
    deployment_config_sha256,
    deployment_quantization_contract,
    quantization_contract,
)
from autorole.hardware.capacity_space import shape_from_config
from autorole.train.deployable_contracts import (
    quality_deployment_contract,
    validate_quality_contract,
)
from autorole.utils.config import load_config


def _scaled_config() -> dict:
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["model"]["quantization"]["task_output_scale_log2"] = 1
    return cfg


def test_task_scale_v3_changes_deployment_identity_and_output_semantics() -> None:
    scaled = _scaled_config()
    baseline = deepcopy(scaled)
    baseline["model"]["quantization"]["task_output_scale_log2"] = 0

    contract = deployment_quantization_contract(scaled)

    assert quantization_contract(scaled) == "continuous_q7_task_scale_v3"
    assert contract["task_output_storage_scale"] == 1.0 / 64.0
    assert contract["task_output_representable_range"] == [-2.0, 1.984375]
    assert deployment_config_sha256(scaled) != deployment_config_sha256(baseline)


def test_task_scale_v3_reaches_static_compute_graph() -> None:
    cfg = _scaled_config()
    graph = lower_autorole_cell(
        cfg,
        shape_from_config(cfg),
        cmsis_output_tile=16,
        cmsis_message_batch=2,
        use_cmsis_nn=True,
    )
    task_head = next(op for op in graph.ops if op.name == "task_head")

    assert graph.metadata["quantization_contract"] == (
        "continuous_q7_task_scale_v3"
    )
    assert graph.metadata["task_output_scale_log2"] == 1
    assert task_head.attrs["task_output_scale_log2"] == 1


def test_scaled_task_output_rejects_non_qat_or_discrete_role_configs() -> None:
    float_cfg = _scaled_config()
    float_cfg["model"]["quantization"]["mode"] = "float"
    discrete_cfg = _scaled_config()
    discrete_cfg["roles"]["mode"] = "legacy_discrete"

    for cfg in (float_cfg, discrete_cfg):
        with pytest.raises(ValueError, match="continuous-role Q7"):
            quantization_contract(cfg)


@pytest.mark.parametrize("value", [-1, 8, True, 1.0])
def test_task_output_scale_rejects_values_outside_integer_domain(
    value: object,
) -> None:
    cfg = _scaled_config()
    cfg["model"]["quantization"]["task_output_scale_log2"] = value

    with pytest.raises(ValueError, match="integer from zero to seven"):
        quantization_contract(cfg)


def test_quality_contract_rejects_impossible_task_scale_metadata() -> None:
    contract = quality_deployment_contract(_scaled_config())
    contract["quantization_runtime_contract"][
        "task_output_representable_range"
    ] = [-1.0, 127.0 / 128.0]

    with pytest.raises(ValueError, match="invalid task-output quantization"):
        validate_quality_contract(contract)
