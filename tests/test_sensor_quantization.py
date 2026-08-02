from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autorole.export.int8_export import export_model_header
from autorole.models.cell import AutoRoleCell
from autorole.models.sensor_quantization import (
    build_affine_q7_sensor_contract,
    legacy_prequantized_q7_contract,
    quantize_raw_sensor_q7,
    sensor_input_contract_from_config,
    validate_sensor_input_contract,
)
from autorole.data.types import NormalizationStats
from autorole.utils.config import load_config


def _data():
    return SimpleNamespace(
        x=np.zeros((3, 1, 2), dtype=np.float32),
        normalization=NormalizationStats(
            mean=np.asarray([10.0, -2.0], dtype=np.float32),
            std=np.asarray([4.0, 8.0], dtype=np.float32),
            channel_names=["temperature", "pressure"],
            contract={"method": "q7_robust_symmetric", "fit_split": "train_only"},
        ),
    )


def test_affine_sensor_contract_is_config_owned_and_canonical() -> None:
    contract = build_affine_q7_sensor_contract(_data())
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["model"]["sensor_dim"] = 2
    cfg["model"]["quantization"]["sensor_input"] = contract

    assert sensor_input_contract_from_config(cfg) == contract
    assert contract["encoding"] == "affine_normalize_then_q0.7"
    assert contract["denominator"] == [4.0, 8.0]
    assert contract["normalization_contract"]["fit_split"] == "train_only"


def test_missing_contract_remains_an_explicit_legacy_baseline() -> None:
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    expected = legacy_prequantized_q7_contract(cfg["model"]["sensor_dim"])

    assert sensor_input_contract_from_config(cfg) == expected
    assert "unspecified_frontend" in expected["encoding"]


def test_exported_header_binds_affine_sensor_frontend(tmp_path: Path) -> None:
    cfg = deepcopy(load_config("configs/qat_q7_smoke.yaml"))
    cfg["model"]["sensor_dim"] = 2
    cfg["model"]["quantization"]["sensor_input"] = build_affine_q7_sensor_contract(
        _data()
    )
    model = AutoRoleCell(cfg)
    checkpoint = tmp_path / "qat.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg}, checkpoint)

    header = tmp_path / "weights.h"
    export_model_header(cfg, checkpoint, header)
    text = header.read_text(encoding="utf-8")
    assert "AUTOROLE_SENSOR_FRONTEND_AFFINE_Q7 1" in text
    assert "autorole_sensor_normalization_mean[2] = {10.0f, -2.0f}" in text
    assert "autorole_sensor_normalization_denominator[2] = {4.0f, 8.0f}" in text


def test_raw_sensor_reference_uses_q7_rounding_and_saturation() -> None:
    contract = build_affine_q7_sensor_contract(_data())
    raw = np.asarray(
        [
            [10.0, -2.0],
            [12.0, -10.0],
            [6.0, 6.0],
            [10.015625, -2.03125],
        ]
    )

    np.testing.assert_array_equal(
        quantize_raw_sensor_q7(raw, contract),
        np.asarray([[0, 0], [64, -128], [-128, 127], [1, -1]], dtype=np.int8),
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda value: value.update(denominator=[1.0]),
        lambda value: value.update(denominator=[1.0, 0.0]),
        lambda value: value.update(channel_names=["same", "same"]),
        lambda value: value.update(rounding="ties_to_even"),
    ],
)
def test_affine_sensor_contract_fails_closed(change) -> None:
    contract = build_affine_q7_sensor_contract(_data())
    change(contract)
    with pytest.raises(ValueError):
        validate_sensor_input_contract(contract, 2)
