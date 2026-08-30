from pathlib import Path

import re

import numpy as np
import torch
import pytest

from autorole.data.types import NormalizationStats, SensorGraphData, SplitInfo, save_sensor_graph
from autorole.export.calibration import (
    collect_activation_stats,
    collect_input_q7_diagnostics,
    write_activation_header,
)
from autorole.export.int8_export import export_model_header
from autorole.models.cell import AutoRoleCell
from autorole.models.quant import Q7_SCALE, quantize_array_q7
from autorole.utils.config import load_config


def _header_int8_array(text: str, name: str) -> np.ndarray:
    match = re.search(
        rf"static const int8_t {re.escape(name)}\[\d+\] = \{{([^}}]*)\}};",
        text,
    )
    assert match is not None
    return np.fromstring(match.group(1), sep=",", dtype=np.int16).astype(np.int8)


def test_export_header(tmp_path):
    cfg = load_config('configs/default.yaml')
    out = tmp_path / 'weights.h'
    export_model_header(cfg, None, out)
    text = out.read_text()
    assert 'AUTOROLE_HIDDEN_DIM' in text
    assert 'AUTOROLE_TASK_DIM' in text
    assert 'AUTOROLE_META_DIM' in text
    assert 'AUTOROLE_SENSOR_EMBED_DIM' in text
    assert 'AUTOROLE_MSG_EMBED_DIM' in text
    assert '#define AUTOROLE_MAX_NEIGHBORS 6' in text
    assert '#define AUTOROLE_STATE_DEPTH 2' in text
    assert '#elif AUTOROLE_SENSOR_DIM != 3' in text
    assert 'AUTOROLE_SENSOR_DIM disagrees with exported weights' in text
    assert 'static const int8_t' in text
    assert '#define AUTOROLE_QUANT_CONTRACT_Q7_V1 1' in text
    assert '#define AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2 0' in text
    assert '#define AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7 0' in text
    assert '#define AUTOROLE_ROLE_ACTION_CONTRACT_LEGACY_Q8_V1 1' in text
    assert '#define AUTOROLE_Q7_FRACTION_BITS 7' in text
    assert '#define AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT 0' in text
    assert '#define AUTOROLE_EXPORT_QAT_Q7 0' in text
    assert 'static const uint8_t autorole_legacy_action_table_q8[25]' in text
    assert '{15, 0, 15, 0, 0, 63, 63, 63, 26, 26' in text
    assert 'rounding=half_away_from_zero' in text


def test_export_rejects_simulation_only_edge_weight_link_contract(tmp_path):
    cfg = load_config('configs/default.yaml')
    cfg.setdefault('hardware', {})['mailbox_link_quality_mode'] = 'edge_weight'
    with pytest.raises(ValueError, match='simulation-only'):
        export_model_header(cfg, None, tmp_path / 'weights.h')


def test_export_uses_checkpoint_config_for_model_shape(tmp_path):
    cfg = load_config('configs/default.yaml')
    checkpoint_cfg = load_config('configs/default.yaml')
    checkpoint_cfg['model']['hidden_dim'] = 8
    checkpoint_cfg['model']['message_dim'] = 4
    checkpoint_cfg['model']['sensor_embed_dim'] = 8
    checkpoint_cfg['model']['msg_embed_dim'] = 8
    model = AutoRoleCell(checkpoint_cfg)
    checkpoint = tmp_path / 'small.pt'
    torch.save(
        {
            'model': model.state_dict(),
            'cfg': checkpoint_cfg,
            'stage': 'qat',
            'data_fingerprint': 'fixture-data-fingerprint',
        },
        checkpoint,
    )

    out = tmp_path / 'weights_small.h'
    export_model_header(cfg, checkpoint, out)

    text = out.read_text()
    assert '#define AUTOROLE_HIDDEN_DIM 8' in text
    assert '#define AUTOROLE_MESSAGE_DIM 4' in text
    assert '#define AUTOROLE_MAX_NEIGHBORS 6' in text
    assert '#define AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT 1' in text
    assert '#define AUTOROLE_EXPORT_DATA_FINGERPRINT "fixture-data-fingerprint"' in text
    assert '#define AUTOROLE_EXPORT_CHECKPOINT_STAGE "qat"' in text


def test_continuous_role_export_declares_v2_message_contract(tmp_path):
    cfg = load_config('configs/qat_q7_smoke.yaml')
    out = tmp_path / 'weights_continuous.h'

    export_model_header(cfg, None, out)

    text = out.read_text()
    assert '#define AUTOROLE_QUANT_CONTRACT_Q7_V1 0' in text
    assert '#define AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2 1' in text
    assert '#define AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_TASK_SCALE_V3 0' in text
    assert '#define AUTOROLE_TASK_OUTPUT_SCALE_LOG2 0' in text
    assert '#define AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7 1' in text
    assert '#define AUTOROLE_ROLE_ACTION_CONTRACT_CONTINUOUS_Q7_V1 1' in text
    assert '#define AUTOROLE_EXPORT_CHECKPOINT_SHA256 "untrained"' in text


def test_unified_initializer_is_exported_as_q7_with_dense_heads(tmp_path):
    cfg = load_config("configs/continuous_role_unified.yaml")
    out = tmp_path / "weights_unified.h"

    export_model_header(cfg, None, out)

    text = out.read_text(encoding="utf-8")
    rng = np.random.default_rng(cfg["seed"])
    role_count = cfg["model"]["role_count"]
    hidden_dim = cfg["model"]["hidden_dim"]
    expected_weight = rng.uniform(-2.0, 2.0, (role_count, hidden_dim)).astype(
        np.float32
    )
    expected_bias = rng.uniform(-2.0, 2.0, (role_count,)).astype(np.float32)
    expected_weight_q7, _ = quantize_array_q7(expected_weight)
    expected_bias_q7, _ = quantize_array_q7(expected_bias)

    np.testing.assert_array_equal(
        _header_int8_array(text, "autorole_role_head_weight"),
        expected_weight_q7.reshape(-1),
    )
    np.testing.assert_array_equal(
        _header_int8_array(text, "autorole_role_head_bias"),
        expected_bias_q7,
    )
    assert "#define AUTOROLE_CONDITIONAL_HEAD_EXECUTION 0" in text
    assert (
        "#define AUTOROLE_CONDITIONAL_HEAD_EXECUTION_MODE_SCHEDULED_DUTY_CYCLE 0"
        in text
    )


def test_scaled_task_output_declares_v3_contract(tmp_path):
    cfg = load_config('configs/qat_q7_smoke.yaml')
    cfg['model']['quantization']['task_output_scale_log2'] = 1
    out = tmp_path / 'weights_scaled_task.h'

    export_model_header(cfg, None, out)

    text = out.read_text()
    assert '#define AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2 0' in text
    assert '#define AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_TASK_SCALE_V3 1' in text
    assert '#define AUTOROLE_TASK_OUTPUT_SCALE_LOG2 1' in text


def test_activation_calibration_header(tmp_path):
    cfg = load_config('configs/default.yaml')
    stats = collect_activation_stats(cfg, None, steps=2)
    out = tmp_path / 'activation_scales.h'
    write_activation_header(stats, out)

    text = out.read_text()
    assert 'AUTOROLE_ACTIVATION_SCALES_DIAGNOSTIC_ONLY' in text
    assert 'AUTOROLE_ACT_SENSOR_INPUT_SCALE' in text
    assert 'AUTOROLE_ACT_STATE_UPDATE_2_SCALE' in text
    assert 'AUTOROLE_ACT_TASK_LOGITS_SCALE' in text


def test_activation_calibration_uses_checkpoint_sensor_shape(tmp_path):
    cfg = load_config('configs/qat_q7_smoke.yaml')
    cfg['model']['sensor_dim'] = 2
    model = AutoRoleCell(cfg)
    checkpoint = tmp_path / 'sensor_two.pt'
    torch.save({'model': model.state_dict(), 'cfg': cfg}, checkpoint)

    stats = collect_activation_stats(load_config('configs/default.yaml'), checkpoint, steps=2)

    assert stats['sensor_input'] >= 0


def test_q7_quantization_uses_half_away_rounding_and_saturation():
    values = torch.tensor([-2.0, -1.5 / 128, -0.5 / 128, 0.5 / 128, 1.5 / 128, 2.0]).numpy()
    quantized, scale = quantize_array_q7(values)

    assert scale == Q7_SCALE
    assert quantized.tolist() == [-128, -2, -1, 1, 2, 127]


def test_input_q7_diagnostics_use_only_observed_split_values(tmp_path):
    x = torch.tensor(
        [[[-2.0, 0.25]], [[0.5, 4.0]], [[0.0, 8.0]]], dtype=torch.float32
    ).numpy()
    mask = torch.tensor(
        [[[1.0, 1.0]], [[1.0, 0.0]], [[1.0, 1.0]]], dtype=torch.float32
    ).numpy()
    data = SensorGraphData(
        x=x,
        mask=mask,
        timestamps=torch.arange(3).numpy(),
        node_ids=["node"],
        channel_names=["a", "b"],
        normalization=NormalizationStats(
            mean=torch.zeros(2).numpy(),
            std=torch.ones(2).numpy(),
            channel_names=["a", "b"],
        ),
        split=SplitInfo(
            train=torch.tensor([0, 1]).numpy(),
            val=torch.tensor([2]).numpy(),
            test=torch.empty(0, dtype=torch.int64).numpy(),
        ),
    )
    processed = tmp_path / "processed"
    save_sensor_graph(data, processed)

    report = collect_input_q7_diagnostics(processed, split="train")

    assert report["overall"]["observed_count"] == 3
    assert report["overall"]["outside_q7_range_count"] == 1
    assert report["channels"]["b"]["observed_count"] == 1
