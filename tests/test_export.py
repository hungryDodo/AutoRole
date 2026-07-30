from pathlib import Path
import torch

from autorole.export.calibration import collect_activation_stats, write_activation_header
from autorole.export.int8_export import export_model_header
from autorole.models.cell import AutoRoleCell
from autorole.models.quant import Q7_SCALE, quantize_array_q7
from autorole.utils.config import load_config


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
    assert 'static const int8_t' in text
    assert '#define AUTOROLE_QUANT_CONTRACT_Q7_V1 1' in text
    assert '#define AUTOROLE_Q7_FRACTION_BITS 7' in text
    assert '#define AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT 0' in text
    assert '#define AUTOROLE_EXPORT_QAT_Q7 0' in text
    assert 'rounding=half_away_from_zero' in text


def test_export_uses_checkpoint_config_for_model_shape(tmp_path):
    cfg = load_config('configs/default.yaml')
    checkpoint_cfg = load_config('configs/default.yaml')
    checkpoint_cfg['model']['hidden_dim'] = 8
    checkpoint_cfg['model']['message_dim'] = 4
    checkpoint_cfg['model']['sensor_embed_dim'] = 8
    checkpoint_cfg['model']['msg_embed_dim'] = 8
    model = AutoRoleCell(checkpoint_cfg)
    checkpoint = tmp_path / 'small.pt'
    torch.save({'model': model.state_dict(), 'cfg': checkpoint_cfg}, checkpoint)

    out = tmp_path / 'weights_small.h'
    export_model_header(cfg, checkpoint, out)

    text = out.read_text()
    assert '#define AUTOROLE_HIDDEN_DIM 8' in text
    assert '#define AUTOROLE_MESSAGE_DIM 4' in text
    assert '#define AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT 1' in text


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


def test_q7_quantization_uses_half_away_rounding_and_saturation():
    values = torch.tensor([-2.0, -1.5 / 128, -0.5 / 128, 0.5 / 128, 1.5 / 128, 2.0]).numpy()
    quantized, scale = quantize_array_q7(values)

    assert scale == Q7_SCALE
    assert quantized.tolist() == [-128, -2, -1, 1, 2, 127]
