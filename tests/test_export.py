from pathlib import Path
from autorole.export.int8_export import export_model_header
from autorole.utils.config import load_config


def test_export_header(tmp_path):
    cfg = load_config('configs/default.yaml')
    out = tmp_path / 'weights.h'
    export_model_header(cfg, None, out)
    text = out.read_text()
    assert 'AUTOROLE_HIDDEN_DIM' in text
    assert 'static const int8_t' in text
