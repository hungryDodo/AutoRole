"""Tests for Phase 4.2b model data selection in firmware.

These tests verify that real candidate model binaries (model_data.cc / model_data.h)
have been generated and committed to the firmware repository for the board-profiling
targets: DSCNN_V2_SMALL and CNN1D_SMALL.
"""
import os
import json
import glob

PROFILER_COMPONENT = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler'
MODEL_DATA_DIR = os.path.join(PROFILER_COMPONENT, 'model_data')

# Required symbol names in model_data.h
REQUIRED_SYMBOLS = ['g_model_data', 'g_model_data_len']

# Max file size for model_data.cc (1MB — way larger than any flatbuffer here)
MAX_MODEL_DATA_CC_SIZE = 1 * 1024 * 1024


def _load_metadata(path):
    with open(path) as f:
        return json.load(f)


def _model_data_subdirs():
    """Find subdirectories under model_data/ that contain model_data.cc."""
    subdirs = []
    for entry in os.listdir(MODEL_DATA_DIR):
        subdir_path = os.path.join(MODEL_DATA_DIR, entry)
        if os.path.isdir(subdir_path) and os.path.isfile(os.path.join(subdir_path, 'model_data.cc')):
            subdirs.append(entry)
    return subdirs


def test_model_data_directory_exists():
    assert os.path.isdir(MODEL_DATA_DIR), f"model_data dir not found: {MODEL_DATA_DIR}"


def test_model_data_cc_exists_in_subdirs():
    """model_data.cc must exist in at least dscnn_v2_small and cnn1d_small subdirs."""
    subdirs = _model_data_subdirs()
    for name in ['dscnn_v2_small', 'cnn1d_small']:
        cc_path = os.path.join(MODEL_DATA_DIR, name, 'model_data.cc')
        assert os.path.isfile(cc_path), f"model_data.cc not found in {name}/: {cc_path}"


def test_model_data_h_exists_in_subdirs():
    """model_data.h must exist in at least dscnn_v2_small and cnn1d_small subdirs."""
    subdirs = _model_data_subdirs()
    for name in ['dscnn_v2_small', 'cnn1d_small']:
        h_path = os.path.join(MODEL_DATA_DIR, name, 'model_data.h')
        assert os.path.isfile(h_path), f"model_data.h not found in {name}/: {h_path}"


def test_model_data_cc_under_1mb():
    size = os.path.getsize(
        os.path.join(MODEL_DATA_DIR, 'dscnn_v2_small', 'model_data.cc')
    )
    assert size < MAX_MODEL_DATA_CC_SIZE, (
        f"dscnn_v2_small model_data.cc is {size} bytes — exceeds 1MB limit"
    )
    size_cnn = os.path.getsize(
        os.path.join(MODEL_DATA_DIR, 'cnn1d_small', 'model_data.cc')
    )
    assert size_cnn < MAX_MODEL_DATA_CC_SIZE, (
        f"cnn1d_small model_data.cc is {size_cnn} bytes — exceeds 1MB limit"
    )


def test_model_data_h_declares_expected_symbols():
    """model_data.h must declare g_model_data and g_model_data_len."""
    for name in ['dscnn_v2_small', 'cnn1d_small']:
        h_path = os.path.join(MODEL_DATA_DIR, name, 'model_data.h')
        with open(h_path) as f:
            content = f.read()
        for sym in REQUIRED_SYMBOLS:
            assert sym in content, f"{name}/model_data.h missing symbol '{sym}'"


def test_metadata_json_exists_in_subdirs():
    """metadata.json must exist in at least dscnn_v2_small and cnn1d_small subdirs."""
    for name in ['dscnn_v2_small', 'cnn1d_small']:
        json_path = os.path.join(MODEL_DATA_DIR, name, 'metadata.json')
        assert os.path.isfile(json_path), f"metadata.json not found in {name}/: {json_path}"


def test_metadata_json_valid():
    for name in ['dscnn_v2_small', 'cnn1d_small']:
        json_path = os.path.join(MODEL_DATA_DIR, name, 'metadata.json')
        data = _load_metadata(json_path)
        assert isinstance(data, dict), f"{name}/metadata.json must be a JSON object"


def test_metadata_has_required_fields():
    """metadata.json entries should have required profiling metadata fields."""
    required = ['model_name', 'params', 'tflite_size_bytes', 'sha256']
    for name in ['dscnn_v2_small', 'cnn1d_small']:
        json_path = os.path.join(MODEL_DATA_DIR, name, 'metadata.json')
        data = _load_metadata(json_path)
        for field in required:
            assert field in data, f"{name}/metadata.json missing field '{field}'"


def test_metadata_dscnn_v2_small_entry():
    """dscnn_v2_small metadata.json should describe a ds_cnn_v2 model."""
    json_path = os.path.join(MODEL_DATA_DIR, 'dscnn_v2_small', 'metadata.json')
    data = _load_metadata(json_path)
    assert data['model_name'] == 'dscnn_v2_small'
    assert 1000 < data['params'] < 20000, (
        f"dscnn_v2_small params={data['params']} out of expected range"
    )
    assert 0 < data['tflite_size_bytes'] < 100 * 1024


def test_metadata_cnn1d_small_entry():
    """cnn1d_small metadata.json should describe a cnn1d model."""
    json_path = os.path.join(MODEL_DATA_DIR, 'cnn1d_small', 'metadata.json')
    data = _load_metadata(json_path)
    assert data['model_name'] == 'cnn1d_small'
    assert 1000 < data['params'] < 10000, (
        f"cnn1d_small params={data['params']} out of expected range"
    )
    assert 0 < data['tflite_size_bytes'] < 100 * 1024


def test_sine_hello_world_is_NOT_default_board_target():
    """The default model for board profiling must be a real HAR model, not sine_hello_world.

    Phase 4.2a used sine_hello_world as an initial smoke target.
    Phase 4.2b must replace it with DSCNN_V2_SMALL or CNN1D_SMALL as the default.
    """
    # The Kconfig option AUTOROE_MODEL_PROFILER_MODEL defaults must not be SINE
    kconfig_path = os.path.join(PROFILER_COMPONENT, 'Kconfig.projbuild')
    with open(kconfig_path) as f:
        content = f.read()
    import re
    # Check that there's no default pointing to sine/hello_world
    sine_defaults = re.findall(r'default.*sine', content, re.IGNORECASE)
    assert len(sine_defaults) == 0, (
        f"Kconfig has default pointing to sine model: {sine_defaults}. "
        f"Must default to DSCNN_V2_SMALL or CNN1D_SMALL."
    )


def test_kconfig_has_model_selection_option():
    """Kconfig must expose AUTOROE_MODEL_PROFILER_MODEL to select which model to build."""
    kconfig_path = os.path.join(PROFILER_COMPONENT, 'Kconfig.projbuild')
    with open(kconfig_path) as f:
        content = f.read()
    assert 'AUTOROE_MODEL_PROFILER_MODEL' in content, (
        "Kconfig missing AUTOROE_MODEL_PROFILER_MODEL option — "
        "board needs to select between DSCNN_V2_SMALL / CNN1D_SMALL / etc."
    )


def test_kconfig_model_option_supports_dscnn_v2_small():
    """Kconfig AUTOROE_MODEL_PROFILER_MODEL must list DSCNN_V2_SMALL."""
    kconfig_path = os.path.join(PROFILER_COMPONENT, 'Kconfig.projbuild')
    with open(kconfig_path) as f:
        content = f.read()
    assert 'DSCNN_V2_SMALL' in content or 'ds_cnn_v2' in content, (
        "Kconfig model option must support DSCNN_V2_SMALL"
    )


def test_kconfig_model_option_supports_cnn1d_small():
    """Kconfig AUTOROE_MODEL_PROFILER_MODEL must list CNN1D_SMALL."""
    kconfig_path = os.path.join(PROFILER_COMPONENT, 'Kconfig.projbuild')
    with open(kconfig_path) as f:
        content = f.read()
    assert 'CNN1D_SMALL' in content or 'cnn1d' in content, (
        "Kconfig model option must support CNN1D_SMALL"
    )


def test_kconfig_model_option_defaults_to_dscnn_v2_small():
    """Default AUTOROE_MODEL_PROFILER_MODEL must be DSCNN_V2_SMALL, not SINE."""
    kconfig_path = os.path.join(PROFILER_COMPONENT, 'Kconfig.projbuild')
    with open(kconfig_path) as f:
        content = f.read()
    import re
    # Find default lines for the model option
    defaults = re.findall(r'default\s+(\w+)', content)
    for d in defaults:
        assert 'SINE' not in d.upper(), (
            f"Kconfig default model is '{d}' — should default to DSCNN_V2_SMALL for Phase 4.2b"
        )


def test_no_hardcoded_absolute_paths_in_model_data_cc():
    """model_data.cc must not contain hardcoded /home/user or other absolute paths —
    portable firmware build requirement."""
    # Only check .cc and .h files — metadata.json output_dir fields legitimately
    # contain local absolute paths on the generation machine.
    for name in ['dscnn_v2_small', 'cnn1d_small']:
        for fname in ['model_data.cc', 'model_data.h']:
            fpath = os.path.join(MODEL_DATA_DIR, name, fname)
            with open(fpath) as f:
                content = f.read()
            assert '/home/' not in content, f"{name}/{fname} contains hardcoded /home/ path"
            assert '/Users/' not in content, f"{name}/{fname} contains hardcoded /Users/ path"
            assert 'C:\\' not in content, f"{name}/{fname} contains Windows absolute path"


def test_dscnn_v2_small_model_data_exists():
    """DSCNN_V2_SMALL model_data subdirectory must exist for board profiling."""
    subdirs = _model_data_subdirs()
    assert 'dscnn_v2_small' in subdirs, (
        f"No dscnn_v2_small model_data subdirectory found. Found: {subdirs}. "
        f"Run model export and commit model_data/dscnn_v2_small/ to firmware."
    )


def test_cnn1d_small_model_data_exists():
    """CNN1D_SMALL model_data subdirectory must exist for board profiling."""
    subdirs = _model_data_subdirs()
    assert 'cnn1d_small' in subdirs, (
        f"No cnn1d_small model_data subdirectory found. Found: {subdirs}. "
        f"Run model export and commit model_data/cnn1d_small/ to firmware."
    )