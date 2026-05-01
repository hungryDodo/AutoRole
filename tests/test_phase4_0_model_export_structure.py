"""Tests for Phase 4.0 model export module structure."""
import os
import pytest

def test_model_export_dir_exists():
    """swarm_sense/export/model/ directory exists."""
    assert os.path.isdir('swarm_sense/export/model')

def test_model_defs_exists():
    """model_defs.py exists."""
    assert os.path.isfile('swarm_sense/export/model/model_defs.py')

def test_export_tflite_exists():
    """export_tflite.py exists."""
    assert os.path.isfile('swarm_sense/export/model/export_tflite.py')

def test_configs_exist():
    """DS-CNN, MLP, CNN1D config YAML files exist."""
    base = 'swarm_sense/export/model/configs'
    for name in ['dscnn_random.yaml', 'mlp_random.yaml', 'cnn1d_random.yaml']:
        assert os.path.isfile(os.path.join(base, name)), f"{name} missing"

def test_c_array_script_exists():
    """generate_c_array.py exists."""
    assert os.path.isfile('swarm_sense/export/model/generate_c_array.py')

def test_model_profiler_component_exists():
    """Firmware model profiler component exists."""
    assert os.path.isdir('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler')

def test_model_profiler_cmake():
    """Model profiler CMakeLists.txt exists."""
    assert os.path.isfile(
        'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt'
    )

def test_model_profiler_header():
    """Model profiler header exists."""
    assert os.path.isfile(
        'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/include/swarmsense_model_profiler.h'
    )

def test_model_profiler_stub():
    """Model profiler stub .c or dual-path .c exists."""
    # Phase 4.1 added swarmsense_model_profiler.c (dual-path)
    # Either the old stub or the new dual-path file is acceptable
    stub = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler_stub.c'
    dual = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler.c'
    assert os.path.isfile(stub) or os.path.isfile(dual)