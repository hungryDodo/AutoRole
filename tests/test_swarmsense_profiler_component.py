"""Tests for swarmsense_profiler component."""
import os

def test_profiler_component_dir():
    assert os.path.isdir('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler')

def test_profiler_cmake():
    assert os.path.isfile(
        'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt'
    )

def test_profiler_header():
    assert os.path.isfile(
        'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/include/swarmsense_model_profiler.h'
    )

def test_profiler_source():
    assert os.path.isfile(
        'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler_stub.c'
    )

def test_profiler_readme():
    assert os.path.isfile(
        'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/README.md'
    )

def test_profiler_header_defines_profiler_init():
    with open('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/include/swarmsense_model_profiler.h') as f:
        content = f.read()
    assert 'model_profiler_init' in content

def test_profiler_header_defines_profiler_invoke():
    # The profiler provides model_profiler_invoke for running inference
    with open('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/include/swarmsense_model_profiler.h') as f:
        content = f.read()
    assert 'model_profiler_invoke' in content

def test_profiler_c_source_is_stub():
    with open('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler_stub.c') as f:
        content = f.read()
    # Stub implementation
    assert 'stub' in content.lower()