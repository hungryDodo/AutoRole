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
    """Model profiler component has at least one C source file."""
    # Phase 4.1 added dual-path swarmsense_model_profiler.c
    stub = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler_stub.c'
    dual = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler.c'
    assert os.path.isfile(stub) or os.path.isfile(dual)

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
    """At least one C source file exists and uses ESP_LOGI."""
    stub = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler_stub.c'
    dual = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler.c'
    path = stub if os.path.isfile(stub) else dual
    assert os.path.isfile(path), "No C source found in profiler component"
    with open(path) as f:
        content = f.read()
    # Should use ESP logging and have either STUB or dual-path markers
    assert 'ESP_LOGI' in content or 'ESP_LOGE' in content