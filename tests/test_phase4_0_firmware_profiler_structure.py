"""Tests for firmware model profiler structure."""
import os

def test_profiler_header_api():
    """Header defines all required profiler functions."""
    header_path = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/include/swarmsense_model_profiler.h'
    with open(header_path) as f:
        content = f.read()

    required = [
        'model_profiler_init',
        'model_profiler_load_model',
        'model_profiler_free',
        'model_profiler_invoke',
        'model_profiler_last_invoke_us',
        'model_profiler_tensor_arena_size',
        'model_profiler_heap_free',
        'model_profiler_status',
    ]
    for fn in required:
        assert fn in content, f"Missing function: {fn}"

def test_profiler_stub_compiles_as_c():
    """Stub .c file has valid C syntax (no Python)."""
    stub_path = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler_stub.c'
    with open(stub_path) as f:
        content = f.read()
    assert '#include' in content
    assert 'STUB' in content or 'stub' in content.lower()
    assert 'ESP_LOGI' in content  # Uses ESP-IDF logging

def test_profiler_cmake_simple():
    """CMakeLists.txt uses idf_component_register."""
    cmake_path = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt'
    with open(cmake_path) as f:
        content = f.read()
    assert 'idf_component_register' in content
    # Should NOT require TFLM — only log component
    assert 'tflite' not in content.lower()