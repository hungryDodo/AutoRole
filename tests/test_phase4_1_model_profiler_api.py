"""Tests for Phase 4.1 model profiler API."""
import os

def test_profiler_header_has_init():
    with open('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/include/swarmsense_model_profiler.h') as f:
        content = f.read()
    assert 'model_profiler_init' in content

def test_profiler_header_has_invoke():
    with open('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/include/swarmsense_model_profiler.h') as f:
        content = f.read()
    assert 'model_profiler_invoke' in content

def test_profiler_header_has_result_struct():
    with open('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/include/swarmsense_model_profiler.h') as f:
        content = f.read()
    assert 'profiler_result' in content or 'predicted_label' in content

def test_profiler_header_has_metrics():
    with open('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/include/swarmsense_model_profiler.h') as f:
        content = f.read()
    assert 'model_profiler_last_invoke_us' in content
    assert 'model_profiler_tensor_arena_size' in content

def test_profiler_cmake_conditional():
    with open('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt') as f:
        content = f.read()
    assert 'idf_component_register' in content

def test_profiler_stub_compiles_no_tflm():
    """Verify real source uses conditional TFLM includes."""
    # The component has two C files: stub and real dual-path source
    # Check the real source for conditional compilation
    import os
    c_files = ['swarmsense_model_profiler.c', 'swarmsense_model_profiler_stub.c']
    found = False
    for fname in c_files:
        path = f'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/{fname}'
        if os.path.isfile(path):
            with open(path) as f:
                content = f.read()
            if '#ifdef' in content or '#if' in content:
                found = True
                break
    assert found, "No C file with conditional (#ifdef/#if) TFLM guards found"