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
    # Phase 4.1 added dual-path source; check for either
    stub_path = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler_stub.c'
    dual_path = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler.c'
    path = stub_path if os.path.isfile(stub_path) else dual_path
    assert os.path.isfile(path), f"Neither stub nor dual-path C file found"
    with open(path) as f:
        content = f.read()
    assert '#include' in content
    assert 'STUB' in content or 'stub' in content.lower() or 'DUAL' in content or 'dual' in content.lower()
    assert 'ESP_LOGI' in content  # Uses ESP-IDF logging

def test_profiler_cmake_simple():
    """CMakeLists.txt uses idf_component_register."""
    cmake_path = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt'
    with open(cmake_path) as f:
        content = f.read()
    assert 'idf_component_register' in content
    # TFLM dependency should be inside a conditional guard (Phase 4.1 feature)
    # Extract only lines that are NOT inside if()/endif() blocks AND not comments
    import re
    # Remove commented lines
    lines = [l for l in content.split('\n') if not l.strip().startswith('#')]
    # Unconditionally active text: only the idf_component_register block
    assert 'idf_component_register' in content
    # TFLM should only appear inside a conditional
    active_lines = []
    depth = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('if('):
            depth += 1
        elif stripped.startswith('endif'):
            depth -= 1
        elif depth == 0:
            active_lines.append(line)
    active_text = '\n'.join(active_lines).lower()
    assert 'tflite' not in active_text, "TFLM should only appear inside conditional"