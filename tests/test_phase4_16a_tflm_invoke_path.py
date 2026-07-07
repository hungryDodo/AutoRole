"""TFLM invoke path audit tests - Phase 4.16a."""
import os, re

FIRMWARE_BASE = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense'

def test_autorole_model_has_real_tflm():
    """Check if autorole_model.c references TFLM APIs."""
    path = f'{FIRMWARE_BASE}/main/autorole_model.c'
    if not os.path.exists(path):
        print("STUB: autorole_model.c not found")
        return

    with open(path) as f:
        content = f.read()

    has_interpreter = 'MicroInterpreter' in content or 'Interpreter' in content
    has_allocate = 'AllocateTensors' in content
    has_invoke = 'Invoke' in content
    has_tflite = 'tflite::' in content or 'TfLite' in content

    if has_interpreter and has_allocate and has_invoke:
        print("REAL_TFLM: autorole_model.c has TFLM interpreter")
    elif has_interpreter or has_allocate or has_invoke or has_tflite:
        print(f"PARTIAL: has_interpreter={has_interpreter}, has_allocate={has_allocate}, has_invoke={has_invoke}, has_tflite={has_tflite}")
    else:
        print("STUB: autorole_model.c has no TFLM API calls - returns zero output")


def test_app_main_has_invoke():
    """Check if app_main.c calls model_invoke."""
    path = f'{FIRMWARE_BASE}/main/app_main.c'
    if not os.path.exists(path):
        print("NOT_IMPLEMENTED: app_main.c not found")
        return

    with open(path) as f:
        content = f.read()

    has_invoke = 'model_invoke' in content or 'model_infer' in content
    has_model = 'model' in content.lower()
    is_synthetic = 's_node_msgs' in content or 'swarmsense_model_stub' in content
    print(f"app_main: has_invoke={has_invoke}, has_model={has_model}, is_synthetic_only={is_synthetic}")
    if is_synthetic:
        print("  -> Phase 3.5 synthetic pipeline smoke test, not real TFLM")


def test_swarmsense_model_component():
    """Check if swarmsense_model component is stub or real TFLM."""
    stub_path = f'{FIRMWARE_BASE}/components/swarmsense_model/swarmsense_model_stub.c'
    if os.path.exists(stub_path):
        with open(stub_path) as f:
            content = f.read()
        if 'synthetic' in content.lower() or 'stub' in content.lower():
            print("STUB: swarmsense_model is a stub returning synthetic results")
            print("  -> swarmsense_model_infer() rotates through labels 0-5 with fixed confidence_q=800, margin_q=512")


def test_model_profiler_has_real_tflm():
    """Check if swarmsense_model_profiler uses real TFLM."""
    cpp_path = f'{FIRMWARE_BASE}/components/swarmsense_model_profiler/swarmsense_model_profiler.cpp'
    if not os.path.exists(cpp_path):
        print("NOT_IMPLEMENTED: swarmsense_model_profiler.cpp not found")
        return

    with open(cpp_path) as f:
        content = f.read()

    has_interpreter = 'MicroInterpreter' in content
    has_allocate = 'AllocateTensors' in content
    has_invoke = 'Invoke' in content
    has_tflite_headers = 'tensorflow/lite/micro/micro_interpreter.h' in content
    has_conditional = '#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM' in content

    if has_interpreter and has_allocate and has_invoke and has_tflite_headers:
        print("REAL_TFLM: swarmsense_model_profiler.cpp has full TFLM stack")
        print(f"  -> MicroInterpreter: {has_interpreter}")
        print(f"  -> AllocateTensors: {has_allocate}")
        print(f"  -> Invoke: {has_invoke}")
        print(f"  -> tflite headers: {has_tflite_headers}")
        print(f"  -> Conditional on CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM: {has_conditional}")
    else:
        print("STUB: swarmsense_model_profiler missing TFLM components")


def test_cmake_enables_tflm():
    """Check if CMakeLists.txt enables TFLM."""
    cmake_path = f'{FIRMWARE_BASE}/components/swarmsense_model_profiler/CMakeLists.txt'
    if not os.path.exists(cmake_path):
        print("NOT_IMPLEMENTED: CMakeLists.txt not found for model_profiler")
        return

    with open(cmake_path) as f:
        content = f.read()

    has_espressif_tflite = 'esp-tflite-micro' in content
    has_model_data_cc = 'model_data.cc' in content
    print(f"model_profiler CMakeLists.txt:")
    print(f"  -> requires esp-tflite-micro: {has_espressif_tflite}")
    print(f"  -> builds model_data.cc: {has_model_data_cc}")


def test_sdkconfig_enables_tflm():
    """Check if sdkconfig.defaults enables TFLM."""
    sdkconfig_path = f'{FIRMWARE_BASE}/sdkconfig.defaults'
    if not os.path.exists(sdkconfig_path):
        print("NOT_FOUND: sdkconfig.defaults not found")
        return

    with open(sdkconfig_path) as f:
        content = f.read()

    has_tflm_config = 'CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y' in content
    has_tflm_arena = 'CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES=65536' in content
    print(f"sdkconfig.defaults:")
    print(f"  -> CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y: {has_tflm_config}")
    print(f"  -> CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES=65536: {has_tflm_arena}")


def test_transport_is_stub():
    """Check if swarmsense_transport is stubbed."""
    path = f'{FIRMWARE_BASE}/main/swarmsense_transport.c'
    if not os.path.exists(path):
        print("NOT_IMPLEMENTED: swarmsense_transport.c not found")
        return

    with open(path) as f:
        content = f.read()

    is_stub = 'stub' in content.lower() or 'ESP_ERR_NOT_SUPPORTED' in content
    has_espnow = 'ESP-NOW' in content or 'ESPNOW' in content
    print(f"swarmsense_transport: is_stub={is_stub}, has_espnow_reference={has_espnow}")
    if is_stub:
        print("  -> ESP-NOW, UDP, BLE all stubbed to return ESP_ERR_NOT_SUPPORTED or timeout")


def test_model_data_files_exist():
    """Check if model data files exist."""
    model_data_dirs = [
        'components/swarmsense_model_profiler/model_data/dscnn_v2_tiny_int8',
        'components/swarmsense_model_profiler/model_data/dscnn_v2_small_int8',
        'components/swarmsense_model_profiler/model_data/cnn1d_tiny_int8',
    ]
    for d in model_data_dirs:
        full_path = f'{FIRMWARE_BASE}/{d}'
        if os.path.exists(full_path):
            files = os.listdir(full_path)
            has_model_data = any('model_data' in f for f in files)
            has_cc = any(f.endswith('.cc') for f in files)
            print(f"  {d}: files={files[:5]}, has_model_data={has_model_data}, has_cc={has_cc}")
        else:
            print(f"  {d}: NOT FOUND")


if __name__ == "__main__":
    print("=" * 70)
    print("TFLM INVOKE PATH AUDIT - Phase 4.16a")
    print("=" * 70)
    test_autorole_model_has_real_tflm()
    print()
    test_app_main_has_invoke()
    print()
    test_swarmsense_model_component()
    print()
    test_model_profiler_has_real_tflm()
    print()
    test_cmake_enables_tflm()
    print()
    test_sdkconfig_enables_tflm()
    print()
    test_transport_is_stub()
    print()
    test_model_data_files_exist()
    print()
    print("=" * 70)
    print("TFLM invoke path audit complete")
    print("=" * 70)