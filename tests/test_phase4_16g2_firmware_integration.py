#!/usr/bin/env python3
"""Tests for Phase 4.16g2 firmware integration (swarm_sense_sensor_input -> main app)."""

import os
import re

# Paths
MAIN_CMAKE = "firmware/esp32s3_swarmsense/main/CMakeLists.txt"
MAIN_KCONFIG = "firmware/esp32s3_swarmsense/main/Kconfig.projbuild"
COMPONENT_CMAKE = "firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/CMakeLists.txt"
COMPONENT_HEADER = "firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/include/swarmsense_sensor_input.h"
COMPONENT_SRC = "firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/swarmsense_sensor_input.c"


def test_main_cmake_has_sensor_input_dependency():
    """Test: main/CMakeLists.txt depends on swarmsense_sensor_input."""
    with open(MAIN_CMAKE, "r") as f:
        content = f.read()
    assert "swarmsense_sensor_input" in content, \
        "main/CMakeLists.txt missing swarmsense_sensor_input in REQUIRES"


def test_main_cmake_has_esp_timer():
    """Test: main/CMakeLists.txt still has esp_timer dependency."""
    with open(MAIN_CMAKE, "r") as f:
        content = f.read()
    assert "esp_timer" in content, \
        "main/CMakeLists.txt missing esp_timer dependency"


def test_kconfig_input_backend_option_exists():
    """Test: Kconfig.projbuild has AUTOROE_INPUT_BACKEND choice."""
    with open(MAIN_KCONFIG, "r") as f:
        content = f.read()
    assert "AUTOROE_INPUT_BACKEND" in content, \
        "Kconfig missing AUTOROE_INPUT_BACKEND choice"
    assert "AUTOROE_INPUT_BACKEND_SYNTHETIC" in content, \
        "Kconfig missing AUTOROE_INPUT_BACKEND_SYNTHETIC default"
    assert "AUTOROE_INPUT_BACKEND_UART" in content, \
        "Kconfig missing AUTOROE_INPUT_BACKEND_UART option"


def test_kconfig_input_backend_default_is_synthetic():
    """Test: AUTOROE_INPUT_BACKEND defaults to SYNTHETIC."""
    with open(MAIN_KCONFIG, "r") as f:
        content = f.read()
    # Look for default line
    assert re.search(r"default\s+AUTOROE_INPUT_BACKEND_SYNTHETIC", content), \
        "AUTOROE_INPUT_BACKEND should default to SYNTHETIC"


def test_int8_path_constants():
    """Test: INT8 path constants are defined correctly."""
    with open(COMPONENT_HEADER, "r") as f:
        content = f.read()

    # dtype = 1 for INT8
    assert re.search(r"UART_DTYPE_INT8\s+1", content), \
        "UART_DTYPE_INT8 should be 1"

    # payload_len = 2700 for int8
    assert "UART_PAYLOAD_LEN_INT8" in content, \
        "Missing UART_PAYLOAD_LEN_INT8 define"
    assert re.search(r"UART_PAYLOAD_LEN_INT8\s+2700", content), \
        "UART_PAYLOAD_LEN_INT8 should be 2700"

    # Total frame len for int8: 8 header + 2700 payload + 4 CRC = 2712
    assert re.search(r"UART_FRAME_LEN_INT8.*2712", content), \
        "UART_FRAME_LEN_INT8 should be 2712"


def test_float32_path_constants():
    """Test: Float32 path constants are defined correctly."""
    with open(COMPONENT_HEADER, "r") as f:
        content = f.read()

    # dtype = 0 for FLOAT32
    assert re.search(r"UART_DTYPE_FLOAT32\s+0", content), \
        "UART_DTYPE_FLOAT32 should be 0"

    # payload_len = 10800 for float32
    assert "UART_PAYLOAD_LEN_FLOAT32" in content, \
        "Missing UART_PAYLOAD_LEN_FLOAT32 define"
    assert re.search(r"UART_PAYLOAD_LEN_FLOAT32\s+10800", content), \
        "UART_PAYLOAD_LEN_FLOAT32 should be 10800"

    # Total frame len for float32: 8 header + 10800 payload + 4 CRC = 10812
    assert re.search(r"UART_FRAME_LEN_FLOAT32.*10812", content), \
        "UART_FRAME_LEN_FLOAT32 should be 10812"


def test_header_bytes_constant():
    """Test: UART_HEADER_BYTES = 8."""
    with open(COMPONENT_HEADER, "r") as f:
        content = f.read()
    assert re.search(r"UART_HEADER_BYTES\s+8", content), \
        "UART_HEADER_BYTES should be 8"


def test_crc_bytes_constant():
    """Test: UART_CRC_BYTES = 4."""
    with open(COMPONENT_HEADER, "r") as f:
        content = f.read()
    assert re.search(r"UART_CRC_BYTES\s+4", content), \
        "UART_CRC_BYTES should be 4"


def test_magic_constant():
    """Test: UART_FRAME_MAGIC = 0x5345 ('SE')."""
    with open(COMPONENT_HEADER, "r") as f:
        content = f.read()
    assert re.search(r"UART_FRAME_MAGIC\s+0x5345", content), \
        "UART_FRAME_MAGIC should be 0x5345"


def test_cnn1d_small_shape_constants():
    """Test: CNN1D_SMALL shape constants (100 timesteps, 27 channels)."""
    with open(COMPONENT_HEADER, "r") as f:
        content = f.read()
    assert re.search(r"CNN1D_SMALL_TIMESTEPS\s+100", content), \
        "CNN1D_SMALL_TIMESTEPS should be 100"
    assert re.search(r"CNN1D_SMALL_CHANNELS\s+27", content), \
        "CNN1D_SMALL_CHANNELS should be 27"


def test_input_backend_enum():
    """Test: input_backend_t enum has SYNTHETIC and UART values."""
    with open(COMPONENT_HEADER, "r") as f:
        content = f.read()
    assert re.search(r"INPUT_BACKEND_SYNTHETIC\s*=\s*0", content), \
        "INPUT_BACKEND_SYNTHETIC should be 0"
    assert re.search(r"INPUT_BACKEND_UART\s*=\s*1", content), \
        "INPUT_BACKEND_UART should be 1"


def test_sensor_input_init_function():
    """Test: swarmsense_sensor_input_init function is declared."""
    with open(COMPONENT_HEADER, "r") as f:
        content = f.read()
    assert "swarmsense_sensor_input_init" in content, \
        "Missing swarmsense_sensor_input_init declaration"


def test_sensor_input_read_window_function():
    """Test: swarmsense_sensor_input_read_window function is declared."""
    with open(COMPONENT_HEADER, "r") as f:
        content = f.read()
    assert "swarmsense_sensor_input_read_window" in content, \
        "Missing swarmsense_sensor_input_read_window declaration"


def test_sensor_input_deinit_function():
    """Test: swarmsense_sensor_input_deinit function is declared."""
    with open(COMPONENT_HEADER, "r") as f:
        content = f.read()
    assert "swarmsense_sensor_input_deinit" in content, \
        "Missing swarmsense_sensor_input_deinit declaration"


def test_error_codes_defined():
    """Test: error codes are defined."""
    with open(COMPONENT_HEADER, "r") as f:
        content = f.read()
    assert "SENSOR_INPUT_OK" in content, "Missing SENSOR_INPUT_OK"
    assert "SENSOR_INPUT_TIMEOUT" in content, "Missing SENSOR_INPUT_TIMEOUT"
    assert "SENSOR_INPUT_CRC_ERROR" in content, "Missing SENSOR_INPUT_CRC_ERROR"
    assert "SENSOR_INPUT_INVALID_FRAME" in content, "Missing SENSOR_INPUT_INVALID_FRAME"
    assert "SENSOR_INPUT_DTYPE_MISMATCH" in content, "Missing SENSOR_INPUT_DTYPE_MISMATCH"


def test_component_cmake_has_idf_component_register():
    """Test: component CMakeLists.txt has idf_component_register."""
    with open(COMPONENT_CMAKE, "r") as f:
        content = f.read()
    assert "idf_component_register" in content, \
        "Component CMakeLists.txt missing idf_component_register"
    assert "swarmsense_sensor_input.c" in content, \
        "Component CMakeLists.txt missing swarmsense_sensor_input.c source"


def test_component_cmake_has_driver_requirement():
    """Test: component CMakeLists.txt requires driver and esp_timer."""
    with open(COMPONENT_CMAKE, "r") as f:
        content = f.read()
    assert "driver" in content, \
        "Component CMakeLists.txt missing driver REQUIRES"
    assert "esp_timer" in content, \
        "Component CMakeLists.txt missing esp_timer REQUIRES"


def test_source_has_uart_init():
    """Test: source file has UART initialization."""
    with open(COMPONENT_SRC, "r") as f:
        content = f.read()
    assert "uart_init" in content, \
        "Source missing uart_init function"


def test_source_has_magic_validation():
    """Test: source validates magic bytes."""
    with open(COMPONENT_SRC, "r") as f:
        content = f.read()
    assert "UART_FRAME_MAGIC" in content, \
        "Source missing UART_FRAME_MAGIC reference"
    assert "magic" in content.lower(), \
        "Source missing magic validation"


def test_source_has_crc_validation():
    """Test: source validates CRC32."""
    with open(COMPONENT_SRC, "r") as f:
        content = f.read()
    assert "crc" in content.lower() or "CRC" in content, \
        "Source missing CRC validation"
    assert "esp_crc32_le" in content, \
        "Source should use esp_crc32_le for CRC32"


def test_source_logs_uart_frame_rx():
    """Test: source logs UART_FRAME_RX."""
    with open(COMPONENT_SRC, "r") as f:
        content = f.read()
    assert "UART_FRAME_RX" in content or "uart_frame_rx" in content.lower(), \
        "Source should log UART_FRAME_RX event"


def test_source_logs_dtype():
    """Test: source logs UART dtype."""
    with open(COMPONENT_SRC, "r") as f:
        content = f.read()
    assert "UART_DTYPE" in content or "dtype" in content, \
        "Source should log UART dtype"


def test_source_logs_crc_ok():
    """Test: source logs UART_CRC_OK."""
    with open(COMPONENT_SRC, "r") as f:
        content = f.read()
    assert "UART_CRC_OK" in content or "crc_ok" in content.lower(), \
        "Source should log UART_CRC_OK event"


def test_source_logs_copy_to_tensor():
    """Test: source logs UART_COPY_TO_TENSOR_OK."""
    with open(COMPONENT_SRC, "r") as f:
        content = f.read()
    assert "UART_COPY_TO_TENSOR_OK" in content or "copy_to_tensor" in content.lower(), \
        "Source should log UART_COPY_TO_TENSOR_OK event"


def test_source_handles_dtype_mismatch():
    """Test: source handles dtype mismatch (rejects invalid dtype)."""
    with open(COMPONENT_SRC, "r") as f:
        content = f.read()
    # Should have a branch for invalid dtype
    assert re.search(r"dtype.*!=", content) or "invalid" in content.lower(), \
        "Source should handle dtype mismatch"


def test_source_has_int8_conversion_path():
    """Test: source has INT8 conversion path."""
    with open(COMPONENT_SRC, "r") as f:
        content = f.read()
    assert "UART_DTYPE_INT8" in content or "int8" in content.lower(), \
        "Source should handle INT8 dtype path"


def test_source_has_float32_conversion_path():
    """Test: source has Float32 conversion path."""
    with open(COMPONENT_SRC, "r") as f:
        content = f.read()
    assert "UART_DTYPE_FLOAT32" in content or "float32" in content.lower(), \
        "Source should handle FLOAT32 dtype path"


if __name__ == "__main__":
    import sys

    tests = [
        # CMake dependency tests
        test_main_cmake_has_sensor_input_dependency,
        test_main_cmake_has_esp_timer,
        test_kconfig_input_backend_option_exists,
        test_kconfig_input_backend_default_is_synthetic,

        # INT8 path constants
        test_int8_path_constants,

        # Float32 path constants
        test_float32_path_constants,

        # Header/CRC/CRC constants
        test_header_bytes_constant,
        test_crc_bytes_constant,
        test_magic_constant,

        # Shape constants
        test_cnn1d_small_shape_constants,

        # API function declarations
        test_input_backend_enum,
        test_sensor_input_init_function,
        test_sensor_input_read_window_function,
        test_sensor_input_deinit_function,
        test_error_codes_defined,

        # Component CMake
        test_component_cmake_has_idf_component_register,
        test_component_cmake_has_driver_requirement,

        # Source implementation checks
        test_source_has_uart_init,
        test_source_has_magic_validation,
        test_source_has_crc_validation,
        test_source_logs_uart_frame_rx,
        test_source_logs_dtype,
        test_source_logs_crc_ok,
        test_source_logs_copy_to_tensor,
        test_source_handles_dtype_mismatch,
        test_source_has_int8_conversion_path,
        test_source_has_float32_conversion_path,
    ]

    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS: {test.__name__}")
        except AssertionError as e:
            print(f"FAIL: {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR: {test.__name__}: {e}")
            failed += 1

    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(failed)