"""Tests for ESP-NOW transport component structure and API contract."""
import os
import pytest

COMPONENT_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "firmware",
    "esp32s3_swarmsense",
    "components",
    "swarmsense_transport",
)


def test_component_dir_exists():
    assert os.path.isdir(COMPONENT_DIR)


def test_cmake_lists_exists():
    assert os.path.isfile(os.path.join(COMPONENT_DIR, "CMakeLists.txt"))


def test_espnow_source_exists():
    assert os.path.isfile(os.path.join(COMPONENT_DIR, "swarmsense_transport_espnow.c"))


def test_mock_source_exists():
    assert os.path.isfile(os.path.join(COMPONENT_DIR, "swarmsense_transport.c"))


def test_header_exists():
    header = os.path.join(COMPONENT_DIR, "include", "swarmsense_transport.h")
    assert os.path.isfile(header), f"Missing header: {header}"


def test_espnow_uses_broadcast_peer():
    path = os.path.join(COMPONENT_DIR, "swarmsense_transport_espnow.c")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "0xFF" in content, "ESP-NOW transport should use broadcast MAC"
    assert "esp_now_send" in content, "Should call esp_now_send"
    assert "esp_now_init" in content, "Should call esp_now_init"


def test_espnow_has_queue():
    path = os.path.join(COMPONENT_DIR, "swarmsense_transport_espnow.c")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "mutex" in content.lower(), "Should use mutex for thread safety"
    assert "q_head" in content or "q_tail" in content, "Should have queue mechanism"


def test_espnow_api_functions():
    path = os.path.join(COMPONENT_DIR, "swarmsense_transport_espnow.c")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    required_fns = [
        "swarmsense_transport_init",
        "swarmsense_transport_send",
        "swarmsense_transport_recv",
        "swarmsense_transport_poll",
        "swarmsense_transport_get_stats",
        "swarmsense_transport_deinit",
    ]
    for fn in required_fns:
        assert fn in content, f"Missing function: {fn}"


def test_cmake_requires_esp_wifi():
    path = os.path.join(COMPONENT_DIR, "CMakeLists.txt")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "esp_wifi" in content, "CMakeLists should require esp_wifi"
    assert "nvs_flash" in content, "CMakeLists should require nvs_flash"


def test_espnow_callback_signature():
    """ESP-IDF v6.0 uses esp_now_send_info_t* in callback."""
    path = os.path.join(COMPONENT_DIR, "swarmsense_transport_espnow.c")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "esp_now_send_info_t" in content, "Should use ESP-IDF v6.0 callback signature"
