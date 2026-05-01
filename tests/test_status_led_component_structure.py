"""Tests for swarmsense_status_led component structure."""
import os
import pytest

FIRMWARE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "firmware", "esp32s3_swarmsense"
)
COMP_DIR = os.path.join(
    FIRMWARE_DIR, "components", "swarmsense_status_led"
)
HEADER = os.path.join(COMP_DIR, "include", "swarmsense_status_led.h")
SOURCE = os.path.join(COMP_DIR, "swarmsense_status_led.c")
CMAKE = os.path.join(COMP_DIR, "CMakeLists.txt")


def test_component_directory_exists():
    assert os.path.isdir(COMP_DIR), (
        "swarmsense_status_led component directory should exist"
    )


def test_cmake_lists_exists():
    assert os.path.isfile(CMAKE), "CMakeLists.txt should exist in component dir"


def test_header_exists():
    assert os.path.isfile(HEADER), "include/swarmsense_status_led.h should exist"


def test_source_exists():
    assert os.path.isfile(SOURCE), "swarmsense_status_led.c should exist"


def test_header_has_init_function():
    with open(HEADER, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led_init" in content, (
        "Header should declare swarmsense_status_led_init()"
    )


def test_header_has_set_role():
    with open(HEADER, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led_set_role" in content, (
        "Header should declare swarmsense_status_led_set_role()"
    )


def test_header_has_set_state():
    with open(HEADER, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led_set_state" in content, (
        "Header should declare swarmsense_status_led_set_state()"
    )


def test_header_has_on_send():
    with open(HEADER, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led_on_send" in content, (
        "Header should declare swarmsense_status_led_on_send()"
    )


def test_header_has_on_recv():
    with open(HEADER, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led_on_recv" in content, (
        "Header should declare swarmsense_status_led_on_recv()"
    )


def test_header_has_on_router_select():
    with open(HEADER, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led_on_router_select" in content, (
        "Header should declare swarmsense_status_led_on_router_select()"
    )


def test_header_has_on_error():
    with open(HEADER, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led_on_error" in content, (
        "Header should declare swarmsense_status_led_on_error()"
    )


def test_header_has_deinit():
    with open(HEADER, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led_deinit" in content, (
        "Header should declare swarmsense_status_led_deinit()"
    )


def test_cmake_requires_led_strip():
    with open(CMAKE, "r", encoding="utf-8") as f:
        content = f.read()
    assert "led_strip" in content, (
        "CMakeLists.txt should mention led_strip in REQUIRES"
    )


def test_source_has_led_strip_include():
    with open(SOURCE, "r", encoding="utf-8") as f:
        content = f.read()
    assert "led_strip.h" in content, (
        ".c file should include led_strip.h"
    )


def test_source_has_config_guard():
    with open(SOURCE, "r", encoding="utf-8") as f:
        content = f.read()
    assert "CONFIG_AUTOROE_STATUS_LED_ENABLE" in content, (
        ".c file should use CONFIG_AUTOROE_STATUS_LED_ENABLE"
    )
