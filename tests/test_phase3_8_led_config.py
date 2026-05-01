"""Tests for Phase 3.8 LED Kconfig integration."""
import os
import pytest

FIRMWARE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "firmware", "esp32s3_swarmsense"
)
KCONFIG = os.path.join(
    FIRMWARE_DIR, "components", "swarmsense_status_led", "Kconfig"
)
MAIN_CMAKE = os.path.join(FIRMWARE_DIR, "main", "CMakeLists.txt")
APP_MAIN = os.path.join(FIRMWARE_DIR, "main", "app_main.c")


def test_kconfig_exists():
    assert os.path.isfile(KCONFIG), (
        "swarmsense_status_led Kconfig file should exist"
    )


def test_kconfig_has_enable():
    with open(KCONFIG, "r", encoding="utf-8") as f:
        content = f.read()
    assert "AUTOROE_STATUS_LED_ENABLE" in content, (
        "Kconfig should have AUTOROE_STATUS_LED_ENABLE"
    )


def test_kconfig_has_gpio():
    with open(KCONFIG, "r", encoding="utf-8") as f:
        content = f.read()
    assert "AUTOROE_STATUS_LED_GPIO" in content, (
        "Kconfig should have AUTOROE_STATUS_LED_GPIO"
    )


def test_kconfig_has_brightness():
    with open(KCONFIG, "r", encoding="utf-8") as f:
        content = f.read()
    assert "AUTOROE_STATUS_LED_BRIGHTNESS" in content, (
        "Kconfig should have AUTOROE_STATUS_LED_BRIGHTNESS"
    )


def test_kconfig_gpio_default():
    with open(KCONFIG, "r", encoding="utf-8") as f:
        content = f.read()
    assert "default 38" in content, (
        "GPIO default should be 38 (user's board; original 48 was corrected)"
    )


def test_kconfig_brightness_default():
    with open(KCONFIG, "r", encoding="utf-8") as f:
        content = f.read()
    assert "default 64" in content, (
        "Brightness default should be 64 (adjusted from 32->128->64 after user testing)"
    )


def test_main_cmake_requires_status_led():
    with open(MAIN_CMAKE, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led" in content, (
        "main/CMakeLists.txt should list swarmsense_status_led in REQUIRES"
    )


def test_app_main_includes_status_led():
    with open(APP_MAIN, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led.h" in content, (
        "app_main.c should include swarmsense_status_led.h"
    )


def test_app_main_calls_init():
    with open(APP_MAIN, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led_init" in content, (
        "app_main.c should call swarmsense_status_led_init()"
    )


def test_app_main_calls_set_role():
    with open(APP_MAIN, "r", encoding="utf-8") as f:
        content = f.read()
    assert "swarmsense_status_led_set_role" in content, (
        "app_main.c should call swarmsense_status_led_set_role()"
    )
