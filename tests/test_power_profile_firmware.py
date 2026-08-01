from pathlib import Path


ROOT = Path("firmware/nrf52840")


def test_power_profile_is_an_independent_zephyr_application():
    cmake = (ROOT / "power_profile/CMakeLists.txt").read_text()

    assert "AUTOROLE_PROFILE_POWER" in cmake
    assert "../src/main.cpp" not in cmake
    assert "src/power_profile.cpp" in cmake
    assert "src/int8_nn.cpp" in cmake
    assert "src/dense_q7.cpp" in cmake
    assert "src/mailbox.cpp" in cmake
    assert "src/roles.cpp" in cmake


def test_power_profile_cycles_all_roles_with_uart_markers():
    source = (ROOT / "src/power_profile.cpp").read_text()

    assert 'printk("POWER_PROFILE_START\\n")' in source
    assert 'printk("POWER_ROLE=%s\\n", role_name(role))' in source
    for role in ("SLEEP", "SENTINEL", "SCOUT", "RELAY", "REPORTER"):
        assert f"Role::{role}" in source


def test_power_profile_uses_int8_inference_without_radio():
    source = (ROOT / "src/power_profile.cpp").read_text()
    config = (ROOT / "power_profile/prj.conf").read_text()

    assert "autorole_step" in source
    assert "mailbox_update" in source
    assert "prepared_message" in source
    assert "radio_transport" not in source
    assert "CONFIG_BT=n" in config


def test_power_profile_has_ppk2_marker_build_and_one_shot_framing():
    cmake = (ROOT / "power_profile/CMakeLists.txt").read_text()
    source = (ROOT / "src/power_profile.cpp").read_text()
    marker_source = (ROOT / "src/power_markers.cpp").read_text()
    marker_config = (ROOT / "power_profile/marker.conf").read_text()

    assert "AUTOROLE_POWER_GPIO_MARKERS" in cmake
    assert "src/power_markers.cpp" in cmake
    assert "AUTOROLE_MODEL_DIMENSIONS" in cmake
    assert "weights_autorole.h" in cmake
    assert "power_marker_preamble()" in source
    assert "PowerMarker::TRIAL_GATE" in source
    assert "PowerMarker::INFERENCE_ACTIVE" in source
    assert "PowerMarker::FRAME_SYNC" in source
    assert "AUTOROLE_POWER_GPIO_MARKERS" in marker_source
    assert "CONFIG_GPIO=y" in marker_config
    assert "CONFIG_SERIAL=n" in marker_config


def test_ppk2_markers_use_arduino_d2_through_d9():
    overlay = (ROOT / "power_profile/boards/nrf52840dk_nrf52840.overlay").read_text()

    expected_gpio1_pins = (3, 4, 5, 6, 7, 8, 10, 11)
    for index, pin in enumerate(expected_gpio1_pins):
        assert f"autorole_marker{index}" in overlay
        assert f"gpios = <&gpio1 {pin} GPIO_ACTIVE_HIGH>;" in overlay


def test_windows_power_profile_build_contract():
    script = Path("scripts/windows/build_power_profile.ps1").read_text()

    assert "nrf52840dk/nrf52840" in script
    assert "AUTOROLE_PROFILE_POWER=1" in script
    assert "AUTOROLE_POWER_ROLE_SECONDS=$RoleSeconds" in script
    assert 'firmware\\nrf52840\\build_power_profile' in script
    assert "POWER_PROFILE_HEX=" in script


def test_fixed_role_low_power_build_contract():
    cmake = (ROOT / "power_profile/CMakeLists.txt").read_text()
    source = (ROOT / "src/power_profile.cpp").read_text()
    config = (ROOT / "power_profile/low_power.conf").read_text()
    script = Path("scripts/windows/build_low_power_roles.ps1").read_text()

    assert "AUTOROLE_POWER_FIXED_ROLE" in cmake
    assert "AUTOROLE_POWER_UART_MARKERS" in source
    assert "CONFIG_SERIAL=n" in config
    assert "nrf52840dk/nrf52840" in script
    assert "AUTOROLE_POWER_UART_MARKERS=0" in script
