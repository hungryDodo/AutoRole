from pathlib import Path


ROOT = Path("firmware/nrf52840")


def test_power_profile_is_an_independent_zephyr_application():
    cmake = (ROOT / "power_profile/CMakeLists.txt").read_text()

    assert "AUTOROLE_PROFILE_POWER" in cmake
    assert "../src/main.cpp" not in cmake
    assert "src/power_profile.cpp" in cmake
    assert "src/int8_nn.cpp" in cmake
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


def test_windows_power_profile_build_contract():
    script = Path("scripts/windows/build_power_profile.ps1").read_text()

    assert "nrf52840dk_nrf52840" in script
    assert "AUTOROLE_PROFILE_POWER=1" in script
    assert "AUTOROLE_POWER_ROLE_SECONDS=$RoleSeconds" in script
    assert 'firmware\\nrf52840\\build' in script
    assert "POWER_PROFILE_HEX=" in script
