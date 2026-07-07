from pathlib import Path


def test_firmware_cmake_exposes_node_id_and_release_flags():
    text = Path("firmware/nrf52840/CMakeLists.txt").read_text()

    assert "set(AUTOROLE_NODE_ID" in text
    assert "set(AUTOROLE_DEBUG_LEDS" in text
    assert "set(AUTOROLE_TELEMETRY" in text
    assert "target_compile_definitions(app PRIVATE" in text
    assert "AUTOROLE_NODE_ID=${AUTOROLE_NODE_ID}" in text


def test_flash_script_passes_cmake_node_id():
    text = Path("firmware/nrf52840/scripts/flash_all.sh").read_text()

    assert "-DAUTOROLE_NODE_ID=\"${idx}\"" in text
    assert "-DAUTOROLE_DEBUG_LEDS=0" in text
    assert "-DAUTOROLE_TELEMETRY=0" in text
    assert "EXTRA_CFLAGS" not in text
