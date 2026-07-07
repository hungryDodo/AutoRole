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

    assert "nrf52840dk/nrf52840" in text
    assert "-DAUTOROLE_NODE_ID=\"${idx}\"" in text
    assert "-DAUTOROLE_DEBUG_LEDS=0" in text
    assert "-DAUTOROLE_TELEMETRY=0" in text
    assert "EXTRA_CFLAGS" not in text


def test_zephyr37_cpp_config_symbol_is_used():
    text = Path("firmware/nrf52840/prj.conf").read_text()

    assert "CONFIG_CPP=y" in text
    assert "CONFIG_CPLUSPLUS" not in text


def test_firmware_readme_documents_current_board_and_sdk():
    text = Path("firmware/nrf52840/README.md").read_text()

    assert "v3.7.0" in text
    assert "zephyr-sdk-0.16.8" in text
    assert "nrf52840dk/nrf52840" in text


def test_firmware_main_uses_zephyr_threads_and_queues():
    text = Path("firmware/nrf52840/src/main.cpp").read_text()

    assert "K_MSGQ_DEFINE(sensor_queue" in text
    assert "K_MSGQ_DEFINE(radio_queue" in text
    assert "sensor_thread" in text
    assert "inference_thread" in text
    assert "radio_thread" in text
    assert "scheduler_thread" in text
    assert "k_thread_create" in text
