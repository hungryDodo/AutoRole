from pathlib import Path


def test_firmware_cmake_exposes_node_id_and_release_flags():
    text = Path("firmware/nrf52840/CMakeLists.txt").read_text()

    assert "set(AUTOROLE_NODE_ID" in text
    assert "set(AUTOROLE_DEBUG_LEDS" in text
    assert "set(AUTOROLE_TELEMETRY" in text
    assert "set(AUTOROLE_USB_RELAY" in text
    assert "set(AUTOROLE_BASE_PERIOD_MS" in text
    assert "set(AUTOROLE_GENERATED_DIR" in text
    assert "set(AUTOROLE_INFERENCE_STACK_BYTES" in text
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
    assert '"AR1 BOOT node=%d' in text
    assert '"AR1 STEP node=%d' in text
    assert '"AR1 MEM node=%d' in text
    assert "k_thread_stack_space_get" in text
    assert "k_cycle_get_32" in text
    assert '"AR1 TX node=%d' in text
    assert '"AR1 RX src="' in text
    assert "sscanf" not in text
    assert "strtol" not in text
    assert "mailbox_update(&mailbox" in text
    assert "uart_irq_rx_enable" in text
    assert "relay_rx_queue" in text


def test_firmware_int8_forward_uses_exported_weights():
    text = Path("firmware/nrf52840/src/int8_nn.cpp").read_text()

    assert "Placeholder implementation" not in text
    assert "evidence" not in text
    assert "autorole_sensor_encoder_0_weight" in text
    assert "autorole_message_encoder_0_weight" in text
    assert "autorole_state_update_0_weight" in text
    assert "autorole_role_head_weight" in text
    assert "autorole_msg_head_weight" in text
    assert "autorole_task_head_weight" in text


def test_firmware_has_activation_scale_header():
    text = Path("firmware/nrf52840/generated/activation_scales_autorole.h").read_text()

    assert "AUTOROLE_ACT_SENSOR_INPUT_SCALE" in text
    assert "AUTOROLE_ACT_TASK_LOGITS_SCALE" in text
