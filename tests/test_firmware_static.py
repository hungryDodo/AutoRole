from pathlib import Path


def test_firmware_cmake_exposes_node_id_and_release_flags():
    text = Path("firmware/nrf52840/CMakeLists.txt").read_text()

    assert "set(AUTOROLE_NODE_ID" in text
    assert "set(AUTOROLE_DEBUG_LEDS" in text
    assert "set(AUTOROLE_IDENTIFY_LEDS" in text
    assert "set(AUTOROLE_TELEMETRY" in text
    assert "set(AUTOROLE_USB_RELAY" in text
    assert "set(AUTOROLE_BASE_PERIOD_MS" in text
    assert "set(AUTOROLE_GENERATED_DIR" in text
    assert "set(AUTOROLE_INFERENCE_STACK_BYTES" in text
    assert "set(AUTOROLE_INFERENCE_STRIDE" in text
    assert "set(AUTOROLE_STATE_DEPTH" in text
    assert "set(AUTOROLE_USE_CMSIS_NN" in text
    assert "set(AUTOROLE_CMSIS_OUTPUT_TILE" in text
    assert "set(AUTOROLE_CMSIS_MESSAGE_BATCH" in text
    assert "set(AUTOROLE_USE_DIRECT_DSP" in text
    assert "target_compile_definitions(app PRIVATE" in text
    assert "AUTOROLE_NODE_ID=${AUTOROLE_NODE_ID}" in text
    assert "AUTOROLE_IDENTIFY_LEDS=${AUTOROLE_IDENTIFY_LEDS}" in text
    assert "AUTOROLE_USE_CMSIS_NN=${AUTOROLE_USE_CMSIS_NN}" in text
    assert "AUTOROLE_CMSIS_OUTPUT_TILE=${AUTOROLE_CMSIS_OUTPUT_TILE}" in text
    assert "AUTOROLE_CMSIS_MESSAGE_BATCH=${AUTOROLE_CMSIS_MESSAGE_BATCH}" in text
    assert "AUTOROLE_USE_DIRECT_DSP=${AUTOROLE_USE_DIRECT_DSP}" in text
    assert "AUTOROLE_INFERENCE_STRIDE=${AUTOROLE_INFERENCE_STRIDE}" in text
    assert "AUTOROLE_STATE_DEPTH=${AUTOROLE_STATE_DEPTH}" in text


def test_identify_led_pattern_is_explicit_and_power_gated():
    text = Path("firmware/nrf52840/src/debug.cpp").read_text()

    assert "#if AUTOROLE_DEBUG_LEDS" in text
    assert "#if AUTOROLE_IDENTIFY_LEDS" in text
    assert "GPIO_DT_SPEC_GET(DT_ALIAS(led0)" in text
    header = Path("firmware/nrf52840/include/debug.h").read_text()
    assert "kAutoRoleIdentityPeriodMs = 1000" in header
    assert "kAutoRoleIdentityOnMs = 200" in header
    assert "kIdentityLedPairs[5][2]" in text
    assert "debug_identity_tick()" in text


def test_placeholder_firmware_scripts_were_replaced_by_board_farm():
    assert not Path("firmware/nrf52840/scripts/flash_all.sh").exists()
    assert not Path("firmware/nrf52840/scripts/ota_update.sh").exists()
    text = Path("scripts/hardware/board_farm.py").read_text()
    assert 'subparsers.add_parser("discover"' in text
    assert 'subparsers.add_parser("flash"' in text
    assert 'subparsers.add_parser("smoke"' in text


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
    assert "timing_counter_get" in text
    assert "timing_cycles_get" in text
    assert "profile_hz=%llu" in text
    assert "AUTOROLE_INFERENCE_STRIDE" in text
    assert '"AR1 TX node=%d' in text
    assert '"AR1 RX src="' in text
    assert "sscanf" not in text
    assert "strtol" not in text
    assert "mailbox_update(&mailbox" in text
    assert 'strcmp(line, "AR1 CLEAR")' in text
    assert 'printk("AR1 CLEAR_OK node=%d\\n"' in text
    assert "mailbox_init(&mailbox)" in text
    assert "uart_irq_rx_enable" in text
    assert "relay_rx_queue" in text


def test_firmware_int8_forward_uses_exported_weights():
    text = Path("firmware/nrf52840/src/int8_nn.cpp").read_text()
    dense = Path("firmware/nrf52840/src/dense_q7.cpp").read_text()

    assert "Placeholder implementation" not in text
    assert "evidence" not in text
    assert "autorole_sensor_encoder_0_weight" in text
    assert "autorole_message_encoder_0_weight" in text
    assert "autorole_state_update_0_weight" in text
    assert "autorole_role_head_weight" in text
    assert "autorole_msg_head_weight" in text
    assert "autorole_task_head_weight" in text
    assert "arm_nn_mat_mult_nt_t_s8_s32" in dense
    assert "AUTOROLE_CMSIS_MESSAGE_BATCH *" in dense
    assert "output_base += AUTOROLE_CMSIS_OUTPUT_TILE" in dense
    assert "SMLAD(input_0, weight_0, accumulator)" in dense
    assert 'return "direct_smlad_q7"' in dense
    assert "autorole_dense_q7_rows" in text
    assert "static ActivationWorkspace activation_workspace" in text
    assert "int autorole_activation_workspace_bytes()" in text
    assert "int autorole_inference_scratch_bytes()" in text
    assert "AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2" in text
    assert "AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7" in text
    assert "int8_t sensor_encoded[" not in text
    assert "int8_t mailbox_aggregate[" not in text


def test_firmware_has_activation_scale_header():
    text = Path("firmware/nrf52840/generated/activation_scales_autorole.h").read_text()

    assert "AUTOROLE_ACT_SENSOR_INPUT_SCALE" in text
    assert "AUTOROLE_ACT_TASK_LOGITS_SCALE" in text
