import ast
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


def test_ota_config_is_an_explicit_nonproduction_ble_smp_prototype():
    config = Path("firmware/nrf52840/prj_ota.conf").read_text()
    cmake = Path("firmware/nrf52840/CMakeLists.txt").read_text()
    default_config = Path("firmware/nrf52840/prj.conf").read_text()
    main = Path("firmware/nrf52840/src/main.cpp").read_text()
    power_cmake = Path("firmware/nrf52840/power_profile/CMakeLists.txt").read_text()
    power_config = Path("firmware/nrf52840/power_profile/prj.conf").read_text()
    source = Path("firmware/nrf52840/src/ota_smp.cpp").read_text()
    readme = Path("firmware/nrf52840/README.md").read_text()

    for symbol in (
        "CONFIG_BOOTLOADER_MCUBOOT=y",
        "CONFIG_ZCBOR=y",
        "CONFIG_MCUMGR=y",
        "CONFIG_MCUMGR_GRP_IMG=y",
        "CONFIG_MCUMGR_TRANSPORT_BT=y",
        "CONFIG_MCUMGR_TRANSPORT_BT_AUTHEN=n",
        "CONFIG_MCUMGR_TRANSPORT_BT_REASSEMBLY=y",
        "CONFIG_BT_SMP=n",
        "CONFIG_MCUMGR_GRP_OS=n",
        "CONFIG_MCUMGR_TRANSPORT_WORKQUEUE_STACK_SIZE=2048",
    ):
        assert symbol in config
    assert "set(AUTOROLE_OTA_SMP 0 CACHE STRING" in cmake
    assert "zephyr_get(${option})" in cmake
    assert "if(AUTOROLE_OTA_SMP)" in cmake
    assert "target_sources(app PRIVATE src/ota_smp.cpp)" in cmake
    assert "requires prj_ota.conf" in cmake
    assert "#if AUTOROLE_OTA_SMP" in main
    assert "ota_smp_nonproduction_start()" in main
    assert "AR1 OTA_NONPRODUCTION" in main
    assert "bt_enable(bluetooth_ready)" in source
    assert "bt_le_adv_start" in source
    assert "BT_DATA_UUID128_ALL" in source
    assert "BT_CONN_CB_DEFINE" in source
    assert "non-production" in config.lower()
    assert "not a deployable updater" in readme
    assert "CONFIG_BT=n" in default_config
    assert "CONFIG_BT=n" in power_config
    assert "ota_smp.cpp" not in power_cmake


def test_firmware_main_uses_zephyr_threads_and_queues():
    text = Path("firmware/nrf52840/src/main.cpp").read_text()
    telemetry = Path("firmware/nrf52840/src/runtime_telemetry.cpp").read_text()
    boot = Path("firmware/nrf52840/src/runtime_boot_report.cpp").read_text()
    relay = Path("firmware/nrf52840/src/runtime_usb_relay.cpp").read_text()

    assert "K_MSGQ_DEFINE(sensor_queue" in text
    assert "K_MSGQ_DEFINE(radio_queue" in text
    assert "sensor_thread" in text
    assert "inference_thread" in text
    assert "radio_thread" in text
    assert "scheduler_thread" in text
    assert "k_thread_create" in text
    assert '"AR1 BOOT node=%d' in boot
    assert '"AR1 STEP node=%d' in text
    assert '"AR1 MEM node=%d' in telemetry
    assert "k_thread_stack_space_get" in telemetry
    assert "timing_counter_get" in text
    assert "timing_cycles_get" in text
    assert "profile_hz=%llu" in boot
    assert "AUTOROLE_INFERENCE_STRIDE" in text
    assert '"AR1 TX node=%d' in relay
    assert '"AR1 RX src="' in relay
    assert "sscanf" not in relay
    assert "strtol" not in relay
    assert "const bool accepted = mailbox_update(" in relay
    assert "relay_mailbox, sender, received_seq, payload" in relay
    assert 'strcmp(line, "AR1 CLEAR")' in relay
    assert 'printk("AR1 CLEAR_OK node=%d\\n"' in relay
    assert "mailbox_init(relay_mailbox)" in relay
    assert "uart_irq_rx_enable" in relay
    assert "relay_rx_queue" in relay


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
    assert "AUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE" in text
    assert 'return "one_layer_relu_mean_sum"' in text
    assert "static ActivationWorkspace activation_workspace" in text
    assert "int autorole_activation_workspace_bytes()" in text
    assert "int autorole_inference_scratch_bytes()" in text
    assert "AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2" in text
    assert "AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7" in text
    assert "autorole_legacy_action_table_q8" in text
    assert "legacy_action_from_index" in text
    assert "st->action = decode_role_latent" in text
    assert "st->action = legacy_action_from_index" in text
    assert "int8_t sensor_encoded[" not in text
    assert "int8_t mailbox_aggregate[" not in text

    boot = Path("firmware/nrf52840/src/runtime_boot_report.cpp").read_text()
    assert 'role_mode=%s' in boot
    assert 'role_action_contract=%s' in boot
    assert 'mailbox_schema=%u mailbox_slot_order=%s mailbox_link_mode=%s message_dim=%d max_neighbors=%d meta_dim=%d' in boot
    assert "autorole_role_mode_name()" in boot
    assert "autorole_role_action_contract_name()" in boot
    assert '"continuous_latent"' not in boot
    assert '"legacy_discrete"' not in boot
    assert "const char* autorole_role_mode_name()" in text
    assert "const char* autorole_role_action_contract_name()" in text
    assert 'return "continuous"' in text
    assert 'return "legacy_discrete"' in text


def test_firmware_mailbox_rejects_stale_sequences_and_reserves_empty_sender_id():
    header = Path("firmware/nrf52840/include/mailbox.h").read_text()
    source = Path("firmware/nrf52840/src/mailbox.cpp").read_text()
    relay = Path("firmware/nrf52840/src/runtime_usb_relay.cpp").read_text()

    assert "kAutoRoleMailboxSchemaVersion = 1U" in header
    assert "kAutoRoleMailboxEmptySenderId = 0xffffU" in header
    assert 'kAutoRoleMailboxSlotOrder[] = "sender_id_ascending_compact_v1"' in header
    assert 'kAutoRoleMailboxLinkMode[] = "firmware_constant_q7_127"' in header
    assert "bool mailbox_update" in header
    assert "void mailbox_canonicalize" in header
    assert "sequence_is_newer" in source
    assert "mailbox_canonicalize(box);" in source
    assert "sender_id == kAutoRoleMailboxEmptySenderId" in source
    assert "AR1 RX_REJECT" in relay


def test_firmware_has_activation_scale_header():
    text = Path("firmware/nrf52840/generated/activation_scales_autorole.h").read_text()

    assert "AUTOROLE_ACT_SENSOR_INPUT_SCALE" in text
    assert "AUTOROLE_ACT_TASK_LOGITS_SCALE" in text


def test_active_firmware_has_no_retired_hil_dependencies():
    active_paths = (
        Path("firmware/nrf52840/CMakeLists.txt"),
        Path("firmware/nrf52840/README.md"),
        Path("firmware/nrf52840/include/autorole_config.h"),
        Path("firmware/nrf52840/src/main.cpp"),
        Path("firmware/nrf52840/src/runtime_boot_report.cpp"),
        Path("scripts/hardware/profile_firmware.py"),
    )
    retired_tokens = (
        "AUTOROLE_CADENCE_HIL",
        "AUTOROLE_RADIO_CAUSALITY_HIL",
        "runtime_cadence_hil",
        "runtime_radio_causality_hil",
        "radio_causality_boot_arm",
        "ble_mailbox_phase_filter",
    )
    for path in active_paths:
        text = path.read_text(encoding="utf-8")
        for token in retired_tokens:
            assert token not in text, f"{path} still references {token}"


def test_firmware_profile_source_snapshot_paths_exist():
    tree = ast.parse(
        Path("scripts/hardware/profile_firmware.py").read_text(encoding="utf-8")
    )
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "FIRMWARE_SOURCE_PATHS"
            for target in node.targets
        )
    )
    paths = ast.literal_eval(assignment.value)
    assert paths
    assert all(Path(path).is_file() for path in paths)
