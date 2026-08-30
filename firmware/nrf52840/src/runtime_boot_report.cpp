#include "runtime_boot_report.h"

#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#if AUTOROLE_TELEMETRY
#include <zephyr/timing/timing.h>
#endif

#include "autorole_config.h"
#if AUTOROLE_DIRECT_RADIO
#include "ble_mailbox_transport.h"
#include "direct_radio_schedule.h"
#endif
#include "debug.h"
#include "int8_nn.h"
#include "mailbox.h"
#include "sensor_source.h"

void runtime_print_boot_report(
    int node_id, bool sensor_source_ready, int direct_radio_start_error,
    bool relay_ready) {
  printk("AR1 BOOT node=%d quant=%s task_scale_log2=%d role_mode=%s role_action_contract=%s mailbox_schema=%u mailbox_slot_order=%s mailbox_link_mode=%s message_dim=%d max_neighbors=%d meta_dim=%d cycle_hz=%u profile_hz=%llu base_ms=%d inference_stride=%d state_depth=%d identify_leds=%d identify_pattern=%d identify_period_ms=%d identify_on_ms=%d kernel=%s kernel_scratch=%d activation_workspace=%d inference_scratch=%d cmsis_nn=%d cmsis_tile=%d cmsis_message_batch=%d direct_radio=%d direct_radio_start_error=%d\n",
         node_id, autorole_quant_contract_name(),
         autorole_task_output_scale_log2(), autorole_role_mode_name(),
         autorole_role_action_contract_name(),
         static_cast<unsigned int>(kAutoRoleMailboxSchemaVersion),
         kAutoRoleMailboxSlotOrder, kAutoRoleMailboxLinkMode,
         AUTOROLE_MESSAGE_DIM, AUTOROLE_MAX_NEIGHBORS, AUTOROLE_META_DIM,
         static_cast<unsigned int>(CONFIG_SYS_CLOCK_HW_CYCLES_PER_SEC),
#if AUTOROLE_TELEMETRY
         static_cast<unsigned long long>(timing_freq_get()),
#else
         0ULL,
#endif
         AUTOROLE_BASE_PERIOD_MS, AUTOROLE_INFERENCE_STRIDE,
         AUTOROLE_STATE_DEPTH, AUTOROLE_IDENTIFY_LEDS,
         debug_identity_pattern(), kAutoRoleIdentityPeriodMs,
         kAutoRoleIdentityOnMs, autorole_kernel_name(),
         autorole_kernel_scratch_bytes(),
         autorole_activation_workspace_bytes(),
         autorole_inference_scratch_bytes(), AUTOROLE_USE_CMSIS_NN,
         AUTOROLE_CMSIS_OUTPUT_TILE, AUTOROLE_CMSIS_MESSAGE_BATCH,
         AUTOROLE_DIRECT_RADIO, direct_radio_start_error);
  printk("AR1 RELAY node=%d ready=%u\n", node_id, relay_ready ? 1U : 0U);
  printk("AR1 SENSOR source=%s init_ready=%u onchip_temp=%d\n",
         sensor_source_name(), sensor_source_ready ? 1U : 0U,
         AUTOROLE_ONCHIP_TEMP);
#if AUTOROLE_DIRECT_RADIO
  printk("AR1 RADIO_CONTRACT rx=next_window_hard rx_max_ms=%d tx=q8_credit tx_window_ms=%u adv_interval_ms=%u ack=0 retry=0 topology=physical_all_nearby\n",
         AUTOROLE_BASE_PERIOD_MS, kDirectRadioTransmitWindowMs,
         kBleMailboxAdvertisingIntervalMs);
#endif
}
