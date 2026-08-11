#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#if AUTOROLE_TELEMETRY
#include <zephyr/timing/timing.h>
#endif
#include "autorole_config.h"
#if AUTOROLE_USB_RELAY
#include <zephyr/device.h>
#include <zephyr/devicetree.h>
#include <zephyr/drivers/uart.h>
#include <string.h>
#endif
#include "debug.h"
#include "int8_nn.h"
#include "mailbox.h"
#if AUTOROLE_OTA_SMP
#include "ota_smp.h"
#endif
#include "roles.h"

namespace {

constexpr int kBasePeriodMs = AUTOROLE_BASE_PERIOD_MS;
constexpr int kInferenceStride = AUTOROLE_INFERENCE_STRIDE;
static_assert(kInferenceStride > 0, "inference stride must be positive");
constexpr int kSensorQueueDepth = 2;
constexpr int kRadioQueueDepth = 2;
constexpr int kThreadStackBytes = 1024;
constexpr int kInferenceStackBytes = AUTOROLE_INFERENCE_STACK_BYTES;

struct SensorFrame {
  uint16_t seq;
  int8_t sensor[AUTOROLE_SENSOR_DIM];
  uint8_t mask[AUTOROLE_SENSOR_DIM];
};

struct InferenceResult {
  uint16_t seq;
  uint8_t neighbor_count;
  uint32_t inference_cycles;
  Role role;
  int8_t role_latent[AUTOROLE_ROLE_COUNT];
  RoleLatentAction action;
  uint8_t message_head_active;
  uint8_t task_head_active;
  int8_t outgoing[AUTOROLE_MESSAGE_DIM];
  int8_t task_logits[AUTOROLE_TASK_DIM];
};

struct RuntimeSchedule {
  Role role;
  RoleLatentAction action;
  RoleBehavior behavior;
};

static AutoRoleState state;
static Mailbox mailbox;
static uint16_t seq = 0;
static RuntimeSchedule schedule = {
    Role::SENTINEL,
    legacy_role_action(Role::SENTINEL),
    role_behavior(Role::SENTINEL),
};

K_MUTEX_DEFINE(state_mutex);
K_MUTEX_DEFINE(schedule_mutex);
K_MUTEX_DEFINE(telemetry_mutex);
K_MSGQ_DEFINE(sensor_queue, sizeof(SensorFrame), kSensorQueueDepth, 4);
K_MSGQ_DEFINE(radio_queue, sizeof(InferenceResult), kRadioQueueDepth, 4);

K_THREAD_STACK_DEFINE(sensor_stack, kThreadStackBytes);
K_THREAD_STACK_DEFINE(inference_stack, kInferenceStackBytes);
K_THREAD_STACK_DEFINE(radio_stack, kThreadStackBytes);
K_THREAD_STACK_DEFINE(scheduler_stack, kThreadStackBytes);

static k_thread sensor_thread_data;
static k_thread inference_thread_data;
static k_thread radio_thread_data;
static k_thread scheduler_thread_data;
static k_tid_t main_thread_id;

#if AUTOROLE_USB_RELAY
static const device* relay_uart = DEVICE_DT_GET(DT_CHOSEN(zephyr_console));
static char relay_rx_line[192];
static size_t relay_rx_length;
K_MSGQ_DEFINE(relay_rx_queue, sizeof(uint8_t), 128, 1);

static void relay_uart_isr(const struct device* uart, void*) {
  if (!uart_irq_update(uart)) return;
  while (uart_irq_rx_ready(uart)) {
    uint8_t bytes[16];
    const int received = uart_fifo_read(uart, bytes, sizeof(bytes));
    if (received <= 0) break;
    for (int index = 0; index < received; ++index) {
      (void)k_msgq_put(&relay_rx_queue, &bytes[index], K_NO_WAIT);
    }
  }
}

static bool init_relay_uart() {
  if (!device_is_ready(relay_uart)) return false;
  if (uart_irq_callback_user_data_set(relay_uart, relay_uart_isr, nullptr) != 0) return false;
  uart_irq_rx_enable(relay_uart);
  return true;
}

static bool parse_uint16(const char*& cursor, uint16_t& value) {
  if (*cursor < '0' || *cursor > '9') return false;
  uint32_t parsed = 0;
  do {
    parsed = parsed * 10U + static_cast<uint32_t>(*cursor - '0');
    if (parsed > UINT16_MAX) return false;
    ++cursor;
  } while (*cursor >= '0' && *cursor <= '9');
  value = static_cast<uint16_t>(parsed);
  return true;
}

static bool parse_int8(const char*& cursor, int8_t& value) {
  const bool negative = *cursor == '-';
  if (negative) ++cursor;
  if (*cursor < '0' || *cursor > '9') return false;
  uint16_t parsed = 0;
  do {
    parsed = static_cast<uint16_t>(parsed * 10U + static_cast<uint16_t>(*cursor - '0'));
    if (parsed > (negative ? 128U : 127U)) return false;
    ++cursor;
  } while (*cursor >= '0' && *cursor <= '9');
  value = static_cast<int8_t>(negative ? -static_cast<int16_t>(parsed) : parsed);
  return true;
}

static bool parse_relay_payload(const char* cursor, int8_t* payload) {
  for (int index = 0; index < AUTOROLE_MESSAGE_DIM; ++index) {
    if (!parse_int8(cursor, payload[index])) return false;
    if (index + 1 < AUTOROLE_MESSAGE_DIM) {
      if (*cursor != ',') return false;
      ++cursor;
    } else if (*cursor != '\0') {
      return false;
    }
  }
  return true;
}

static void handle_relay_line(char* line) {
  if (strcmp(line, "AR1 CLEAR") == 0) {
    k_mutex_lock(&state_mutex, K_FOREVER);
    mailbox_init(&mailbox);
    k_mutex_unlock(&state_mutex);
    k_mutex_lock(&telemetry_mutex, K_FOREVER);
    printk("AR1 CLEAR_OK node=%d\n", AUTOROLE_NODE_ID);
    k_mutex_unlock(&telemetry_mutex);
    return;
  }
  constexpr char kPrefix[] = "AR1 RX src=";
  constexpr char kSequence[] = " seq=";
  constexpr char kPayload[] = " payload=";
  if (strncmp(line, kPrefix, sizeof(kPrefix) - 1) != 0) return;
  const char* cursor = line + sizeof(kPrefix) - 1;
  uint16_t sender = 0;
  uint16_t received_seq = 0;
  if (!parse_uint16(cursor, sender)) return;
  if (strncmp(cursor, kSequence, sizeof(kSequence) - 1) != 0) return;
  cursor += sizeof(kSequence) - 1;
  if (!parse_uint16(cursor, received_seq)) return;
  if (strncmp(cursor, kPayload, sizeof(kPayload) - 1) != 0) return;
  cursor += sizeof(kPayload) - 1;
  int8_t payload[AUTOROLE_MESSAGE_DIM];
  if (!parse_relay_payload(cursor, payload)) return;

  k_mutex_lock(&state_mutex, K_FOREVER);
  const bool accepted = mailbox_update(&mailbox, sender, received_seq, payload);
  const uint8_t neighbor_count = mailbox_valid_count(&mailbox);
  k_mutex_unlock(&state_mutex);
  k_mutex_lock(&telemetry_mutex, K_FOREVER);
  if (accepted) {
    printk("AR1 RX_OK node=%d src=%u seq=%u neighbors=%u\n",
           AUTOROLE_NODE_ID, static_cast<unsigned int>(sender),
           static_cast<unsigned int>(received_seq), static_cast<unsigned int>(neighbor_count));
  } else {
    printk("AR1 RX_REJECT node=%d src=%u seq=%u reason=stale_or_invalid\n",
           AUTOROLE_NODE_ID, static_cast<unsigned int>(sender),
           static_cast<unsigned int>(received_seq));
  }
  k_mutex_unlock(&telemetry_mutex);
}

static void poll_relay_uart() {
  uint8_t byte = 0;
  while (k_msgq_get(&relay_rx_queue, &byte, K_NO_WAIT) == 0) {
    if (byte == '\r') continue;
    if (byte == '\n') {
      relay_rx_line[relay_rx_length] = '\0';
      handle_relay_line(relay_rx_line);
      relay_rx_length = 0;
      continue;
    }
    if (relay_rx_length + 1 < sizeof(relay_rx_line)) {
      relay_rx_line[relay_rx_length++] = static_cast<char>(byte);
    } else {
      relay_rx_length = 0;
    }
  }
}

static void print_relay_tx(const InferenceResult& result) {
  char line[192];
  int offset = snprintk(line, sizeof(line), "AR1 TX node=%d seq=%u payload=",
                        AUTOROLE_NODE_ID, result.seq);
  for (int index = 0; index < AUTOROLE_MESSAGE_DIM && offset > 0 && offset < static_cast<int>(sizeof(line)); ++index) {
    offset += snprintk(line + offset, sizeof(line) - static_cast<size_t>(offset),
                       index == 0 ? "%d" : ",%d", result.outgoing[index]);
  }
  if (offset > 0 && offset < static_cast<int>(sizeof(line))) {
    k_mutex_lock(&telemetry_mutex, K_FOREVER);
    printk("%s\n", line);
    k_mutex_unlock(&telemetry_mutex);
  }
}
#endif

static uint16_t nonzero_period(uint16_t period) {
  return period == 0 ? 1 : period;
}

static RuntimeSchedule read_schedule() {
  RuntimeSchedule local;
  k_mutex_lock(&schedule_mutex, K_FOREVER);
  local = schedule;
  k_mutex_unlock(&schedule_mutex);
  return local;
}

static void publish_schedule(Role role, const RoleLatentAction& action) {
  RuntimeSchedule local = {role, action, role_behavior(action)};
  k_mutex_lock(&schedule_mutex, K_FOREVER);
  schedule = local;
  k_mutex_unlock(&schedule_mutex);
}

static void replay_sensor_sample(uint16_t sample_seq, int8_t* sensor, uint8_t* mask) {
  // Data-replay milestone: replace with flash-backed stream or live sensors.
  for (int i = 0; i < AUTOROLE_SENSOR_DIM; ++i) {
    sensor[i] = static_cast<int8_t>((sample_seq + i * 7) % 64 - 32);
    mask[i] = 1;
  }
}

static void put_latest(k_msgq* queue, const void* item) {
  if (k_msgq_put(queue, item, K_NO_WAIT) == 0) return;
  k_msgq_purge(queue);
  (void)k_msgq_put(queue, item, K_NO_WAIT);
}

static void sensor_thread(void*, void*, void*) {
  while (true) {
    RuntimeSchedule local = read_schedule();
    SensorFrame frame = {};
    frame.seq = seq++;
    replay_sensor_sample(frame.seq, frame.sensor, frame.mask);
    put_latest(&sensor_queue, &frame);
    k_sleep(K_MSEC(nonzero_period(local.behavior.sample_period) * kBasePeriodMs));
  }
}

static void inference_thread(void*, void*, void*) {
  while (true) {
    SensorFrame frame = {};
    k_msgq_get(&sensor_queue, &frame, K_FOREVER);

    RuntimeSchedule local = read_schedule();
    const uint32_t inference_period =
        static_cast<uint32_t>(nonzero_period(local.behavior.infer_period)) * kInferenceStride;
    if ((frame.seq % inference_period) != 0) continue;

    InferenceResult result = {};
    result.seq = frame.seq;

    k_mutex_lock(&state_mutex, K_FOREVER);
    mailbox_tick(&mailbox, 4);
#if AUTOROLE_TELEMETRY
    timing_t start_cycles = timing_counter_get();
#endif
    autorole_step(&state, frame.sensor, frame.mask, &mailbox);
#if AUTOROLE_TELEMETRY
    timing_t end_cycles = timing_counter_get();
    result.inference_cycles = static_cast<uint32_t>(
        timing_cycles_get(&start_cycles, &end_cycles));
#else
    result.inference_cycles = 0;
#endif
    result.neighbor_count = mailbox_valid_count(&mailbox);
    result.role = state.role;
    result.action = state.action;
    result.message_head_active = state.message_head_active;
    result.task_head_active = state.task_head_active;
    for (int d = 0; d < AUTOROLE_ROLE_COUNT; ++d) result.role_latent[d] = state.role_latent[d];
    for (int d = 0; d < AUTOROLE_MESSAGE_DIM; ++d) result.outgoing[d] = state.outgoing[d];
    for (int d = 0; d < AUTOROLE_TASK_DIM; ++d) result.task_logits[d] = state.task_logits[d];
    k_mutex_unlock(&state_mutex);

    debug_set_role(result.role);
    put_latest(&radio_queue, &result);

#if AUTOROLE_TELEMETRY
    k_mutex_lock(&telemetry_mutex, K_FOREVER);
    printk("AR1 STEP node=%d seq=%u neighbors=%u cycles=%u role_legacy=%s latent=%d,%d,%d,%d,%d action=%u,%u,%u,%u,%u head_active=%u,%u task0=%d\n",
           AUTOROLE_NODE_ID,
           result.seq,
           static_cast<unsigned int>(result.neighbor_count),
           static_cast<unsigned int>(result.inference_cycles),
           role_name(result.role),
           result.role_latent[0], result.role_latent[1], result.role_latent[2],
           result.role_latent[3], result.role_latent[4],
           static_cast<unsigned int>(result.action.sensing_q8),
           static_cast<unsigned int>(result.action.communication_q8),
           static_cast<unsigned int>(result.action.compute_q8),
           static_cast<unsigned int>(result.action.message_q8),
           static_cast<unsigned int>(result.action.task_q8),
           static_cast<unsigned int>(result.message_head_active),
           static_cast<unsigned int>(result.task_head_active),
           result.task_logits[0]);
    k_mutex_unlock(&telemetry_mutex);
#endif
  }
}

static void radio_thread(void*, void*, void*) {
  while (true) {
    InferenceResult result = {};
    const bool has_result = k_msgq_get(&radio_queue, &result, K_MSEC(5)) == 0;
#if AUTOROLE_USB_RELAY
    poll_relay_uart();
#endif
    if (!has_result) continue;
    if (!result.message_head_active) continue;
    RoleBehavior behavior = role_behavior(result.action);
    if (behavior.payload_bytes == 0) continue;
#if AUTOROLE_USB_RELAY
    print_relay_tx(result);
#endif
    // Transport milestone: replace with BLE, ESB, or 802.15.4 TX/RX callbacks.
    // For now this thread owns the outgoing message cadence and radio window timing.
    k_sleep(K_MSEC(behavior.rx_window_ms));
  }
}

static void scheduler_thread(void*, void*, void*) {
  while (true) {
#if AUTOROLE_IDENTIFY_LEDS
    debug_identity_tick();
#endif
    Role role;
    RoleLatentAction action;
    k_mutex_lock(&state_mutex, K_FOREVER);
    role = state.role;
    action = state.action;
    k_mutex_unlock(&state_mutex);
    publish_schedule(role, action);
    k_sleep(K_MSEC(100));
  }
}

#if AUTOROLE_TELEMETRY
static void print_memory_telemetry() {
  size_t sensor_free = 0;
  size_t inference_free = 0;
  size_t radio_free = 0;
  size_t scheduler_free = 0;
  size_t main_free = 0;
  (void)k_thread_stack_space_get(&sensor_thread_data, &sensor_free);
  (void)k_thread_stack_space_get(&inference_thread_data, &inference_free);
  (void)k_thread_stack_space_get(&radio_thread_data, &radio_free);
  (void)k_thread_stack_space_get(&scheduler_thread_data, &scheduler_free);
  (void)k_thread_stack_space_get(main_thread_id, &main_free);
  k_mutex_lock(&telemetry_mutex, K_FOREVER);
  printk("AR1 MEM node=%d stack_free=%u,%u,%u,%u,%u stack_size=%d,%d,%d,%d,%d\n",
         AUTOROLE_NODE_ID,
         static_cast<unsigned int>(sensor_free),
         static_cast<unsigned int>(inference_free),
         static_cast<unsigned int>(radio_free),
         static_cast<unsigned int>(scheduler_free),
         static_cast<unsigned int>(main_free),
         kThreadStackBytes, kInferenceStackBytes, kThreadStackBytes, kThreadStackBytes,
         CONFIG_MAIN_STACK_SIZE);
  k_mutex_unlock(&telemetry_mutex);
}
#endif

}  // namespace

int main(void) {
  main_thread_id = k_current_get();
#if AUTOROLE_TELEMETRY
  timing_init();
  timing_start();
#endif
  debug_init();
  mailbox_init(&mailbox);
  autorole_init(&state);
  publish_schedule(state.role, state.action);
#if AUTOROLE_OTA_SMP
  const int ota_start_error = ota_smp_nonproduction_start();
  printk("AR1 OTA_NONPRODUCTION enabled=1 auth=0 confirm=unverified "
         "rollback=unverified start_error=%d\n", ota_start_error);
#endif
#if AUTOROLE_USB_RELAY
  const bool relay_ready = init_relay_uart();
#else
  const bool relay_ready = false;
#endif
  printk("AR1 BOOT node=%d quant=%s task_scale_log2=%d role_mode=%s role_action_contract=%s mailbox_schema=%u mailbox_slot_order=%s mailbox_link_mode=%s message_dim=%d max_neighbors=%d meta_dim=%d cycle_hz=%u profile_hz=%llu base_ms=%d inference_stride=%d state_depth=%d identify_leds=%d identify_pattern=%d identify_period_ms=%d identify_on_ms=%d kernel=%s kernel_scratch=%d activation_workspace=%d inference_scratch=%d cmsis_nn=%d cmsis_tile=%d cmsis_message_batch=%d\n",
         AUTOROLE_NODE_ID, autorole_quant_contract_name(),
         autorole_task_output_scale_log2(),
         autorole_role_mode_name(),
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
         kBasePeriodMs, kInferenceStride, AUTOROLE_STATE_DEPTH,
         AUTOROLE_IDENTIFY_LEDS, debug_identity_pattern(),
         kAutoRoleIdentityPeriodMs, kAutoRoleIdentityOnMs, autorole_kernel_name(),
         autorole_kernel_scratch_bytes(), autorole_activation_workspace_bytes(),
         autorole_inference_scratch_bytes(), AUTOROLE_USE_CMSIS_NN,
         AUTOROLE_CMSIS_OUTPUT_TILE, AUTOROLE_CMSIS_MESSAGE_BATCH);
  printk("AR1 RELAY node=%d ready=%u\n", AUTOROLE_NODE_ID, relay_ready ? 1U : 0U);

  k_thread_create(&sensor_thread_data, sensor_stack, K_THREAD_STACK_SIZEOF(sensor_stack),
                  sensor_thread, nullptr, nullptr, nullptr, 5, 0, K_NO_WAIT);
  k_thread_name_set(&sensor_thread_data, "autorole_sensor");

  k_thread_create(&inference_thread_data, inference_stack, K_THREAD_STACK_SIZEOF(inference_stack),
                  inference_thread, nullptr, nullptr, nullptr, 5, 0, K_NO_WAIT);
  k_thread_name_set(&inference_thread_data, "autorole_infer");

  k_thread_create(&radio_thread_data, radio_stack, K_THREAD_STACK_SIZEOF(radio_stack),
                  radio_thread, nullptr, nullptr, nullptr, 6, 0, K_NO_WAIT);
  k_thread_name_set(&radio_thread_data, "autorole_radio");

  k_thread_create(&scheduler_thread_data, scheduler_stack, K_THREAD_STACK_SIZEOF(scheduler_stack),
                  scheduler_thread, nullptr, nullptr, nullptr, 7, 0, K_NO_WAIT);
  k_thread_name_set(&scheduler_thread_data, "autorole_sched");

  while (true) {
    k_sleep(K_SECONDS(5));
#if AUTOROLE_TELEMETRY
    print_memory_telemetry();
#endif
  }
}
