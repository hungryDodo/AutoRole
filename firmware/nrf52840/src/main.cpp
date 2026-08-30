#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

#include <string.h>

#if AUTOROLE_TELEMETRY
#include <zephyr/timing/timing.h>
#endif

#include "autorole_config.h"
#if AUTOROLE_USB_RELAY
#include "runtime_usb_relay.h"
#endif
#include "debug.h"
#include "int8_nn.h"
#include "mailbox.h"
#include "runtime_boot_report.h"
#include "runtime_cadence.h"
#include "runtime_queue.h"
#include "runtime_schedule.h"
#if AUTOROLE_TELEMETRY
#include "runtime_telemetry.h"
#endif
#include "sensor_source.h"
#if AUTOROLE_DIRECT_RADIO
#include "ble_mailbox_transport.h"
#include "direct_radio_schedule.h"
#endif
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
  uint32_t tick;
  uint16_t seq;
  RuntimeSchedule schedule;
  RuntimeCadenceDecision decision;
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
  uint8_t message_head_active, task_head_active;
  int8_t outgoing[AUTOROLE_MESSAGE_DIM];
  int8_t task_logits[AUTOROLE_TASK_DIM];
};

static AutoRoleState state;
static Mailbox mailbox;
static uint32_t base_tick = 0;
static uint16_t sample_seq = 0;
K_MUTEX_DEFINE(state_mutex);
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
#if AUTOROLE_DIRECT_RADIO
static DirectRadioScheduleState direct_radio_schedule_state = {};

static void handle_direct_mailbox_packet(const BleMailboxPacket* packet, void*) {
  if (packet == nullptr) return;
  k_mutex_lock(&state_mutex, K_FOREVER);
  const bool accepted = mailbox_update(
      &mailbox, packet->sender_id, packet->sequence, packet->payload);
  (void)accepted;
  k_mutex_unlock(&state_mutex);
}
#endif

static RuntimeSchedule publish_schedule(Role role, const RoleLatentAction& action) {
  return runtime_schedule_publish(role, action);
}

static void sensor_thread(void*, void*, void*) {
  int8_t held_sensor[AUTOROLE_SENSOR_DIM] = {};
  uint8_t held_mask[AUTOROLE_SENSOR_DIM] = {};
  int64_t next_tick_ms = k_uptime_get();
  while (true) {
    SensorFrame frame = {};
    frame.tick = base_tick++;
    frame.schedule = runtime_schedule_read();
    frame.decision = runtime_cadence_decision(
        frame.tick, frame.schedule.behavior, kInferenceStride);
    if (frame.decision.sample_due) {
      frame.seq = sample_seq++;
      (void)sensor_source_sample(frame.seq, frame.sensor, frame.mask);
      memcpy(held_sensor, frame.sensor, sizeof(held_sensor));
      memcpy(held_mask, frame.mask, sizeof(held_mask));
    } else {
      frame.seq = static_cast<uint16_t>(sample_seq - 1U);
      memcpy(frame.sensor, held_sensor, sizeof(frame.sensor));
      memcpy(frame.mask, held_mask, sizeof(frame.mask));
    }

    (void)runtime_queue_put_latest(&sensor_queue, &frame);
    next_tick_ms += kBasePeriodMs;
    const int64_t remaining_ms = next_tick_ms - k_uptime_get();
    if (remaining_ms > 0) {
      k_sleep(K_MSEC(static_cast<uint32_t>(remaining_ms)));
    } else {
      next_tick_ms = k_uptime_get();
    }
  }
}

static void inference_thread(void*, void*, void*) {
  while (true) {
    SensorFrame frame = {};
    k_msgq_get(&sensor_queue, &frame, K_FOREVER);
    InferenceResult result = {};
    result.seq = static_cast<uint16_t>(frame.tick);
    k_mutex_lock(&state_mutex, K_FOREVER);
    mailbox_tick(&mailbox, 4);
    if (frame.decision.inference_due) {
#if AUTOROLE_TELEMETRY
      timing_t start_cycles = timing_counter_get();
#endif
      autorole_step(&state, frame.sensor, frame.mask, &mailbox);
#if AUTOROLE_TELEMETRY
      timing_t end_cycles = timing_counter_get();
      result.inference_cycles = static_cast<uint32_t>(
          timing_cycles_get(&start_cycles, &end_cycles));
#endif
    }
    result.neighbor_count = mailbox_valid_count(&mailbox);
    result.role = state.role;
    result.action = state.action;
    result.message_head_active = state.message_head_active;
    result.task_head_active = state.task_head_active;
    for (int d = 0; d < AUTOROLE_ROLE_COUNT; ++d) {
      result.role_latent[d] = state.role_latent[d];
    }
    for (int d = 0; d < AUTOROLE_MESSAGE_DIM; ++d) {
      result.outgoing[d] = state.outgoing[d];
    }
    for (int d = 0; d < AUTOROLE_TASK_DIM; ++d) {
      result.task_logits[d] = state.task_logits[d];
    }
    k_mutex_unlock(&state_mutex);
    RuntimeSchedule output_schedule = frame.schedule;
    if (frame.decision.inference_due) {
      output_schedule = publish_schedule(result.role, result.action);
      result.role = output_schedule.role;
      result.action = output_schedule.action;
    }
    debug_set_role(result.role);
#if AUTOROLE_TELEMETRY
    if (frame.decision.inference_due) {
      k_mutex_lock(&telemetry_mutex, K_FOREVER);
      printk("AR1 STEP node=%d seq=%u neighbors=%u cycles=%u role_legacy=%s latent=%d,%d,%d,%d,%d action=%u,%u,%u,%u,%u head_active=%u,%u task0=%d\n",
             AUTOROLE_NODE_ID, result.seq,
             static_cast<unsigned int>(result.neighbor_count),
             static_cast<unsigned int>(result.inference_cycles),
             role_name(result.role), result.role_latent[0], result.role_latent[1], result.role_latent[2],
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
    }
#endif
    if (frame.decision.radio_due) {
      (void)runtime_queue_put_latest(&radio_queue, &result);
    }
  }
}

#if AUTOROLE_TELEMETRY
static void print_memory_telemetry();
#endif

static void radio_thread(void*, void*, void*) {
  while (true) {
#if AUTOROLE_DIRECT_RADIO
    (void)ble_mailbox_transport_poll();
#endif
    InferenceResult result = {};
    const bool has_result = k_msgq_get(&radio_queue, &result, K_MSEC(5)) == 0;
#if AUTOROLE_USB_RELAY
    runtime_usb_relay_poll();
#endif
    if (!has_result) continue;
#if AUTOROLE_DIRECT_RADIO
    const DirectRadioPlan plan = direct_radio_plan_step(
        result.action, result.message_head_active != 0U,
        direct_radio_schedule_state);
    const BleMailboxWindowResult window = ble_mailbox_transport_run_window(
        static_cast<uint16_t>(AUTOROLE_NODE_ID), result.seq, result.outgoing,
        plan.receive_window_ms, plan.transmit_window_ms,
        kDirectRadioPollIntervalMs);
#if AUTOROLE_TELEMETRY
    const BleMailboxTransportStats radio_stats = ble_mailbox_transport_stats();
    k_mutex_lock(&telemetry_mutex, K_FOREVER);
    printk("AR1 RADIO seq=%u rx_ms=%u tx_slot=%u tx_enabled=%u tx_ms=%u errors=%d,%d,%d,%d elapsed_ms=%u rx_stats=%u,%u,%u,%u\n",
           result.seq, plan.receive_window_ms, plan.transmit_slot_selected ? 1U : 0U,
           plan.transmit_enabled ? 1U : 0U, plan.transmit_window_ms,
           window.receive_start_error, window.receive_stop_error,
           window.transmit_start_error, window.transmit_stop_error,
           window.elapsed_ms, radio_stats.received_frames_queued,
           radio_stats.receive_queue_drops, radio_stats.closed_callback_drops,
           radio_stats.packets_delivered);
    k_mutex_unlock(&telemetry_mutex);
#endif
#else
    if (!result.message_head_active) continue;
    RoleBehavior behavior = role_behavior(result.action);
    if (behavior.payload_bytes == 0) continue;
#if AUTOROLE_USB_RELAY
    runtime_usb_relay_print_tx(result.seq, result.outgoing);
#endif
    k_sleep(K_MSEC(behavior.rx_window_ms));
#endif
  }
}

static void scheduler_thread(void*, void*, void*) {
  while (true) {
#if AUTOROLE_IDENTIFY_LEDS
    debug_identity_tick();
#endif
    k_sleep(K_MSEC(100));
  }
}

#if AUTOROLE_TELEMETRY
static void print_memory_telemetry() {
  const k_tid_t threads[] = {
      &sensor_thread_data, &inference_thread_data, &radio_thread_data,
      &scheduler_thread_data, main_thread_id};
  const uint32_t sizes[] = {
      kThreadStackBytes, kInferenceStackBytes, kThreadStackBytes,
      kThreadStackBytes, CONFIG_MAIN_STACK_SIZE};
  runtime_print_memory_telemetry(
      AUTOROLE_NODE_ID, &telemetry_mutex, threads, sizes, 5U);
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
  (void)publish_schedule(state.role, state.action);
  const bool sensor_source_ready = sensor_source_init();
#if AUTOROLE_DIRECT_RADIO
  const int direct_radio_start_error = ble_mailbox_transport_start(
      static_cast<uint16_t>(AUTOROLE_NODE_ID), handle_direct_mailbox_packet, nullptr);
#else
  const int direct_radio_start_error = 0;
#endif
#if AUTOROLE_OTA_SMP
  const int ota_start_error = ota_smp_nonproduction_start();
  printk("AR1 OTA_NONPRODUCTION enabled=1 auth=0 confirm=unverified "
         "rollback=unverified start_error=%d\n", ota_start_error);
#endif
#if AUTOROLE_USB_RELAY
  const bool relay_ready = runtime_usb_relay_init(
      &mailbox, &state_mutex, &telemetry_mutex, AUTOROLE_NODE_ID);
#else
  const bool relay_ready = false;
#endif
  runtime_print_boot_report(AUTOROLE_NODE_ID, sensor_source_ready,
                            direct_radio_start_error, relay_ready);
  k_thread_create(
      &sensor_thread_data, sensor_stack, K_THREAD_STACK_SIZEOF(sensor_stack),
      sensor_thread, nullptr, nullptr, nullptr, 5, 0, K_NO_WAIT);
  k_thread_create(
      &inference_thread_data, inference_stack,
      K_THREAD_STACK_SIZEOF(inference_stack), inference_thread, nullptr,
      nullptr, nullptr, 5, 0, K_NO_WAIT);
  k_thread_create(
      &radio_thread_data, radio_stack, K_THREAD_STACK_SIZEOF(radio_stack),
      radio_thread, nullptr, nullptr, nullptr, 6, 0, K_NO_WAIT);
  k_thread_create(
      &scheduler_thread_data, scheduler_stack,
      K_THREAD_STACK_SIZEOF(scheduler_stack), scheduler_thread, nullptr,
      nullptr, nullptr, 7, 0, K_NO_WAIT);
  while (true) {
    k_sleep(K_SECONDS(5));
#if AUTOROLE_TELEMETRY
    print_memory_telemetry();
#endif
  }
}
