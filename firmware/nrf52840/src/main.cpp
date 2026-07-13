#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>
#include "autorole_config.h"
#include "debug.h"
#include "int8_nn.h"
#include "mailbox.h"
#include "roles.h"

namespace {

constexpr int kBasePeriodMs = 250;
constexpr int kSensorQueueDepth = 2;
constexpr int kRadioQueueDepth = 2;
constexpr int kThreadStackBytes = 1024;

struct SensorFrame {
  uint16_t seq;
  int8_t sensor[AUTOROLE_SENSOR_DIM];
  uint8_t mask[AUTOROLE_SENSOR_DIM];
};

struct InferenceResult {
  uint16_t seq;
  Role role;
  int8_t outgoing[AUTOROLE_MESSAGE_DIM];
  int8_t task_logits[2];
};

struct RuntimeSchedule {
  Role role;
  RoleBehavior behavior;
};

static AutoRoleState state;
static Mailbox mailbox;
static uint16_t seq = 0;
static RuntimeSchedule schedule = {Role::SENTINEL, role_behavior(Role::SENTINEL)};

K_MUTEX_DEFINE(state_mutex);
K_MUTEX_DEFINE(schedule_mutex);
K_MSGQ_DEFINE(sensor_queue, sizeof(SensorFrame), kSensorQueueDepth, 4);
K_MSGQ_DEFINE(radio_queue, sizeof(InferenceResult), kRadioQueueDepth, 4);

K_THREAD_STACK_DEFINE(sensor_stack, kThreadStackBytes);
K_THREAD_STACK_DEFINE(inference_stack, kThreadStackBytes);
K_THREAD_STACK_DEFINE(radio_stack, kThreadStackBytes);
K_THREAD_STACK_DEFINE(scheduler_stack, kThreadStackBytes);

static k_thread sensor_thread_data;
static k_thread inference_thread_data;
static k_thread radio_thread_data;
static k_thread scheduler_thread_data;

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

static void publish_schedule(Role role) {
  RuntimeSchedule local = {role, role_behavior(role)};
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

static void print_sensor_telemetry(const SensorFrame& frame) {
#if AUTOROLE_SENSOR_DIM >= 3
  printk("TELEMETRY SENSOR seq=%u x0=%d x1=%d x2=%d\n",
         frame.seq,
         static_cast<int>(frame.sensor[0]),
         static_cast<int>(frame.sensor[1]),
         static_cast<int>(frame.sensor[2]));
#elif AUTOROLE_SENSOR_DIM == 2
  printk("TELEMETRY SENSOR seq=%u x0=%d x1=%d\n",
         frame.seq,
         static_cast<int>(frame.sensor[0]),
         static_cast<int>(frame.sensor[1]));
#elif AUTOROLE_SENSOR_DIM == 1
  printk("TELEMETRY SENSOR seq=%u x0=%d\n",
         frame.seq,
         static_cast<int>(frame.sensor[0]));
#else
  printk("TELEMETRY SENSOR seq=%u\n", frame.seq);
#endif
}

static void sensor_thread(void*, void*, void*) {
  while (true) {
    RuntimeSchedule local = read_schedule();
    SensorFrame frame = {};
    frame.seq = seq++;
    replay_sensor_sample(frame.seq, frame.sensor, frame.mask);
    put_latest(&sensor_queue, &frame);
    if (frame.seq != 0 && (frame.seq % 10) == 0) {
      print_sensor_telemetry(frame);
    }
    k_sleep(K_MSEC(nonzero_period(local.behavior.sample_period) * kBasePeriodMs));
  }
}

static void inference_thread(void*, void*, void*) {
  while (true) {
    SensorFrame frame = {};
    k_msgq_get(&sensor_queue, &frame, K_FOREVER);

    RuntimeSchedule local = read_schedule();
    if ((frame.seq % nonzero_period(local.behavior.infer_period)) != 0) continue;

    InferenceResult result = {};
    result.seq = frame.seq;

    k_mutex_lock(&state_mutex, K_FOREVER);
    mailbox_tick(&mailbox, 4);
    autorole_step(&state, frame.sensor, frame.mask, &mailbox);
    result.role = state.role;
    for (int d = 0; d < AUTOROLE_MESSAGE_DIM; ++d) result.outgoing[d] = state.outgoing[d];
    result.task_logits[0] = state.task_logits[0];
    result.task_logits[1] = state.task_logits[1];
    k_mutex_unlock(&state_mutex);

    debug_set_role(result.role);
    put_latest(&radio_queue, &result);

#if AUTOROLE_TELEMETRY
    printk("node=%d seq=%u role=%s logit1=%d\n",
           AUTOROLE_NODE_ID,
           result.seq,
           role_name(result.role),
           result.task_logits[1]);
#endif
  }
}

static void radio_thread(void*, void*, void*) {
  while (true) {
    InferenceResult result = {};
    k_msgq_get(&radio_queue, &result, K_FOREVER);
    RoleBehavior behavior = role_behavior(result.role);
    if (behavior.payload_bytes == 0) continue;
    // Transport milestone: replace with BLE, ESB, or 802.15.4 TX/RX callbacks.
    // For now this thread owns the outgoing message cadence and radio window timing.
    k_sleep(K_MSEC(behavior.rx_window_ms));
  }
}

static void scheduler_thread(void*, void*, void*) {
  while (true) {
    Role role;
    k_mutex_lock(&state_mutex, K_FOREVER);
    role = state.role;
    k_mutex_unlock(&state_mutex);
    publish_schedule(role);
    k_sleep(K_MSEC(100));
  }
}

}  // namespace

int main(void) {
  debug_init();
  mailbox_init(&mailbox);
  autorole_init(&state);
  publish_schedule(state.role);
  printk("AutoRole-Tiny node %d boot\n", AUTOROLE_NODE_ID);
  
  printk("TELEMETRY BOOT node=%d telemetry=manual_v0_1\n",
       AUTOROLE_NODE_ID);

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

  while (true) k_sleep(K_FOREVER);
}
