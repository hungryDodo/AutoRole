#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

#include <stdint.h>
#include <string.h>

#include "int8_nn.h"
#include "mailbox.h"
#include "roles.h"

#ifndef AUTOROLE_PROFILE_POWER
#define AUTOROLE_PROFILE_POWER 0
#endif

#ifndef AUTOROLE_POWER_ROLE_SECONDS
#define AUTOROLE_POWER_ROLE_SECONDS 30
#endif

#ifndef AUTOROLE_POWER_FIXED_ROLE
#define AUTOROLE_POWER_FIXED_ROLE -1
#endif

#ifndef AUTOROLE_POWER_UART_MARKERS
#define AUTOROLE_POWER_UART_MARKERS 1
#endif

#if !AUTOROLE_PROFILE_POWER
#error "power_profile.cpp must only be built with AUTOROLE_PROFILE_POWER=1"
#endif

#if (AUTOROLE_POWER_FIXED_ROLE < -1) || (AUTOROLE_POWER_FIXED_ROLE > 4)
#error "AUTOROLE_POWER_FIXED_ROLE must be -1, 0, 1, 2, 3, or 4"
#endif

namespace {

constexpr uint32_t kRoleDurationMs =
    static_cast<uint32_t>(AUTOROLE_POWER_ROLE_SECONDS) * 1000U;
constexpr uint32_t kBasePeriodMs = 250U;
constexpr uint8_t kMailboxTtl = 4U;

static volatile uint32_t profile_sink;
static volatile int8_t prepared_message[AUTOROLE_MESSAGE_DIM + 2];

static AutoRoleState profile_state;
static Mailbox profile_mailbox;
static int8_t latest_sensor[AUTOROLE_SENSOR_DIM];
static uint8_t latest_mask[AUTOROLE_SENSOR_DIM];
static uint16_t profile_seq;

static void prepare_sensor_replay() {
  uint32_t checksum = 0;
  for (int i = 0; i < AUTOROLE_SENSOR_DIM; ++i) {
    latest_sensor[i] =
        static_cast<int8_t>((profile_seq + static_cast<uint16_t>(i * 7)) % 64U - 32);
    latest_mask[i] = 1;
    checksum += static_cast<uint8_t>(latest_sensor[i]);
  }
  profile_sink = checksum;
  profile_seq++;
}

static void run_inference() {
  mailbox_tick(&profile_mailbox, kMailboxTtl);
  autorole_step(&profile_state, latest_sensor, latest_mask, &profile_mailbox);
  profile_sink = static_cast<uint8_t>(profile_state.task_logits[0]);
}

static void prepare_relay_message() {
  int8_t neighbor_payload[AUTOROLE_MESSAGE_DIM];
  for (int i = 0; i < AUTOROLE_MESSAGE_DIM; ++i) {
    neighbor_payload[i] =
        static_cast<int8_t>(profile_state.outgoing[i] ^ static_cast<int8_t>(profile_seq + i));
  }
  mailbox_update(&profile_mailbox, 1U, profile_seq, neighbor_payload);

  uint32_t checksum = 0;
  for (int i = 0; i < AUTOROLE_MESSAGE_DIM; ++i) {
    prepared_message[i] = neighbor_payload[i];
    checksum += static_cast<uint8_t>(neighbor_payload[i]);
  }
  profile_sink = checksum;
}

static void prepare_reporter_message() {
  uint32_t checksum = 0;
  for (int i = 0; i < AUTOROLE_MESSAGE_DIM; ++i) {
    prepared_message[i] = profile_state.outgoing[i];
    checksum += static_cast<uint8_t>(profile_state.outgoing[i]);
  }
  prepared_message[AUTOROLE_MESSAGE_DIM] = profile_state.task_logits[0];
  prepared_message[AUTOROLE_MESSAGE_DIM + 1] = profile_state.task_logits[1];
  checksum += static_cast<uint8_t>(profile_state.task_logits[0]);
  checksum += static_cast<uint8_t>(profile_state.task_logits[1]);
  profile_sink = checksum;
}

static void reset_role_state() {
  autorole_init(&profile_state);
  mailbox_init(&profile_mailbox);
  memset(latest_sensor, 0, sizeof(latest_sensor));
  memset(latest_mask, 1, sizeof(latest_mask));
  profile_seq = 0;
}

static void sleep_until(uint32_t deadline_ms, uint32_t role_end_ms) {
  uint32_t now = k_uptime_get_32();
  uint32_t target = deadline_ms < role_end_ms ? deadline_ms : role_end_ms;
  if (target > now) {
    k_sleep(K_MSEC(target - now));
  } else {
    k_yield();
  }
}

static void run_sleep_role() {
  k_sleep(K_MSEC(kRoleDurationMs));
}

static void run_active_role(Role role) {
  reset_role_state();
  prepare_sensor_replay();

  const RoleBehavior behavior = role_behavior(role);
  const uint32_t sample_interval_ms =
      static_cast<uint32_t>(behavior.sample_period) * kBasePeriodMs;
  const uint32_t inference_interval_ms =
      static_cast<uint32_t>(behavior.infer_period) * kBasePeriodMs;

  const uint32_t start_ms = k_uptime_get_32();
  const uint32_t end_ms = start_ms + kRoleDurationMs;
  uint32_t next_sample_ms = start_ms;
  uint32_t next_inference_ms = start_ms;

  while (static_cast<int32_t>(end_ms - k_uptime_get_32()) > 0) {
    const uint32_t now = k_uptime_get_32();

    if (static_cast<int32_t>(now - next_sample_ms) >= 0) {
      prepare_sensor_replay();
      next_sample_ms += sample_interval_ms;
    }

    if (static_cast<int32_t>(now - next_inference_ms) >= 0) {
      if (role == Role::RELAY) {
        prepare_relay_message();
      }


    run_inference();
    

      if (role == Role::REPORTER) {
        prepare_reporter_message();
      }

      next_inference_ms += inference_interval_ms;
    }

    const uint32_t next_event_ms =
        next_sample_ms < next_inference_ms ? next_sample_ms : next_inference_ms;
    sleep_until(next_event_ms, end_ms);
  }
}

static void run_role(Role role) {
#if AUTOROLE_POWER_UART_MARKERS
  printk("POWER_ROLE=%s\n", role_name(role));
#endif

  if (role == Role::SLEEP) {
    run_sleep_role();
    return;
  }

  run_active_role(role);
}

}  // namespace

int main(void) {
#if AUTOROLE_POWER_FIXED_ROLE >= 0
  static const Role kFixedRole = static_cast<Role>(AUTOROLE_POWER_FIXED_ROLE);
#else
  static const Role kProfileRoles[] = {
      Role::SLEEP,
      Role::SENTINEL,
      Role::SCOUT,
      Role::RELAY,
      Role::REPORTER,
  };
#endif

#if AUTOROLE_POWER_UART_MARKERS
  printk("POWER_PROFILE_START\n");
#endif

  while (true) {
#if AUTOROLE_POWER_FIXED_ROLE >= 0
    run_role(kFixedRole);
#else
    for (Role role : kProfileRoles) {
      run_role(role);
    }
#endif
  }
}
