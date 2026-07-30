#pragma once
#include <stdint.h>

enum class Role : uint8_t {
  SLEEP = 0,
  SENTINEL = 1,
  SCOUT = 2,
  RELAY = 3,
  REPORTER = 4,
};

struct RoleBehavior {
  uint16_t sample_period;
  uint16_t infer_period;
  uint16_t rx_window_ms;
  uint8_t tx_probability_q8;
  uint8_t payload_bytes;
};

// Replaceable continuous role-to-action boundary. Each gate spans [0, 255].
struct RoleLatentAction {
  uint8_t sensing_q8;
  uint8_t communication_q8;
  uint8_t compute_q8;
  uint8_t message_q8;
  uint8_t task_q8;
};

const char* role_name(Role role);
RoleBehavior role_behavior(Role role);
RoleLatentAction decode_role_latent(const int8_t* latent, int latent_dim);
RoleLatentAction legacy_role_action(Role role);
RoleBehavior role_behavior(const RoleLatentAction& action);
