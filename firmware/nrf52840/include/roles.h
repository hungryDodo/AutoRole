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

const char* role_name(Role role);
RoleBehavior role_behavior(Role role);
