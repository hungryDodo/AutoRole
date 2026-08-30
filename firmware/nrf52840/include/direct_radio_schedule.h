#pragma once

#include <stdint.h>

#include "autorole_config.h"
#include "roles.h"

constexpr uint16_t kDirectRadioTransmitWindowMs = 50U;
constexpr uint16_t kDirectRadioPollIntervalMs = 5U;
constexpr uint16_t kDirectRadioCreditDenominatorQ8 = 255U;

struct DirectRadioScheduleState {
  uint16_t transmit_credit_q8;
};

struct DirectRadioPlan {
  uint16_t receive_window_ms;
  uint16_t transmit_window_ms;
  bool transmit_slot_selected;
  bool transmit_enabled;
};

// Converts one inference result into the ensuing physical radio window. The
// selected transmit slot is consumed even when no fresh message is available.
DirectRadioPlan direct_radio_plan_step(const RoleLatentAction& action,
                                       bool message_head_active,
                                       DirectRadioScheduleState& state);
