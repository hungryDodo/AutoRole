#pragma once

#include <stdint.h>

enum class PowerMarker : uint8_t {
  TRIAL_GATE = 0,
  SENSING_ACTIVE = 1,
  INFERENCE_ACTIVE = 2,
  MESSAGE_ACTIVE = 3,
  MAILBOX_ACTIVE = 4,
  ROLE_SCHEDULE = 5,
  FAULT = 6,
  OPERATOR_BATCH = 7,
  // Compatibility names for retained captures and the four-pulse preamble.
  TRANSMIT_ACTIVE = MESSAGE_ACTIVE,
  RECEIVE_ACTIVE = MAILBOX_ACTIVE,
  FRAME_SYNC = OPERATOR_BATCH,
};

bool power_markers_init();
bool power_markers_enabled();
void power_marker_set(PowerMarker marker, bool active);
void power_marker_pulse(PowerMarker marker, uint32_t duration_us);
void power_marker_preamble();
