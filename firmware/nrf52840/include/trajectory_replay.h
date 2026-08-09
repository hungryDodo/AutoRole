#pragma once

#include <stdint.h>

struct TrajectoryReplayResult {
  uint32_t actual_output_crc32;
  uint16_t failed_step;
  uint8_t exact;
};

TrajectoryReplayResult autorole_replay_continuous_trajectory();
