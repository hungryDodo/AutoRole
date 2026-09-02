#pragma once

#include "autorole_config.h"

#if AUTOROLE_RUNTIME_STAGE_PROFILE
#include <zephyr/kernel.h>
#include <zephyr/timing/timing.h>

enum class AutoRoleRuntimeStage : uint8_t {
  AGGREGATE_TOTAL,
  SETUP,
  FILL,
  DENSE0,
  DENSE2,
  REDUCE,
  FINALIZE,
};

timing_t autorole_stage_timer_start();
void autorole_record_stage_cycles(timing_t start, AutoRoleRuntimeStage stage);

#define AUTOROLE_STAGE_TIMER(name) \
  timing_t name = autorole_stage_timer_start()
#define AUTOROLE_STAGE_RESTART(name) name = autorole_stage_timer_start()
#define AUTOROLE_STAGE_RECORD(name, stage) \
  autorole_record_stage_cycles(name, AutoRoleRuntimeStage::stage)
#else
#define AUTOROLE_STAGE_TIMER(name)
#define AUTOROLE_STAGE_RESTART(name)
#define AUTOROLE_STAGE_RECORD(name, stage)
#endif
