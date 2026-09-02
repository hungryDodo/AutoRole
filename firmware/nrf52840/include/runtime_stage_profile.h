#pragma once

#include "autorole_config.h"
#include <stdint.h>

#if AUTOROLE_RUNTIME_STAGE_PROFILE
#include <cmsis_core.h>

struct AutoRoleRuntimeStageCycles {
  uint32_t aggregate_total_cycles;
  uint32_t setup_cycles;
  uint32_t fill_cycles;
  uint32_t dense0_cycles;
  uint32_t dense2_cycles;
  uint32_t reduce_cycles;
  uint32_t finalize_cycles;
};

extern AutoRoleRuntimeStageCycles autorole_runtime_stage_cycle_state;
void autorole_reset_runtime_stage_cycles();
AutoRoleRuntimeStageCycles autorole_runtime_stage_cycles();

#define AUTOROLE_STAGE_TIMER(name) uint32_t name = DWT->CYCCNT
#define AUTOROLE_STAGE_RESTART(name) name = DWT->CYCCNT
#define AUTOROLE_STAGE_RECORD(name, field)             \
  do {                                                 \
    const uint32_t autorole_stage_end = DWT->CYCCNT;            \
    autorole_runtime_stage_cycle_state.field +=        \
        autorole_stage_end - name;                     \
  } while (false)
#else
#define AUTOROLE_STAGE_TIMER(name)
#define AUTOROLE_STAGE_RESTART(name)
#define AUTOROLE_STAGE_RECORD(name, stage)
#endif
