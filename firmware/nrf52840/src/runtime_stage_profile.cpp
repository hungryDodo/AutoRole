#include "runtime_stage_profile.h"

#if AUTOROLE_RUNTIME_STAGE_PROFILE
#include "int8_nn.h"
#include <string.h>

namespace {
AutoRoleRuntimeStageCycles runtime_stage_cycles;
}  // namespace

timing_t autorole_stage_timer_start() {
  return timing_counter_get();
}

void autorole_record_stage_cycles(timing_t start, AutoRoleRuntimeStage stage) {
  timing_t end = timing_counter_get();
  const uint32_t elapsed =
      static_cast<uint32_t>(timing_cycles_get(&start, &end));
  switch (stage) {
    case AutoRoleRuntimeStage::AGGREGATE_TOTAL:
      runtime_stage_cycles.aggregate_total_cycles += elapsed;
      break;
    case AutoRoleRuntimeStage::SETUP:
      runtime_stage_cycles.setup_cycles += elapsed;
      break;
    case AutoRoleRuntimeStage::FILL:
      runtime_stage_cycles.fill_cycles += elapsed;
      break;
    case AutoRoleRuntimeStage::DENSE0:
      runtime_stage_cycles.dense0_cycles += elapsed;
      break;
    case AutoRoleRuntimeStage::DENSE2:
      runtime_stage_cycles.dense2_cycles += elapsed;
      break;
    case AutoRoleRuntimeStage::REDUCE:
      runtime_stage_cycles.reduce_cycles += elapsed;
      break;
    case AutoRoleRuntimeStage::FINALIZE:
      runtime_stage_cycles.finalize_cycles += elapsed;
      break;
  }
}

void autorole_reset_runtime_stage_cycles() {
  memset(&runtime_stage_cycles, 0, sizeof(runtime_stage_cycles));
}

AutoRoleRuntimeStageCycles autorole_runtime_stage_cycles() {
  return runtime_stage_cycles;
}
#endif
