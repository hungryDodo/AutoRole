#include "runtime_stage_profile.h"

#if AUTOROLE_RUNTIME_STAGE_PROFILE
#include <string.h>

AutoRoleRuntimeStageCycles autorole_runtime_stage_cycle_state;

void autorole_reset_runtime_stage_cycles() {
  memset(&autorole_runtime_stage_cycle_state, 0,
         sizeof(autorole_runtime_stage_cycle_state));
}

AutoRoleRuntimeStageCycles autorole_runtime_stage_cycles() {
  return autorole_runtime_stage_cycle_state;
}
#endif
