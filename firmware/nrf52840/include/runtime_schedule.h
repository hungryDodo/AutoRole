#pragma once

#include <stdint.h>

#include "roles.h"

// One transactional resource schedule. The generation changes only when a
// completed inference publishes a replacement (plus the initial publication).
struct RuntimeSchedule {
  Role role;
  RoleLatentAction action;
  RoleBehavior behavior;
  uint32_t generation;
};

RuntimeSchedule runtime_schedule_read();
RuntimeSchedule runtime_schedule_publish(
    Role role, const RoleLatentAction& action);
