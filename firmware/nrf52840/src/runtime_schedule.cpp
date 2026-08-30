#include "runtime_schedule.h"

#include <zephyr/kernel.h>

namespace {

K_MUTEX_DEFINE(schedule_mutex);

RuntimeSchedule schedule = {
    Role::SENTINEL,
    {},
    {},
    0U,
};

}  // namespace

RuntimeSchedule runtime_schedule_read() {
  RuntimeSchedule local;
  k_mutex_lock(&schedule_mutex, K_FOREVER);
  local = schedule;
  k_mutex_unlock(&schedule_mutex);
  return local;
}

RuntimeSchedule runtime_schedule_publish(
    Role role, const RoleLatentAction& action) {
  k_mutex_lock(&schedule_mutex, K_FOREVER);
  uint32_t generation = schedule.generation + 1U;
  if (generation == 0U) generation = 1U;
  schedule = {role, action, role_behavior(action), generation};
  const RuntimeSchedule published = schedule;
  k_mutex_unlock(&schedule_mutex);
  return published;
}
