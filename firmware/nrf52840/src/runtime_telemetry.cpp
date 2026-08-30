#include "runtime_telemetry.h"

#include <zephyr/sys/printk.h>

void runtime_print_memory_telemetry(
    int node_id, k_mutex* mutex, const k_tid_t* threads,
    const uint32_t* stack_sizes, size_t thread_count) {
  if (mutex == nullptr || threads == nullptr || stack_sizes == nullptr ||
      thread_count != 5U) {
    return;
  }
  size_t free[5] = {};
  for (size_t index = 0; index < thread_count; ++index) {
    (void)k_thread_stack_space_get(threads[index], &free[index]);
  }
  k_mutex_lock(mutex, K_FOREVER);
  printk("AR1 MEM node=%d stack_free=%u,%u,%u,%u,%u stack_size=%u,%u,%u,%u,%u\n",
         node_id, static_cast<unsigned int>(free[0]),
         static_cast<unsigned int>(free[1]), static_cast<unsigned int>(free[2]),
         static_cast<unsigned int>(free[3]), static_cast<unsigned int>(free[4]),
         stack_sizes[0], stack_sizes[1], stack_sizes[2], stack_sizes[3],
         stack_sizes[4]);
  k_mutex_unlock(mutex);
}
