#include "runtime_queue.h"

LatestQueuePut runtime_queue_put_latest(k_msgq* queue, const void* item) {
  if (k_msgq_put(queue, item, K_NO_WAIT) == 0) {
    return {false, false, false, true,
            static_cast<uint8_t>(k_msgq_num_used_get(queue))};
  }
  k_msgq_purge(queue);
  const bool second_failed = k_msgq_put(queue, item, K_NO_WAIT) != 0;
  return {true, true, second_failed, !second_failed,
          static_cast<uint8_t>(k_msgq_num_used_get(queue))};
}
