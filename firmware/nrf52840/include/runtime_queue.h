#pragma once

#include <zephyr/kernel.h>

#include <stdint.h>

struct LatestQueuePut {
  bool first_put_failed;
  bool purged;
  bool second_put_failed;
  bool enqueued;
  // Diagnostic only: a consumer may dequeue between the successful put and
  // this sample. Do not use it as an exact queue high-water measurement.
  uint8_t observed_occupancy;
};

// Preserve latest-value queue behavior while exposing each overflow step.
LatestQueuePut runtime_queue_put_latest(k_msgq* queue, const void* item);
