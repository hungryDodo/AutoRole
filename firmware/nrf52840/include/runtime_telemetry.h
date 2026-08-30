#pragma once

#include <zephyr/kernel.h>

#include <stddef.h>
#include <stdint.h>

void runtime_print_memory_telemetry(
    int node_id, k_mutex* mutex, const k_tid_t* threads,
    const uint32_t* stack_sizes, size_t thread_count);
