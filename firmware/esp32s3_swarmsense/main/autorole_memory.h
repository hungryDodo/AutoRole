/**
 * autorole_memory.h - PSRAM Memory Policy
 *
 * Phase 4.9 Layer 0: Memory allocation policies for hot/cold arenas.
 * - Hot arena: prioritizes internal SRAM for active inference
 * - Cold arena: PSRAM for large buffers, inputs, and profiling data
 */

#pragma once

#include <stdint.h>
#include "esp_err.h"
#include "esp_heap_caps.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Memory arena types for autorole system.
 */
typedef enum {
    ARENA_HOT = 0,    /**< Hot arena - SRAM prioritized */
    ARENA_COLD = 1,   /**< Cold arena - PSRAM allowed */
    ARENA_INPUT = 2,  /**< Input buffer - PSRAM allowed */
    ARENA_COUNT = 3
} memory_arena_t;

/**
 * Memory allocation statistics.
 */
typedef struct {
    size_t total_allocated;
    size_t total_freed;
    size_t current_used;
    size_t sram_used;
    size_t psram_used;
    uint32_t alloc_count;
    uint32_t free_count;
} memory_stats_t;

/**
 * Initialize the autorole memory system.
 * Detects PSRAM availability and configures allocation policies.
 *
 * @return ESP_OK on success
 */
esp_err_t autorole_memory_init(void);

/**
 * Allocate from the hot arena (SRAM prioritized).
 * Used for active inference state and frequently accessed data.
 *
 * @param size      Size in bytes to allocate
 * @param out_ptr   Output: pointer to allocated memory
 * @return ESP_OK on success, ESP_ERR_NO_MEM if allocation fails
 */
esp_err_t autorole_alloc_hot_arena(size_t size, void** out_ptr);

/**
 * Allocate from the cold arena (PSRAM allowed).
 * Used for weights, intermediate buffers, and less frequently accessed data.
 *
 * @param size      Size in bytes to allocate
 * @param out_ptr   Output: pointer to allocated memory
 * @return ESP_OK on success, ESP_ERR_NO_MEM if allocation fails
 */
esp_err_t autorole_alloc_cold_arena(size_t size, void** out_ptr);

/**
 * Allocate an input buffer for inference.
 * Uses PSRAM if available, falls back to SRAM.
 *
 * @param size      Size in bytes to allocate
 * @param out_ptr   Output: pointer to allocated memory
 * @return ESP_OK on success, ESP_ERR_NO_MEM if allocation fails
 */
esp_err_t autorole_alloc_input_buffer(size_t size, void** out_ptr);

/**
 * Free memory allocated in the cold/input arenas.
 * Note: Hot arena memory should use autorole_free_hot_arena().
 *
 * @param ptr   Pointer to memory to free
 * @return ESP_OK on success, ESP_ERR_INVALID_ARG if pointer invalid
 */
esp_err_t autorole_free_cold_arena(void* ptr);

/**
 * Get memory allocation statistics.
 *
 * @param stats  Output: memory statistics
 */
void autorole_memory_get_stats(memory_stats_t* stats);

/**
 * Check if PSRAM is available on this platform.
 *
 * @return true if PSRAM available, false otherwise
 */
bool autorole_psram_available(void);

#ifdef __cplusplus
}
#endif
