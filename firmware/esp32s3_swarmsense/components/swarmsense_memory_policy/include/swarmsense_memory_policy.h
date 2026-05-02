#ifndef SWARMSENSE_MEMORY_POLICY_H
#define SWARMSENSE_MEMORY_POLICY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Arena location for model weights and inference buffers.
 *
 * ARENA_INTERNAL: MALLOC_CAP_8BIT internal SRAM (~284KB available)
 * ARENA_PSRAM:    MALLOC_CAP_SPIRAM PSRAM (8MB at 80MHz, slower)
 * ARENA_AUTO:     Let implementation decide based on size and role
 */
typedef enum {
    ARENA_INTERNAL,  /**< Internal SRAM — fast, limited capacity */
    ARENA_PSRAM,     /**< PSRAM — larger, higher latency */
    ARENA_AUTO       /**< Automatic placement based on role and size */
} arena_location_t;

/**
 * Memory policy configuration.
 * Set by swarmsense_memory_policy_init(); controls global allocation behavior.
 */
typedef struct {
    bool psram_enabled;                    /**< PSRAM support available/enabled */
    arena_location_t model_arena_location; /**< Where to place inference arena */
    arena_location_t cold_expert_location; /**< Where to place cold expert weights */
} memory_policy_config_t;

/**
 * Snapshot of current memory usage and arena placement.
 */
typedef struct {
    uint32_t total_bytes;          /**< Total managed allocation bytes */
    uint32_t internal_free;        /**< Free internal SRAM bytes */
    uint32_t psram_free;           /**< Free PSRAM bytes (0 if disabled) */
    uint32_t model_arena_bytes;    /**< Current model arena size */
    uint32_t cold_expert_bytes;    /**< Current cold expert buffer size */
    arena_location_t current_arena_location; /**< Active arena for model */
} memory_report_t;

/**
 * Initialize the memory policy subsystem.
 *
 * @param config  Policy configuration. If NULL, defaults are used (internal only).
 * @return ESP_OK on success, error code on failure.
 */
esp_err_t swarmsense_memory_policy_init(const memory_policy_config_t* config);

/**
 * Allocate memory for hot data (frequently accessed, latency-sensitive).
 * Always uses internal SRAM when available.
 *
 * @param size  Requested size in bytes.
 * @param caps  ESP heap capabilities mask (e.g., MALLOC_CAP_8BIT).
 * @return Pointer to allocated memory, or NULL if allocation fails.
 */
void* swarmsense_alloc_hot(size_t size, uint32_t caps);

/**
 * Allocate memory for cold data (large, latency-tolerant).
 * Uses PSRAM when enabled and size exceeds internal threshold.
 *
 * @param size  Requested size in bytes.
 * @param caps  ESP heap capabilities mask (e.g., MALLOC_CAP_SPIRAM).
 * @return Pointer to allocated memory, or NULL if allocation fails.
 */
void* swarmsense_alloc_cold(size_t size, uint32_t caps);

/**
 * Fill the memory_report_t structure with current allocation stats.
 *
 * @param report  Output structure to fill.
 * @return ESP_OK on success, ESP_FAIL if report is NULL.
 */
esp_err_t swarmsense_get_memory_report(memory_report_t* report);

/**
 * Select arena location for a given model ID and AutoRole role.
 *
 * @param model_id  Model identifier string (e.g., "dscnn_v2_fp32").
 * @param role      Role string ("hot_expert", "cold_expert", "router").
 * @return ESP_OK if arena selected successfully.
 */
esp_err_t swarmsense_select_arena_location(const char* model_id, const char* role);

#ifdef __cplusplus
}
#endif

#endif /* SWARMSENSE_MEMORY_POLICY_H */