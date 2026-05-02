#ifndef SWARMSENSE_MEMORY_POLICY_H
#define SWARMSENSE_MEMORY_POLICY_H

#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/*============================================================================
 * Phase 4.3: Basic PSRAM Memory Policy
 *============================================================================*/

/**
 * Arena location for model weights and inference buffers.
 *
 * ARENA_INTERNAL: MALLOC_CAP_8BIT internal SRAM (~284KB available)
 * ARENA_PSRAM:    MALLOC_CAP_SPIRAM PSRAM (8MB at 80MHz, slower)
 * ARENA_AUTO:     Let implementation decide based on size and role
 */
typedef enum {
    ARENA_INTERNAL = 0,  /**< Internal SRAM — fast, limited capacity */
    ARENA_PSRAM = 1,     /**< PSRAM — larger, higher latency */
    ARENA_AUTO = 2       /**< Automatic placement based on role and size */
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

/*============================================================================
 * Phase 4.4-v3: AutoRole v3 Role-Aware Hot/Cold Split
 *============================================================================*/

/**
 * @brief AutoRole v3 role identifiers
 */
typedef enum {
    AUTOROLE_ROLE_INVALID = 0,
    AUTOROLE_ROLE_PERCEPTION_HAR = 1,     /**< Human Activity Recognition perception role */
    AUTOROLE_ROLE_PERCEPTION_CWRU = 2,    /**< CWRU bearing fault detection perception role */
    AUTOROLE_ROLE_PERCEPTION_FUSION = 3, /**< Multi-sensor fusion perception role */
    AUTOROLE_ROLE_PERCEPTION_MAX = 4,
    AUTOROLE_ROLE_ROUTER = 100,           /**< Routing role (always hot) */
    AUTOROLE_ROLE_HOT_EXPERT = 101,       /**< Hot expert model */
    AUTOROLE_ROLE_COLD_EXPERT = 102,      /**< Cold expert model */
} autorole_role_id_t;

/**
 * @brief Buffer type for role-aware allocation
 */
typedef enum {
    BUFFER_TYPE_TENSOR_ARENA = 0,      /**< Main tensor arena */
    BUFFER_TYPE_ROLE_HEAD_ACTIVE = 1, /**< Active role head weights (hot) */
    BUFFER_TYPE_ROLE_HEAD_INACTIVE = 2, /**< Inactive role head weights (cold) */
    BUFFER_TYPE_PROFILING = 3,          /**< Profiling data buffer (cold) */
    BUFFER_TYPE_FALLBACK = 4,           /**< Fallback buffer for OOM (cold) */
    BUFFER_TYPE_MAX = 5,
} buffer_type_t;

/**
 * @brief Role buffer configuration
 */
typedef struct {
    autorole_role_id_t role_id;
    size_t hot_size;   /**< SRAM (hot) requirement */
    size_t cold_size;  /**< PSRAM (cold) requirement */
    bool is_active;    /**< Currently active role */
} role_buffer_config_t;

/**
 * @brief Hot/cold assignment result
 */
typedef struct {
    arena_location_t tensor_arena_loc;
    arena_location_t role_head_loc;
    size_t tensor_arena_size;
    size_t hot_total;
    size_t cold_total;
    autorole_role_id_t active_role;
    autorole_role_id_t inactive_roles[4];
    uint8_t inactive_count;
} hot_cold_assignment_t;

/*============================================================================
 * Public API
 *============================================================================*/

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

/*============================================================================
 * Phase 4.4-v3: Role-Aware API
 *============================================================================*/

/**
 * @brief Get the SRAM buffer size requirement for a specific role
 * @param role_id Role to query
 * @return SRAM bytes needed for hot buffers, 0 if invalid role
 */
size_t mem_policy_get_role_buffer_size(autorole_role_id_t role_id);

/**
 * @brief Assign hot/cold buffers for a model with given arena size
 *
 * Determines which buffers go to SRAM (hot) vs PSRAM (cold) based on:
 * - Active role heads -> SRAM (latency-sensitive)
 * - Inactive role heads -> PSRAM (cold)
 * - Profiling data -> PSRAM (cold)
 * - Fallback buffers -> PSRAM (cold)
 *
 * @param model_id Model identifier
 * @param arena_size Requested tensor arena size
 * @param assignment Output assignment structure
 * @return ESP_OK on success, error code on failure
 */
esp_err_t mem_policy_assign_hot_cold(autorole_role_id_t model_id, size_t arena_size,
                                     hot_cold_assignment_t* assignment);

/**
 * @brief Get the role head location (SRAM or PSRAM)
 * @param role_id Role to query
 * @return Arena location where role head is stored
 */
arena_location_t mem_policy_get_role_head_location(autorole_role_id_t role_id);

/**
 * @brief Set role head location (for loading/unloading)
 * @param role_id Role to set
 * @param location New location (SRAM for active, PSRAM for inactive)
 * @return ESP_OK on success, error code on failure
 */
esp_err_t mem_policy_set_role_head_location(autorole_role_id_t role_id, arena_location_t location);

/**
 * @brief Check if a role head is currently in PSRAM (cold)
 * @param role_id Role to check
 * @return true if role head is in PSRAM
 */
bool mem_policy_is_role_head_cold(autorole_role_id_t role_id);

/**
 * @brief Get hot buffer total for active role
 * @return Total hot (SRAM) bytes in use
 */
size_t mem_policy_get_hot_total(void);

/**
 * @brief Get cold buffer total for inactive roles
 * @return Total cold (PSRAM) bytes in use
 */
size_t mem_policy_get_cold_total(void);

/**
 * @brief Get role buffer sizes (hot and cold) for all roles
 * @param configs Array to fill with role configurations
 * @param max_count Maximum number of configs to write
 * @return Number of roles configured
 */
uint8_t mem_policy_get_role_configs(role_buffer_config_t* configs, uint8_t max_count);

/**
 * @brief Reset all role head locations to default (cold/PSRAM)
 */
void mem_policy_reset_role_heads(void);

/**
 * @brief Set the active role (moves role head to hot/SRAM if supported)
 * @param role_id Role to make active
 * @return ESP_OK on success, ESP_ERR_NO_MEM if insufficient SRAM
 */
esp_err_t mem_policy_set_active_role(autorole_role_id_t role_id);

/**
 * @brief Get current active role
 * @return Active role ID or AUTOROLE_ROLE_INVALID if none
 */
autorole_role_id_t mem_policy_get_active_role(void);

/*============================================================================
 * Kconfig-driven defaults (Phase 4.3 compatibility)
 *============================================================================*/

/** Default PSRAM policy mode */
#define CONFIG_SWARMSENSE_PSRAM_POLICY_DEFAULT 1

/** Default arena size in bytes (32KB for small model) */
#define CONFIG_SWARMSENSE_DEFAULT_ARENA_SIZE 32768

/** Default hot buffer budget per role (8KB) */
#define CONFIG_SWARMSENSE_HOT_BUDGET_PER_ROLE 8192

/** Default cold buffer per role (16KB) */
#define CONFIG_SWARMSENSE_COLD_BUDGET_PER_ROLE 16384

/** Enable PSRAM policy by default */
#define CONFIG_SWARMSENSE_PSRAM_POLICY_ENABLED 1

#ifdef __cplusplus
}
#endif

#endif /* SWARMSENSE_MEMORY_POLICY_H */