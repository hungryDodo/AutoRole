/**
 * @file autorole_model_store.h
 * @brief C API for Flash-as-Model-Store on ESP32
 *
 * Provides C interface to model storage hierarchy:
 * - Factory: firmware (3MB profiler / 2MB release)
 * - backbone_model: 1MB FAT partition — shared backbone weights
 * - role_heads: 1MB FAT partition — all perception role heads
 * - role_registry: 64KB NVS — role assignment persistence
 * - spare: remainder
 *
 * Storage Hierarchy:
 * 1. Flash (persistent): backbone + all role heads survive power cycle
 * 2. PSRAM (cold): fallback buffers, profiling data, cold inference buffers
 * 3. SRAM (hot): tensor arena for active inference, hot model weights
 */

#ifndef AUTOROLE_MODEL_STORE_H
#define AUTOROLE_MODEL_STORE_H

#include <stdint.h>
#include <stddef.h>

#ifndef ssize_t
typedef int ssize_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Model type enumeration
 */
typedef enum {
    MODEL_TYPE_BACKBONE = 0,
    MODEL_TYPE_ROLE_HEAD = 1,
} model_type_t;

/**
 * @brief Model information structure
 */
typedef struct {
    char name[64];
    model_type_t type;
    uint32_t flash_offset;
    size_t size;
    char checksum[65];  // SHA-256 hex string
    uint32_t last_modified;
    char role_id[32];   // Only for role heads
    uint32_t num_params;
    uint32_t memory_footprint;
} model_info_t;

/**
 * @brief Initialize the model store
 * @return 0 on success, -1 on error
 */
int model_store_init(void);

/**
 * @brief List all models in storage
 * @param models Array to store model info
 * @param max_models Maximum number of models to return
 * @return Number of models returned, -1 on error
 */
int model_store_list(model_info_t *models, size_t max_models);

/**
 * @brief Read a model from storage
 * @param name Model name
 * @param offset Offset within model to read from
 * @param buffer Buffer to store read data
 * @param size Number of bytes to read
 * @return Number of bytes read, -1 on error
 */
ssize_t model_store_read(const char *name, uint32_t offset, uint8_t *buffer, size_t size);

/**
 * @brief Get the size of a model
 * @param name Model name
 * @return Model size in bytes, -1 if not found
 */
ssize_t model_store_get_size(const char *name);

/**
 * @brief Get model information
 * @param name Model name
 * @param info Pointer to store model info
 * @return 0 on success, -1 on error
 */
int model_store_get_info(const char *name, model_info_t *info);

/**
 * @brief Validate model checksum
 * @param name Model name
 * @return 1 if valid, 0 if invalid, -1 on error
 */
int model_store_validate(const char *name);

/**
 * @brief Get partition information
 * @param partition_name Partition name (e.g., "backbone_model", "role_heads")
 * @return Partition size in bytes, 0 if not found
 */
size_t model_store_get_partition_size(const char *partition_name);

#ifdef __cplusplus
}
#endif

#endif /* AUTOROLE_MODEL_STORE_H */
