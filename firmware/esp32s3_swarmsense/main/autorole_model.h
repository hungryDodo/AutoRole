/**
 * autorole_model.h - Flash-as-Model-Store Interface
 *
 * Phase 4.9 Layer 0: Firmware core interface for model loading and role switching.
 * Models are stored in Flash partitions (backbone_model, role_heads, role_registry).
 *
 * NOTE: This implementation is a SKELETON. Flash partition read is TODO.
 * Do NOT claim models are loaded from Flash until actual implementation is complete.
 */

#pragma once

#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Role enumeration for autorole system.
 * Each role corresponds to a specialized model head.
 */
typedef enum {
    AUTOROLE_ROLE_INIT = 0,       /**< Initial/transitioning role */
    AUTOROLE_ROLE_SENSOR = 1,     /**< Sensor gathering role */
    AUTOROLE_ROLE_EDGE = 2,       /**< Edge inference role */
    AUTOROLE_ROLE_AGGREGATOR = 3, /**< Aggregation role */
    AUTOROLE_ROLE_BACKBONE = 4,   /**< Backbone/gateway role */
    AUTOROLE_ROLE_FALLBACK = 5,   /**< Fallback/degraded role */
    AUTOROLE_ROLE_COUNT = 6       /**< Total number of roles */
} autorole_role_t;

/**
 * Initialize the autorole model system.
 * Must be called before any other autorole_model functions.
 *
 * @return ESP_OK on success, esp_err_t on failure
 */
esp_err_t autorole_model_init(void);

/**
 * Load the backbone model from Flash partition.
 *
 * @return ESP_OK on success, ESP_ERR_NOT_SUPPORTED if Flash read not implemented
 */
esp_err_t model_load_backbone(void);

/**
 * Switch the active role to the specified role.
 * Loads the corresponding role head from Flash.
 *
 * @param role The role to switch to
 * @return ESP_OK on success, ESP_ERR_NOT_SUPPORTED if Flash read not implemented
 */
esp_err_t model_switch_role(autorole_role_t role);

/**
 * Run inference using the current role's model.
 *
 * @param input_data Input tensor data (may be NULL for synthetic/sim mode)
 * @param input_len  Length of input data in bytes
 * @param output      Output buffer for inference results
 * @param output_size Size of output buffer
 * @return ESP_OK on success, ESP_ERR_INVALID_SIZE if output buffer too small
 */
esp_err_t model_infer(const void* input_data, size_t input_len,
                      void* output, size_t output_size);

/**
 * Get the current active role.
 *
 * @return The currently active autorole_role_t
 */
autorole_role_t model_get_current_role(void);

/**
 * Get the human-readable name for a role.
 *
 * @param role The role to get name for
 * @return Static string with role name (never NULL)
 */
const char* model_role_name(autorole_role_t role);

#ifdef __cplusplus
}
#endif
