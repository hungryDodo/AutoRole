/**
 * autorole_model.c - Flash-as-Model-Store Interface Implementation
 *
 * Phase 4.9 Layer 0: Firmware core interface for model loading and role switching.
 *
 * SKELETON IMPLEMENTATION - Flash partition read is TODO.
 */

#include <string.h>
#include "autorole_model.h"
#include "esp_log.h"
#include "esp_err.h"

static const char* TAG = "autorole_model";

/* Current active role - defaults to SENSOR on init */
static autorole_role_t s_current_role = AUTOROLE_ROLE_SENSOR;

/* Role name strings */
static const char* s_role_names[] = {
    "INIT",
    "SENSOR",
    "EDGE",
    "AGGREGATOR",
    "BACKBONE",
    "FALLBACK"
};

esp_err_t autorole_model_init(void) {
    ESP_LOGI(TAG, "autorole_model_init: SKELETON - Flash read not implemented");
    s_current_role = AUTOROLE_ROLE_SENSOR;
    return ESP_OK;
}

esp_err_t model_load_backbone(void) {
    /* TODO: Read backbone_model partition and deserialize weights */
    ESP_LOGW(TAG, "model_load_backbone: TODO - Flash partition read not implemented");
    return ESP_ERR_NOT_SUPPORTED;
}

esp_err_t model_switch_role(autorole_role_t role) {
    if (role >= AUTOROLE_ROLE_COUNT) {
        return ESP_ERR_INVALID_ARG;
    }

    /* TODO: Read role_heads partition for specified role */
    ESP_LOGW(TAG, "model_switch_role(%s): TODO - Flash partition read not implemented",
             model_role_name(role));

    s_current_role = role;
    return ESP_OK;
}

esp_err_t model_infer(const void* input_data, size_t input_len,
                      void* output, size_t output_size) {
    /* TODO: Actually run inference through the loaded model */
    (void)input_data;
    (void)input_len;

    if (output == NULL || output_size < sizeof(float) * 6) {
        return ESP_ERR_INVALID_SIZE;
    }

    /* Placeholder: zero output */
    memset(output, 0, output_size);
    return ESP_OK;
}

autorole_role_t model_get_current_role(void) {
    return s_current_role;
}

const char* model_role_name(autorole_role_t role) {
    if (role >= AUTOROLE_ROLE_COUNT) {
        return "UNKNOWN";
    }
    return s_role_names[role];
}
