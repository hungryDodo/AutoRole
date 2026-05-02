/**
 * @file swarmsense_memory_policy.c
 * @brief Memory policy for AutoRole ESP32-S3 firmware.
 *
 * Handles PSRAM vs internal SRAM allocation decisions for:
 * - Model inference arenas (hot vs cold placement)
 * - Expert model weights (hot/cold expert hot/cold partitioning)
 * - Input windows, buffers, and debug/profiling memory
 *
 * Design principles:
 * - Hot data (router metadata, ESP-NOW buffers, active inference working memory)
 *   always优先 internal SRAM for latency.
 * - Cold data (large model weights, input windows, arena fallback) uses PSRAM
 *   when enabled to free internal SRAM for hot path.
 * - PSRAM unavailable → graceful fallback to internal or NULL.
 * - AutoRole role selection (hot/cold expert) determines memory layout.
 */

#include "swarmsense_memory_policy.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "sdkconfig.h"
#include <string.h>

static const char* TAG = "memory_policy";

/* Threshold (bytes): above this, cold allocations go to PSRAM when enabled. */
#define COLD_ALLOC_PSRAM_THRESHOLD (64 * 1024)  /* 64 KB */

/*---------------------------------------------------------------------------*/
/* Internal state                                                            */
/*---------------------------------------------------------------------------*/

static memory_policy_config_t g_config = {
    .psram_enabled     = false,
    .model_arena_location  = ARENA_INTERNAL,
    .cold_expert_location  = ARENA_INTERNAL,
};

static bool g_psram_available = false;

/*---------------------------------------------------------------------------*/
/* Public API                                                                */
/*---------------------------------------------------------------------------*/

esp_err_t swarmsense_memory_policy_init(const memory_policy_config_t* config)
{
    if (config != NULL) {
        g_config = *config;
    }

#ifdef CONFIG_AUTOROE_PSRAM_ENABLE
    g_config.psram_enabled = true;
#endif

    /* Probe PSRAM availability at init time */
    uint32_t free_psram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    g_psram_available = (free_psram > 0);

    if (!g_psram_available && g_config.psram_enabled) {
        ESP_LOGW(TAG, "PSRAM enabled in config but not available on hardware");
        g_config.psram_enabled = false;
    }

    ESP_LOGI(TAG, "Memory policy init: psram_enabled=%d, model_arena=%s, cold_expert=%s",
             g_config.psram_enabled,
             g_config.model_arena_location == ARENA_PSRAM ? "PSRAM" : "internal",
             g_config.cold_expert_location == ARENA_PSRAM ? "PSRAM" : "internal");

    return ESP_OK;
}

void* swarmsense_alloc_hot(size_t size, uint32_t caps)
{
    /* Hot allocations always go to internal SRAM first.
     * caps may be MALLOC_CAP_8BIT or MALLOC_CAP_DEFAULT. */
    void* ptr = heap_caps_malloc(size, MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);
    if (ptr == NULL) {
        /* Fallback: try plain 8BIT without INTERNAL flag */
        ptr = heap_caps_malloc(size, MALLOC_CAP_8BIT);
    }

    if (ptr == NULL) {
        ESP_LOGE(TAG, "Hot allocation failed: %zu bytes", size);
    }

    return ptr;
}

void* swarmsense_alloc_cold(size_t size, uint32_t caps)
{
    if (g_config.psram_enabled && g_psram_available) {
        /* For cold data, prefer PSRAM when enabled and available.
         * Use MALLOC_CAP_SPIRAM to force PSRAM allocation. */
        void* ptr = heap_caps_malloc(size, MALLOC_CAP_SPIRAM);
        if (ptr != NULL) {
            return ptr;
        }
        /* Fall through to internal fallback if PSRAM alloc fails */
        ESP_LOGW(TAG, "PSRAM cold allocation failed (%zu bytes), trying internal", size);
    }

    /* Fallback to internal SRAM */
    void* ptr = heap_caps_malloc(size, MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);
    if (ptr == NULL) {
        ptr = heap_caps_malloc(size, MALLOC_CAP_8BIT);
    }

    if (ptr == NULL) {
        ESP_LOGE(TAG, "Cold allocation failed: %zu bytes", size);
    }

    return ptr;
}

esp_err_t swarmsense_get_memory_report(memory_report_t* report)
{
    if (report == NULL) {
        return ESP_FAIL;
    }

    memset(report, 0, sizeof(memory_report_t));

    uint32_t internal_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    uint32_t psram_free = g_psram_available
                              ? heap_caps_get_free_size(MALLOC_CAP_SPIRAM)
                              : 0;

    report->total_bytes            = internal_free + psram_free;
    report->internal_free         = internal_free;
    report->psram_free            = psram_free;
    report->model_arena_bytes     = 0;  /* Updated by arena allocator */
    report->cold_expert_bytes     = 0;  /* Updated by expert loader */
    report->current_arena_location = g_config.model_arena_location;

    return ESP_OK;
}

esp_err_t swarmsense_select_arena_location(const char* model_id, const char* role)
{
    if (model_id == NULL || role == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    /* Role-based default placement:
     * - hot_expert: always internal (latency-sensitive inference path)
     * - cold_expert: PSRAM if enabled (model weights don't need low latency)
     * - router: internal (lightweight, metadata-driven)
     * - fallback: internal
     */
    if (strcmp(role, "hot_expert") == 0) {
        g_config.model_arena_location = ARENA_INTERNAL;
    } else if (strcmp(role, "cold_expert") == 0) {
        if (g_config.psram_enabled && g_psram_available) {
            g_config.model_arena_location = ARENA_PSRAM;
        } else {
            g_config.model_arena_location = ARENA_INTERNAL;
        }
    } else if (strcmp(role, "router") == 0) {
        g_config.model_arena_location = ARENA_INTERNAL;
    } else {
        /* Unknown role — use AUTO / current default */
        g_config.model_arena_location = ARENA_AUTO;
    }

    ESP_LOGI(TAG, "Arena for model='%s' role='%s' → %s",
             model_id, role,
             g_config.model_arena_location == ARENA_PSRAM ? "PSRAM" : "internal");

    return ESP_OK;
}