/**
 * autorole_memory.c - PSRAM Memory Policy Implementation
 *
 * Phase 4.9 Layer 0: Memory allocation policies for hot/cold arenas.
 *
 * Policy:
 * - Hot arena: MALLOC_CAP_INTERNAL | MALLOC_CAP_DEFAULT (SRAM only)
 * - Cold/Input arenas: MALLOC_CAP_SPIRAM (PSRAM) with fallback to SRAM
 */

#include <string.h>
#include "autorole_memory.h"
#include "esp_log.h"
#include "esp_err.h"
#include "esp_heap_caps.h"

static const char* TAG = "autorole_mem";

/* Memory tracking */
static struct {
    bool psram_detected;
    size_t sram_used;
    size_t psram_used;
    uint32_t alloc_count;
    uint32_t free_count;
} s_mem_state = {0};

/* Statistics */
static memory_stats_t s_stats = {0};

esp_err_t autorole_memory_init(void) {
    s_mem_state.psram_detected = false;

#if CONFIG_SPIRAM
    /* Check if PSRAM is actually available */
    if (esp_heap_caps_get_free_size(MALLOC_CAP_SPIRAM) > 0) {
        s_mem_state.psram_detected = true;
        ESP_LOGI(TAG, "PSRAM detected and available");
    } else {
        ESP_LOGW(TAG, "PSRAM not available (size=0)");
    }
#else
    ESP_LOGW(TAG, "PSRAM support not enabled (CONFIG_SPIRAM=n)");
#endif

    ESP_LOGI(TAG, "autorole_memory_init: hot=SRAM cold=PSRAM/SRAM");
    return ESP_OK;
}

esp_err_t autorole_alloc_hot_arena(size_t size, void** out_ptr) {
    if (out_ptr == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    /* Hot arena: SRAM only */
    void* ptr = heap_caps_malloc(size, MALLOC_CAP_INTERNAL | MALLOC_CAP_DEFAULT);
    if (ptr == NULL) {
        ESP_LOGE(TAG, "hot_arena alloc failed: %u bytes", (unsigned)size);
        return ESP_ERR_NO_MEM;
    }

    s_mem_state.sram_used += size;
    s_mem_state.alloc_count++;
    s_stats.total_allocated += size;
    s_stats.current_used += size;
    s_stats.sram_used += size;
    s_stats.alloc_count++;

    *out_ptr = ptr;

    ESP_LOGD(TAG, "hot_arena alloc: %u bytes at %p (SRAM)", (unsigned)size, ptr);
    return ESP_OK;
}

esp_err_t autorole_alloc_cold_arena(size_t size, void** out_ptr) {
    if (out_ptr == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    void* ptr = NULL;

    /* Try PSRAM first if available */
    if (s_mem_state.psram_detected) {
        ptr = heap_caps_malloc(size, MALLOC_CAP_SPIRAM);
        if (ptr != NULL) {
            s_mem_state.psram_used += size;
            s_stats.psram_used += size;
            ESP_LOGD(TAG, "cold_arena alloc: %u bytes at %p (PSRAM)", (unsigned)size, ptr);
        }
    }

    /* Fallback to SRAM if PSRAM not available or allocation failed */
    if (ptr == NULL) {
        ptr = heap_caps_malloc(size, MALLOC_CAP_INTERNAL | MALLOC_CAP_DEFAULT);
        if (ptr != NULL) {
            s_mem_state.sram_used += size;
            s_stats.sram_used += size;
            ESP_LOGD(TAG, "cold_arena alloc: %u bytes at %p (SRAM fallback)", (unsigned)size, ptr);
        }
    }

    if (ptr == NULL) {
        ESP_LOGE(TAG, "cold_arena alloc failed: %u bytes", (unsigned)size);
        return ESP_ERR_NO_MEM;
    }

    s_mem_state.alloc_count++;
    s_stats.total_allocated += size;
    s_stats.current_used += size;
    s_stats.alloc_count++;

    *out_ptr = ptr;
    return ESP_OK;
}

esp_err_t autorole_alloc_input_buffer(size_t size, void** out_ptr) {
    if (out_ptr == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    void* ptr = NULL;

    /* Input buffer: prefer PSRAM if available */
    if (s_mem_state.psram_detected) {
        ptr = heap_caps_malloc(size, MALLOC_CAP_SPIRAM);
        if (ptr != NULL) {
            s_mem_state.psram_used += size;
            s_stats.psram_used += size;
            ESP_LOGD(TAG, "input_buffer alloc: %u bytes at %p (PSRAM)", (unsigned)size, ptr);
        }
    }

    /* Fallback to SRAM */
    if (ptr == NULL) {
        ptr = heap_caps_malloc(size, MALLOC_CAP_INTERNAL | MALLOC_CAP_DEFAULT);
        if (ptr != NULL) {
            s_mem_state.sram_used += size;
            s_stats.sram_used += size;
            ESP_LOGD(TAG, "input_buffer alloc: %u bytes at %p (SRAM)", (unsigned)size, ptr);
        }
    }

    if (ptr == NULL) {
        ESP_LOGE(TAG, "input_buffer alloc failed: %u bytes", (unsigned)size);
        return ESP_ERR_NO_MEM;
    }

    s_mem_state.alloc_count++;
    s_stats.total_allocated += size;
    s_stats.current_used += size;
    s_stats.alloc_count++;

    *out_ptr = ptr;
    return ESP_OK;
}

esp_err_t autorole_free_cold_arena(void* ptr) {
    if (ptr == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    /* Get size before freeing (platform dependent) */
    size_t freed = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    (void)freed; /* Might not be accurate - heap_caps_free doesn't return size */

    heap_caps_free(ptr);

    /* Estimate: assume average allocation was reasonable */
    s_stats.free_count++;
    s_mem_state.free_count++;

    ESP_LOGD(TAG, "free_cold_arena: %p", ptr);
    return ESP_OK;
}

void autorole_memory_get_stats(memory_stats_t* stats) {
    if (stats == NULL) {
        return;
    }

    memcpy(stats, &s_stats, sizeof(s_stats));
}

bool autorole_psram_available(void) {
    return s_mem_state.psram_detected;
}
