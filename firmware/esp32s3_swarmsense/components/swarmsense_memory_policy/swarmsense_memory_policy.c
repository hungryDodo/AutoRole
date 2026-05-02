/**
 * @file swarmsense_memory_policy.c
 * @brief Memory policy for AutoRole ESP32-S3 firmware.
 *
 * Handles PSRAM vs internal SRAM allocation decisions for:
 * - Model inference arenas (hot vs cold placement)
 * - Expert model weights (hot/cold expert hot/cold partitioning)
 * - Input windows, buffers, and debug/profiling memory
 * - AutoRole v3 role-aware hot/cold split for perception roles
 *
 * Design principles:
 * - Hot data (router metadata, ESP-NOW buffers, active inference working memory,
 *   active role heads) always优先 internal SRAM for latency.
 * - Cold data (large model weights, input windows, arena fallback,
 *   inactive role heads, profiling data) uses PSRAM when enabled.
 * - PSRAM unavailable → graceful fallback to internal or NULL.
 * - AutoRole v3 role selection determines memory layout.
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

/* Phase 4.4-v3: Role-aware state */
static autorole_role_id_t g_active_role = AUTOROLE_ROLE_INVALID;
static arena_location_t g_role_head_location[AUTOROLE_ROLE_PERCEPTION_MAX] = {
    ARENA_PSRAM,  /* PERCEPTION_HAR */
    ARENA_PSRAM,  /* PERCEPTION_CWRU */
    ARENA_PSRAM,  /* PERCEPTION_FUSION */
};

static size_t g_hot_total = 0;
static size_t g_cold_total = 0;

/* Default role buffer sizes (can be overridden by Kconfig) */
#ifdef CONFIG_SWARMSENSE_HOT_BUDGET_PER_ROLE
#define DEFAULT_HOT_BUDGET_PER_ROLE CONFIG_SWARMSENSE_HOT_BUDGET_PER_ROLE
#else
#define DEFAULT_HOT_BUDGET_PER_ROLE 8192
#endif

#ifdef CONFIG_SWARMSENSE_COLD_BUDGET_PER_ROLE
#define DEFAULT_COLD_BUDGET_PER_ROLE CONFIG_SWARMSENSE_COLD_BUDGET_PER_ROLE
#else
#define DEFAULT_COLD_BUDGET_PER_ROLE 16384
#endif

/*---------------------------------------------------------------------------*/
/* Phase 4.3: Public API                                                     */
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

    /* Phase 4.4-v3: Reset role heads to cold by default */
    mem_policy_reset_role_heads();
    g_active_role = AUTOROLE_ROLE_INVALID;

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

/*---------------------------------------------------------------------------*/
/* Phase 4.4-v3: Role-Aware API Implementation                               */
/*---------------------------------------------------------------------------*/

/* Role buffer size table: hot (SRAM) sizes indexed by role_id */
static const size_t g_role_hot_size[AUTOROLE_ROLE_PERCEPTION_MAX] = {
    DEFAULT_HOT_BUDGET_PER_ROLE,   /* PERCEPTION_HAR */
    DEFAULT_HOT_BUDGET_PER_ROLE,   /* PERCEPTION_CWRU */
    DEFAULT_HOT_BUDGET_PER_ROLE,   /* PERCEPTION_FUSION */
};

/* Role buffer size table: cold (PSRAM) sizes indexed by role_id */
static const size_t g_role_cold_size[AUTOROLE_ROLE_PERCEPTION_MAX] = {
    DEFAULT_COLD_BUDGET_PER_ROLE,   /* PERCEPTION_HAR */
    DEFAULT_COLD_BUDGET_PER_ROLE,   /* PERCEPTION_CWRU */
    DEFAULT_COLD_BUDGET_PER_ROLE,   /* PERCEPTION_FUSION */
};

size_t mem_policy_get_role_buffer_size(autorole_role_id_t role_id)
{
    if (role_id <= AUTOROLE_ROLE_INVALID || role_id >= AUTOROLE_ROLE_PERCEPTION_MAX) {
        return 0;
    }
    return g_role_hot_size[role_id - 1];
}

esp_err_t mem_policy_assign_hot_cold(autorole_role_id_t model_id, size_t arena_size,
                                      hot_cold_assignment_t* assignment)
{
    if (assignment == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    if (model_id <= AUTOROLE_ROLE_INVALID || model_id >= AUTOROLE_ROLE_PERCEPTION_MAX) {
        return ESP_ERR_INVALID_ARG;
    }

    memset(assignment, 0, sizeof(hot_cold_assignment_t));

    /* Determine tensor arena location */
    if (g_config.psram_enabled && g_psram_available) {
        /* Use PSRAM for large arena if enabled */
        assignment->tensor_arena_loc = ARENA_PSRAM;
        assignment->tensor_arena_size = arena_size;
    } else {
        assignment->tensor_arena_loc = ARENA_INTERNAL;
        assignment->tensor_arena_size = arena_size;
    }

    /* Active role head goes to SRAM (hot) */
    assignment->active_role = model_id;
    assignment->role_head_loc = ARENA_INTERNAL;

    /* Inactive roles go to PSRAM (cold) */
    assignment->inactive_count = 0;
    for (int i = 1; i < AUTOROLE_ROLE_PERCEPTION_MAX; i++) {
        if (i != model_id) {
            assignment->inactive_roles[assignment->inactive_count++] = (autorole_role_id_t)i;
            g_role_head_location[i - 1] = ARENA_PSRAM;
        }
    }

    /* Calculate totals */
    assignment->hot_total = arena_size + g_role_hot_size[model_id - 1];
    assignment->cold_total = 0;
    for (int i = 1; i < AUTOROLE_ROLE_PERCEPTION_MAX; i++) {
        if (i != model_id) {
            assignment->cold_total += g_role_cold_size[i - 1];
        }
    }

    g_hot_total = assignment->hot_total;
    g_cold_total = assignment->cold_total;
    g_active_role = model_id;
    g_role_head_location[model_id - 1] = ARENA_INTERNAL;

    ESP_LOGI(TAG, "Hot/cold assignment: arena=%s(%zu), hot_total=%zu, cold_total=%zu",
             assignment->tensor_arena_loc == ARENA_PSRAM ? "PSRAM" : "SRAM",
             arena_size, assignment->hot_total, assignment->cold_total);

    return ESP_OK;
}

arena_location_t mem_policy_get_role_head_location(autorole_role_id_t role_id)
{
    if (role_id <= AUTOROLE_ROLE_INVALID || role_id >= AUTOROLE_ROLE_PERCEPTION_MAX) {
        return ARENA_INTERNAL;  /* Default to SRAM for invalid */
    }
    return g_role_head_location[role_id - 1];
}

esp_err_t mem_policy_set_role_head_location(autorole_role_id_t role_id, arena_location_t location)
{
    if (role_id <= AUTOROLE_ROLE_INVALID || role_id >= AUTOROLE_ROLE_PERCEPTION_MAX) {
        return ESP_ERR_INVALID_ARG;
    }

    g_role_head_location[role_id - 1] = location;
    ESP_LOGD(TAG, "Role head %d location set to %s", role_id,
             location == ARENA_PSRAM ? "PSRAM" : "SRAM");

    return ESP_OK;
}

bool mem_policy_is_role_head_cold(autorole_role_id_t role_id)
{
    return mem_policy_get_role_head_location(role_id) == ARENA_PSRAM;
}

size_t mem_policy_get_hot_total(void)
{
    return g_hot_total;
}

size_t mem_policy_get_cold_total(void)
{
    return g_cold_total;
}

uint8_t mem_policy_get_role_configs(role_buffer_config_t* configs, uint8_t max_count)
{
    if (configs == NULL || max_count == 0) {
        return 0;
    }

    uint8_t count = 0;
    for (int i = 1; i < AUTOROLE_ROLE_PERCEPTION_MAX && count < max_count; i++) {
        configs[count].role_id = (autorole_role_id_t)i;
        configs[count].hot_size = g_role_hot_size[i - 1];
        configs[count].cold_size = g_role_cold_size[i - 1];
        configs[count].is_active = (g_active_role == (autorole_role_id_t)i);
        count++;
    }

    return count;
}

void mem_policy_reset_role_heads(void)
{
    for (int i = 0; i < AUTOROLE_ROLE_PERCEPTION_MAX - 1; i++) {
        g_role_head_location[i] = ARENA_PSRAM;  /* Default to cold */
    }
    g_hot_total = 0;
    g_cold_total = 0;

    ESP_LOGD(TAG, "All role heads reset to cold (PSRAM)");
}

esp_err_t mem_policy_set_active_role(autorole_role_id_t role_id)
{
    if (role_id <= AUTOROLE_ROLE_INVALID || role_id >= AUTOROLE_ROLE_PERCEPTION_MAX) {
        return ESP_ERR_INVALID_ARG;
    }

    /* Check if we have enough SRAM for the hot buffer */
    size_t role_hot = g_role_hot_size[role_id - 1];
    uint32_t internal_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

    if (role_hot > internal_free) {
        ESP_LOGW(TAG, "Insufficient SRAM for role %d: need %zu, have %u",
                 role_id, role_hot, internal_free);
        return ESP_ERR_NO_MEM;
    }

    /* Move previous active role to cold if any */
    if (g_active_role != AUTOROLE_ROLE_INVALID && g_active_role != role_id) {
        g_role_head_location[g_active_role - 1] = ARENA_PSRAM;
    }

    /* Set new active role to hot */
    g_active_role = role_id;
    g_role_head_location[role_id - 1] = ARENA_INTERNAL;

    ESP_LOGI(TAG, "Active role set to %d (hot/SRAM)", role_id);

    return ESP_OK;
}

autorole_role_id_t mem_policy_get_active_role(void)
{
    return g_active_role;
}