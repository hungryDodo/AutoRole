/**
 * @file autorole_model_store.c
 * @brief Implementation of Flash-as-Model-Store C API
 *
 * This is a stub implementation using mock FATFS vfs for testing.
 * In production, this would use ESP-IDF's FATFS and NVS APIs.
 */

#include "autorole_model_store.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

// Suppress strncpy truncation warnings in mock data init (buffers are zero-filled)
#pragma GCC diagnostic ignored "-Wstringop-truncation"

// Mock model count for stub implementation
#define MAX_MODELS 16
static model_info_t s_models[MAX_MODELS];
static int s_model_count = 0;
static bool s_initialized = false;

/**
 * @brief Partition sizes (matching the header documentation)
 */
static const struct {
    const char *name;
    size_t size;
} s_partitions[] = {
    { "factory",      3 * 1024 * 1024 },   // 3MB profiler firmware
    { "backbone_model", 1 * 1024 * 1024 }, // 1MB
    { "role_heads",   1 * 1024 * 1024 },   // 1MB
    { "role_registry", 64 * 1024 },         // 64KB NVS
    { "spare",        0 },                  // remainder
};

int model_store_init(void)
{
    if (s_initialized) {
        return 0;  // Already initialized
    }

    // Initialize with mock data for testing
    memset(s_models, 0, sizeof(s_models));
    s_model_count = 0;
    s_initialized = true;

    // Register mock backbone
    strncpy(s_models[0].name, "backbone_v1", sizeof(s_models[0].name) - 1);
    s_models[0].type = MODEL_TYPE_BACKBONE;
    s_models[0].flash_offset = 0x300000;  // After factory partition
    s_models[0].size = 512 * 1024;        // 512KB
    strncpy(s_models[0].checksum, "a1b2c3d4e5f6789012345678901234567890123456789012345678901234abcd", sizeof(s_models[0].checksum) - 1);
    s_models[0].last_modified = 1704067200;  // 2024-01-01 00:00:00
    s_models[0].num_params = 128000;
    s_models[0].memory_footprint = 256 * 1024;  // 256KB in SRAM

    // Register mock role heads
    strncpy(s_models[1].name, "role_head_vision", sizeof(s_models[1].name) - 1);
    s_models[1].type = MODEL_TYPE_ROLE_HEAD;
    s_models[1].flash_offset = 0x400000;
    s_models[1].size = 64 * 1024;
    strncpy(s_models[1].checksum, "b2c3d4e5f6789012345678901234567890123456789012345678901234abcde1", sizeof(s_models[1].checksum) - 1);
    s_models[1].last_modified = 1704067200;
    strncpy(s_models[1].role_id, "vision", sizeof(s_models[1].role_id) - 1);
    s_models[1].num_params = 16000;
    s_models[1].memory_footprint = 32 * 1024;

    strncpy(s_models[2].name, "role_head_audio", sizeof(s_models[2].name) - 1);
    s_models[2].type = MODEL_TYPE_ROLE_HEAD;
    s_models[2].flash_offset = 0x440000;
    s_models[2].size = 48 * 1024;
    strncpy(s_models[2].checksum, "c3d4e5f6789012345678901234567890123456789012345678901234abcde12", sizeof(s_models[2].checksum) - 1);
    s_models[2].last_modified = 1704067200;
    strncpy(s_models[2].role_id, "audio", sizeof(s_models[2].role_id) - 1);
    s_models[2].num_params = 12000;
    s_models[2].memory_footprint = 24 * 1024;

    s_model_count = 3;

    return 0;
}

int model_store_list(model_info_t *models, size_t max_models)
{
    if (!s_initialized) {
        model_store_init();
    }

    if (!models || max_models == 0) {
        return -1;
    }

    size_t count = (s_model_count < max_models) ? s_model_count : max_models;
    memcpy(models, s_models, count * sizeof(model_info_t));

    return (int)count;
}

ssize_t model_store_read(const char *name, uint32_t offset, uint8_t *buffer, size_t size)
{
    if (!s_initialized) {
        model_store_init();
    }

    if (!name || !buffer) {
        return -1;
    }

    // Find model
    for (int i = 0; i < s_model_count; i++) {
        if (strcmp(s_models[i].name, name) == 0) {
            // Stub: return mock data
            // In production, this would read from FATFS
            if (offset >= s_models[i].size) {
                return -1;  // Offset past end of model
            }

            size_t remaining = s_models[i].size - offset;
            size_t to_read = (size < remaining) ? size : remaining;

            // Fill buffer with pattern for stub
            for (size_t j = 0; j < to_read; j++) {
                buffer[j] = (uint8_t)((offset + j) & 0xFF);
            }

            return (ssize_t)to_read;
        }
    }

    return -1;  // Model not found
}

ssize_t model_store_get_size(const char *name)
{
    if (!s_initialized) {
        model_store_init();
    }

    if (!name) {
        return -1;
    }

    for (int i = 0; i < s_model_count; i++) {
        if (strcmp(s_models[i].name, name) == 0) {
            return (ssize_t)s_models[i].size;
        }
    }

    return -1;  // Model not found
}

int model_store_get_info(const char *name, model_info_t *info)
{
    if (!s_initialized) {
        model_store_init();
    }

    if (!name || !info) {
        return -1;
    }

    for (int i = 0; i < s_model_count; i++) {
        if (strcmp(s_models[i].name, name) == 0) {
            memcpy(info, &s_models[i], sizeof(model_info_t));
            return 0;
        }
    }

    return -1;  // Model not found
}

int model_store_validate(const char *name)
{
    if (!s_initialized) {
        model_store_init();
    }

    if (!name) {
        return -1;
    }

    // Find model
    model_info_t info;
    if (model_store_get_info(name, &info) != 0) {
        return -1;  // Model not found
    }

    // Stub: Always return valid for registered models
    // In production, would compute SHA-256 and compare
    (void)info;
    return 1;
}

size_t model_store_get_partition_size(const char *partition_name)
{
    if (!partition_name) {
        return 0;
    }

    for (size_t i = 0; i < sizeof(s_partitions) / sizeof(s_partitions[0]); i++) {
        if (strcmp(s_partitions[i].name, partition_name) == 0) {
            return s_partitions[i].size;
        }
    }

    return 0;  // Partition not found
}
