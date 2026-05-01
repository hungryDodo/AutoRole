/* STUB — real TFLM integration in Phase 4.1 */

#include "swarmsense_model_profiler.h"
#include <stdlib.h>
#include <string.h>
#include <esp_log.h>

static const char* TAG = "model_profiler";

typedef struct model_profiler {
    int dummy;
} model_profiler_t;

model_profiler_t* model_profiler_init(void)
{
    ESP_LOGI(TAG, "STUB: model_profiler_init — no real profiler");
    model_profiler_t* p = calloc(1, sizeof(model_profiler_t));
    return p;
}

int model_profiler_load_model(model_profiler_t* profiler,
                              const uint8_t* model_data,
                              size_t model_size)
{
    (void)profiler;
    (void)model_data;
    (void)model_size;
    ESP_LOGI(TAG, "STUB: model_profiler_load_model — not implemented");
    return -1;
}

void model_profiler_free(model_profiler_t* profiler)
{
    if (profiler) {
        ESP_LOGI(TAG, "STUB: model_profiler_free");
        free(profiler);
    }
}

int model_profiler_invoke(model_profiler_t* profiler,
                          const float* input,
                          size_t input_len,
                          int* predicted_label,
                          float* confidence,
                          float* margin)
{
    (void)profiler;
    (void)input;
    (void)input_len;
    if (predicted_label) *predicted_label = 0;
    if (confidence) *confidence = 0.0f;
    if (margin) *margin = 0.0f;
    ESP_LOGI(TAG, "STUB: model_profiler_invoke — not implemented");
    return -1;
}

int64_t model_profiler_last_invoke_us(model_profiler_t* profiler)
{
    (void)profiler;
    return 0;
}

size_t model_profiler_tensor_arena_size(model_profiler_t* profiler)
{
    (void)profiler;
    return 0;
}

size_t model_profiler_heap_free(model_profiler_t* profiler)
{
    (void)profiler;
    return 0;
}

const char* model_profiler_status(model_profiler_t* profiler)
{
    (void)profiler;
    return "STUB";
}