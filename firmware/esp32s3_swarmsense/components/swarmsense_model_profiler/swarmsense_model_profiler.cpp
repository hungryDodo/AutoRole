/**
 * @file swarmsense_model_profiler.c
 * @brief Model profiling component - stub and TFLM implementations
 */
#include "swarmsense_model_profiler.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include <string.h>
#include <stdio.h>

#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/schema/schema_generated.h"

#endif

static const char* TAG = "model_profiler";

// Model metadata table
static const profiler_model_metadata_t s_models[] = {
    { CONFIG_AUTOROE_MODEL_PROFILER_MODEL, 6, 128, 9, 51200 },
};

static const uint8_t s_num_models = sizeof(s_models) / sizeof(s_models[0]);

// Runtime state
static uint32_t s_arena_bytes = PROFILER_ARENA_BYTES_DEFAULT;
static uint32_t s_heap_min = 0;
static uint32_t s_heap_start = 0;
static uint8_t s_initialized = 0;

#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM
static uint8_t* s_tensor_arena = NULL;
static tflite::MicroInterpreter* s_interpreter = NULL;
static TfLiteTensor* s_input = NULL;
static TfLiteTensor* s_output = NULL;
static const tflite::Model* s_model = NULL;
#endif

extern "C" {

int swarmsense_model_profiler_init(uint32_t arena_bytes)
{
    if (arena_bytes > 0) {
        s_arena_bytes = arena_bytes;
    } else {
        s_arena_bytes = PROFILER_ARENA_BYTES_DEFAULT;
    }

    s_heap_start = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    s_heap_min = s_heap_start;

#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM
    printf("MODEL_PROFILER_INIT TFLM arena=%lu\n", (unsigned long)s_arena_bytes);

    // Allocate tensor arena
    s_tensor_arena = (uint8_t*)heap_caps_malloc(s_arena_bytes, MALLOC_CAP_8BIT);
    if (!s_tensor_arena) {
        printf("MODEL_PROFILER_INIT_ERROR arena_alloc_failed\n");
        return -1;
    }

    // Map model
    s_model = tflite::GetModel(model_data);
    if (s_model->version() != TFLITE_SCHEMA_VERSION) {
        printf("MODEL_PROFILER_INIT_ERROR schema_version_mismatch model=%lu expected=%lu\n",
               (unsigned long)s_model->version(), (unsigned long)TFLITE_SCHEMA_VERSION);
        return -1;
    }

    // Set up op resolver (comprehensive for CNN1D + DS-CNN)
    static tflite::MicroMutableOpResolver<20> resolver;
    resolver.AddFullyConnected();
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddSoftmax();
    resolver.AddReshape();
    resolver.AddAveragePool2D();
    resolver.AddMaxPool2D();
    resolver.AddRelu();
    resolver.AddRelu6();
    resolver.AddMul();
    resolver.AddAdd();
    resolver.AddPad();
    resolver.AddMean();
    resolver.AddStridedSlice();
    resolver.AddSqueeze();
    resolver.AddTranspose();
    resolver.AddPack();
    resolver.AddUnpack();
    resolver.AddSub();
    resolver.AddExpandDims();

    // Build interpreter
    static tflite::MicroInterpreter static_interpreter(
        s_model, resolver, s_tensor_arena, s_arena_bytes);
    s_interpreter = &static_interpreter;

    // Allocate tensors
    TfLiteStatus allocate_status = s_interpreter->AllocateTensors();
    if (allocate_status != kTfLiteOk) {
        printf("MODEL_PROFILER_INIT_ERROR tensor_alloc_failed status=%d\n", allocate_status);
        return -1;
    }

    s_input = s_interpreter->input(0);
    s_output = s_interpreter->output(0);

    printf("MODEL_PROFILER_INIT_OK input_bytes=%zu output_bytes=%zu\n",
           s_input->bytes, s_output->bytes);
#else
    printf("PROFILER_INIT_OK\n");
    printf("PROFILER_ARENA %lu\n", (unsigned long)s_arena_bytes);
    printf("PROFILER_HEAP_START %lu\n", (unsigned long)s_heap_start);
#endif

    s_initialized = 1;
    return 0;
}

int swarmsense_model_profiler_infer(profiler_result_t* result)
{
    if (!result || !s_initialized) {
        return -1;
    }

    uint32_t heap_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM
    // Real TFLM inference
    int64_t start = esp_timer_get_time();
#ifdef MODEL_PROFILER_INVOKE_LOGGING
    ESP_LOGI(TAG, "ENERGY_MARK_INVOKE_START time=%llu", (unsigned long long)esp_timer_get_time());
#endif
    TfLiteStatus invoke_status = s_interpreter->Invoke();
#ifdef MODEL_PROFILER_INVOKE_LOGGING
    ESP_LOGI(TAG, "ENERGY_MARK_INVOKE_END time=%llu", (unsigned long long)esp_timer_get_time());
#endif
    int64_t end = esp_timer_get_time();

    uint32_t heap_after = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    if (heap_after < s_heap_min) {
        s_heap_min = heap_after;
    }

    memset(result, 0, sizeof(*result));
    result->invoke_us = (int64_t)(end - start);
    result->arena_bytes = s_arena_bytes;
    result->heap_free = heap_after;
    result->heap_min = s_heap_min;

    if (invoke_status != kTfLiteOk) {
        printf("MODEL_PROFILER_INVOKE_ERROR status=%d\n", invoke_status);
        return -1;
    }

    // Extract output: argmax label, confidence_q, margin_q
    // Handle both float32 and int8 output tensors
    float output_data[8];  // max 8 classes
    int32_t num_classes = s_output->dims->data[1];

#ifdef USE_INT8_QUANTIZATION
    // INT8 output: dequantize to float for argmax
    const float scale = s_output->params.scale;
    const int32_t zero_point = s_output->params.zero_point;
    const int8_t* raw_output = s_output->data.int8;
    for (int i = 0; i < num_classes; i++) {
        int32_t dequant_val = (int32_t)raw_output[i] - zero_point;
        output_data[i] = dequant_val * scale;
    }
#else
    // FP32 output: direct float access
    const float* raw_output = s_output->data.f;
    for (int i = 0; i < num_classes; i++) {
        output_data[i] = raw_output[i];
    }
#endif

    float max_val = output_data[0];
    float second_val = 0.0f;
    int label = 0;
    for (int i = 1; i < num_classes; i++) {
        if (output_data[i] > max_val) {
            second_val = max_val;
            max_val = output_data[i];
            label = i;
        } else if (output_data[i] > second_val) {
            second_val = output_data[i];
        }
    }
    int32_t confidence_q = (int32_t)(max_val * 1000.0f);
    int32_t margin_q = (int32_t)((max_val - second_val) * 1000.0f);

    printf("MODEL_PROFILER_RESULT invoke_us=%lld arena_bytes=%lu "
           "free_heap_before=%lu free_heap_after=%lu min_free_heap=%lu "
           "label=%d confidence_q=%ld margin_q=%ld\n",
           (long long)result->invoke_us,
           (unsigned long)result->arena_bytes,
           (unsigned long)heap_before,
           (unsigned long)result->heap_free,
           (unsigned long)result->heap_min,
           label,
           (long)confidence_q,
           (long)margin_q);
#else
    // Stub: synthetic inference
    int64_t start = esp_timer_get_time();
    for (volatile int i = 0; i < 1000; i++) {
        __asm__ __volatile__("nop");
    }
    int64_t end = esp_timer_get_time();

    uint32_t heap_free = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    if (heap_free < s_heap_min) {
        s_heap_min = heap_free;
    }

    memset(result, 0, sizeof(*result));
    result->invoke_us = (int64_t)(end - start);
    result->arena_bytes = s_arena_bytes;
    result->heap_free = heap_free;
    result->heap_min = s_heap_min;

    printf("CSV_PROFILER_STUB,%ld,%lu,%lu\n",
           (long)result->invoke_us,
           (unsigned long)result->heap_free,
           (unsigned long)result->heap_min);
#endif

    return 0;
}

void swarmsense_model_profiler_get_metadata(profiler_model_metadata_t* out_meta)
{
    if (!out_meta) return;
    memset(out_meta, 0, sizeof(*out_meta));
#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM
    // Use model name from config
    for (uint8_t i = 0; i < s_num_models; i++) {
        if (strcmp(s_models[i].name, CONFIG_AUTOROE_MODEL_PROFILER_MODEL) == 0) {
            memcpy(out_meta, &s_models[i], sizeof(*out_meta));
            break;
        }
    }
#else
    out_meta->name = "stub";
    out_meta->num_classes = 6;
    out_meta->window_size = 128;
    out_meta->in_channels = 9;
#endif
    out_meta->arena_bytes = s_arena_bytes;
    printf("PROFILER_METADATA %s,%d,%d,%d\n", out_meta->name, out_meta->num_classes,
           out_meta->window_size, out_meta->in_channels);
}

uint32_t swarmsense_model_profiler_get_arena_size(const char* model_name)
{
    if (!model_name) return PROFILER_ARENA_BYTES_DEFAULT;
    for (uint8_t i = 0; i < s_num_models; i++) {
        if (strcmp(s_models[i].name, model_name) == 0) {
            return s_models[i].arena_bytes;
        }
    }
    return PROFILER_ARENA_BYTES_DEFAULT;
}

void swarmsense_model_profiler_get_heap(uint32_t* out_free, uint32_t* out_min)
{
    if (out_free) {
        *out_free = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    }
    if (out_min) {
        *out_min = s_heap_min;
    }
}

void swarmsense_model_profiler_reset_heap_min(void)
{
    s_heap_min = heap_caps_get_free_size(MALLOC_CAP_8BIT);
}

} // extern "C"
