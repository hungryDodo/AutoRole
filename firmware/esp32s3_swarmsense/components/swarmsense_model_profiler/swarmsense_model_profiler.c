// swarmsense_model_profiler.c
// Dual-path: stub when USE_TFLM=n, real TFLM when USE_TFLM=y

#include "swarmsense_model_profiler.h"
#include <stdlib.h>
#include <string.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <esp_heap_caps.h>

#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM
// TFLM path — include TFLM headers only when enabled
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/micro/micro_log.h"

#include "model_data.h"  // from model_data.cc in this component
#endif

static const char* TAG = "model_profiler";

// Result structure — filled by invoke
typedef struct profiler_result {
    int predicted_label;
    float confidence;
    float margin;
    int64_t invoke_us;
    size_t arena_bytes;
    size_t input_bytes;
    size_t output_bytes;
    size_t free_heap_before;
    size_t free_heap_after;
    size_t min_free_heap;
} profiler_result_t;

struct model_profiler {
    profiler_result_t result;

#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM
    // TFLM state
    tflite::MicroInterpreter* interpreter;
    TfLiteTensor* input;
    TfLiteTensor* output;
    uint8_t tensor_arena[CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES];
#else
    // Stub state — nothing needed
    int dummy;
#endif
};

model_profiler_t* model_profiler_init(void)
{
    ESP_LOGI(TAG, "model_profiler_init (USE_TFLM=%s)",
             CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM ? "y" : "n");

    model_profiler_t* p = calloc(1, sizeof(model_profiler_t));
    if (!p) return NULL;

#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM
    // Initialize TFLM
    tflite::InitializeTarget();

    // Get model from model_data.cc
    const tflite::Model* model = tflite::GetModel(g_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Model schema version mismatch!");
        free(p);
        return NULL;
    }

    // Build op resolver
    static tflite::MicroMutableOpResolver<10> resolver;
    // Register ops here (Conv2D, DepthwiseConv2D, FullyConnected, Softmax, etc.)

    // Create interpreter
    p->interpreter = new tflite::MicroInterpreter(model, resolver,
                                                  p->tensor_arena,
                                                  CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES);

    // Allocate tensors
    if (p->interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "Arena allocation failed!");
        free(p);
        return NULL;
    }

    p->input = p->interpreter->input(0);
    p->output = p->interpreter->output(0);

    ESP_LOGI(TAG, "TFLM init OK, arena=%d bytes", CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES);
#else
    ESP_LOGI(TAG, "STUB mode — no real profiler");
#endif

    return p;
}

int model_profiler_invoke(model_profiler_t* profiler,
                          const float* input,
                          size_t input_len,
                          int* predicted_label,
                          float* confidence,
                          float* margin)
{
    if (!profiler) return -1;

    profiler->result.free_heap_before = esp_get_free_heap_size();

    int64_t t_start = esp_timer_get_time_us();

#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM
    // Fill input tensor
    if (profiler->input && input) {
        // input shape should match model input
        // For CNN1D: (1, 128, 9) → reshape to (1, 128, 9, 1) if needed
        float* input_data = tflite::GetTensorData<float>(profiler->input);
        size_t count = profiler->input->bytes / sizeof(float);
        for (size_t i = 0; i < count && i < input_len; i++) {
            input_data[i] = input[i];
        }
    }

    // Invoke
    TfLiteStatus status = profiler->interpreter->Invoke();

    int64_t t_end = esp_timer_get_time_us();
    profiler->result.invoke_us = t_end - t_start;

    if (status != kTfLiteOk) {
        ESP_LOGE(TAG, "Invoke failed!");
        return -1;
    }

    // Extract output
    float* output_data = tflite::GetTensorData<float>(profiler->output);
    size_t output_count = profiler->output->bytes / sizeof(float);

    // Find argmax, confidence (softmax), margin (top1 - top2)
    float max1 = -1e9, max2 = -1e9;
    int idx1 = -1, idx2 = -1;
    for (size_t i = 0; i < output_count; i++) {
        if (output_data[i] > max1) {
            max2 = max1;
            idx2 = idx1;
            max1 = output_data[i];
            idx1 = i;
        } else if (output_data[i] > max2) {
            max2 = output_data[i];
            idx2 = i;
        }
    }

    profiler->result.predicted_label = idx1;
    profiler->result.confidence = max1;
    profiler->result.margin = max1 - max2;

#else
    // STUB: synthetic output
    profiler->result.predicted_label = 3;
    profiler->result.confidence = 0.75f;
    profiler->result.margin = 0.25f;
    profiler->result.invoke_us = 12345;  // synthetic
#endif

    profiler->result.free_heap_after = esp_get_free_heap_size();

    if (predicted_label) *predicted_label = profiler->result.predicted_label;
    if (confidence) *confidence = profiler->result.confidence;
    if (margin) *margin = profiler->result.margin;

    ESP_LOGI(TAG, "PROFILER_INVOKE us=%lld label=%d conf=%.3f margin=%.3f",
             profiler->result.invoke_us,
             profiler->result.predicted_label,
             profiler->result.confidence,
             profiler->result.margin);

    return 0;
}

int64_t model_profiler_last_invoke_us(model_profiler_t* profiler) {
    return profiler ? profiler->result.invoke_us : 0;
}
size_t model_profiler_tensor_arena_size(model_profiler_t* profiler) {
    return profiler ? CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES : 0;
}
size_t model_profiler_heap_free(model_profiler_t* profiler) {
    return profiler ? profiler->result.free_heap_after : 0;
}
const char* model_profiler_status(model_profiler_t* profiler) {
    if (!profiler) return "NULL";
#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM
    return "TFLM";
#else
    return "STUB";
#endif
}
void model_profiler_free(model_profiler_t* profiler) {
    if (profiler) {
#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM
        if (profiler->interpreter) {
            delete profiler->interpreter;
        }
#endif
        free(profiler);
    }
}

int model_profiler_load_model(model_profiler_t* profiler,
                              const uint8_t* model_data,
                              size_t model_size)
{
    (void)profiler;
    (void)model_data;
    (void)model_size;
    ESP_LOGI(TAG, "STUB: model_profiler_load_model — model baked at init");
    return -1;
}

int model_profiler_print_report(model_profiler_t* profiler)
{
    if (!profiler) return -1;
    ESP_LOGI(TAG, "=== Profiler Report ===");
    ESP_LOGI(TAG, "Status: %s", model_profiler_status(profiler));
    ESP_LOGI(TAG, "Last invoke: %lld us", profiler->result.invoke_us);
    ESP_LOGI(TAG, "Predicted label: %d", profiler->result.predicted_label);
    ESP_LOGI(TAG, "Confidence: %.4f", profiler->result.confidence);
    ESP_LOGI(TAG, "Margin: %.4f", profiler->result.margin);
    ESP_LOGI(TAG, "Arena size: %d bytes", CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES);
    ESP_LOGI(TAG, "Free heap before: %zu bytes", profiler->result.free_heap_before);
    ESP_LOGI(TAG, "Free heap after: %zu bytes", profiler->result.free_heap_after);
    ESP_LOGI(TAG, "========================");
    return 0;
}

int model_profiler_get_metrics(model_profiler_t* profiler,
                               profiler_metrics_t* metrics)
{
    if (!profiler || !metrics) return -1;
    metrics->invoke_us = profiler->result.invoke_us;
    metrics->predicted_label = profiler->result.predicted_label;
    metrics->confidence = profiler->result.confidence;
    metrics->margin = profiler->result.margin;
    metrics->arena_bytes = CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES;
    metrics->input_bytes = profiler->result.input_bytes;
    metrics->output_bytes = profiler->result.output_bytes;
    metrics->free_heap_before = profiler->result.free_heap_before;
    metrics->free_heap_after = profiler->result.free_heap_after;
    return 0;
}