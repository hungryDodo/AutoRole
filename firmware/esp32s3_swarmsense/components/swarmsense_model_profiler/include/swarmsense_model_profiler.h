#ifndef SWARMSENSE_MODEL_PROFILER_H
#define SWARMSENSE_MODEL_PROFILER_H

#include <stdint.h>
#include <stddef.h>

// Profiler metrics result struct
typedef struct profiler_metrics {
    int64_t invoke_us;
    int predicted_label;
    float confidence;
    float margin;
    size_t arena_bytes;
    size_t input_bytes;
    size_t output_bytes;
    size_t free_heap_before;
    size_t free_heap_after;
} profiler_metrics_t;

// Model profiler handle
typedef struct model_profiler model_profiler_t;

// Initialization / lifecycle
model_profiler_t* model_profiler_init(void);
int model_profiler_load_model(model_profiler_t* profiler,
                              const uint8_t* model_data,
                              size_t model_size);
void model_profiler_free(model_profiler_t* profiler);

// Inference
int model_profiler_invoke(model_profiler_t* profiler,
                          const float* input,
                          size_t input_len,
                          int* predicted_label,
                          float* confidence,
                          float* margin);

// Profiling metrics
int64_t model_profiler_last_invoke_us(model_profiler_t* profiler);
size_t model_profiler_tensor_arena_size(model_profiler_t* profiler);
size_t model_profiler_heap_free(model_profiler_t* profiler);

// Reporting
int model_profiler_print_report(model_profiler_t* profiler);
int model_profiler_get_metrics(model_profiler_t* profiler,
                               profiler_metrics_t* metrics);

// Status
const char* model_profiler_status(model_profiler_t* profiler);

#endif // SWARMSENSE_MODEL_PROFILER_H