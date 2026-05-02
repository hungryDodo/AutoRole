#ifndef SWARMSENSE_MODEL_PROFILER_H
#define SWARMSENSE_MODEL_PROFILER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Profiler configuration
 */
#define PROFILER_ARENA_BYTES_DEFAULT  (131072)  // 128KB
#define PROFILER_ITERATIONS_DEFAULT   (100)

/**
 * @brief Profiler result structure
 */
typedef struct {
    int64_t invoke_us;       /**< Inference time in microseconds */
    uint32_t arena_bytes;     /**< Arena bytes used (TFLM only) */
    uint32_t heap_free;       /**< Free heap at inference time */
    uint32_t heap_min;        /**< Minimum heap seen */
} profiler_result_t;

/**
 * @brief Model metadata
 */
typedef struct {
    const char* name;         /**< Model name (e.g., "ds_cnn", "mlp") */
    uint8_t num_classes;     /**< Number of output classes */
    uint16_t window_size;    /**< Input window size (time steps) */
    uint16_t in_channels;     /**< Number of input channels */
    uint32_t arena_bytes;     /**< Required arena size */
} profiler_model_metadata_t;

/**
 * @brief Initialize the profiler
 * @param arena_bytes Arena size for TFLM (ignored for stub)
 * @return 0 on success, -1 on error
 */
int swarmsense_model_profiler_init(uint32_t arena_bytes);

/**
 * @brief Run a single inference and measure timing
 * @param result Output result structure
 * @return 0 on success, -1 on error
 */
int swarmsense_model_profiler_infer(profiler_result_t* result);

/**
 * @brief Get model metadata
 * @param out_meta Pointer to receive metadata
 */
void swarmsense_model_profiler_get_metadata(profiler_model_metadata_t* out_meta);

/**
 * @brief Get required arena size for a model
 * @param model_name Model identifier
 * @return Required arena bytes, or 0 if unknown
 */
uint32_t swarmsense_model_profiler_get_arena_size(const char* model_name);

/**
 * @brief Get heap statistics
 * @param out_free Pointer to receive current free heap
 * @param out_min Pointer to receive minimum free heap
 */
void swarmsense_model_profiler_get_heap(uint32_t* out_free, uint32_t* out_min);

/**
 * @brief Reset heap minimum tracking
 */
void swarmsense_model_profiler_reset_heap_min(void);

#ifdef __cplusplus
}
#endif

#endif /* SWARMSENSE_MODEL_PROFILER_H */
