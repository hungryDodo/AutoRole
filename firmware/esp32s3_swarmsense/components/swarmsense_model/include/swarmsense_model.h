#ifndef SWARMSENSE_MODEL_H
#define SWARMSENSE_MODEL_H

#include <stdint.h>

/**
 * @brief Inference result from DS-CNN model (stub version)
 */
typedef struct {
    int16_t confidence_q;       /**< Confidence as int16 (scale=1024) */
    int16_t margin_q;           /**< Margin as int16 (scale=1024) */
    uint8_t predicted_label;    /**< Argmax of softmax output */
} swarmsense_model_result_t;

/**
 * @brief Inference result from DS-CNN model
 */
typedef struct {
    uint8_t predicted_label;    /**< Argmax of softmax output */
    int16_t confidence_q;       /**< Confidence as int16 (scale=1024) */
    int16_t margin_q;           /**< Margin as int16 (scale=1024) */
    uint8_t num_classes;        /**< Number of output classes */
    int16_t logits_q[13];       /**< Quantized logits (placeholder) */
} inference_result_t;

/**
 * @brief Initialize the model (stub — loads model data)
 * @return 0 on success, -1 on error
 */
int swarmsense_model_init(void);

/**
 * @brief Run inference on a sensor window
 * @param window Input window (flat array, window_size * in_channels)
 * @param window_size Number of time steps
 * @param in_channels Number of input channels
 * @param result Output inference result
 * @return 0 on success, -1 on error
 *
 * @note For stub: returns synthetic logits/label/margin
 *       For real: loads model_data[] and runs TFLM
 */
int swarmsense_model_infer(
    const float* window,
    int window_size,
    int in_channels,
    inference_result_t* result
);

/**
 * @brief Get model metadata
 * @param out_num_classes Pointer to receive num_classes
 * @param out_window_size Pointer to receive window_size
 * @param out_in_channels Pointer to receive in_channels
 */
void swarmsense_model_get_metadata(uint8_t* out_num_classes, int* out_window_size, int* out_in_channels);

#endif /* SWARMSENSE_MODEL_H */