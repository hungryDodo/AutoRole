/* Minimal TFLite model: hello_world sine model.
   Originally from TFLM hello_world example.
   Model: single FC layer predicting sin(x). */

#ifndef MODEL_DATA_H
#define MODEL_DATA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

extern const unsigned char g_model[];
extern const int g_model_len;

// Aliases for swarmsense_model_profiler
#define model_data     g_model
#define model_data_len ((uint32_t)(g_model_len))

#ifdef __cplusplus
}
#endif

#endif /* MODEL_DATA_H */
