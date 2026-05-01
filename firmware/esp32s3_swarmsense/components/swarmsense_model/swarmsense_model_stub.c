/**
 * @file swarmsense_model_stub.c
 * @brief Stub model implementation for pipeline testing
 *
 * Returns synthetic inference results without real TFLM.
 */

#include "swarmsense_model.h"
#include <string.h>

static uint8_t s_seq = 0;

int swarmsense_model_init(void)
{
    s_seq = 0;
    return 0;
}

int swarmsense_model_infer(
    const float* window,
    int window_size,
    int in_channels,
    inference_result_t* result)
{
    if (!result) return -1;
    (void)window;
    (void)window_size;
    (void)in_channels;

    /* Synthetic result: rotate through labels, deterministic confidence/margin */
    result->predicted_label = s_seq % 6;
    result->confidence_q = 800;  /* ~0.78 in Q10 */
    result->margin_q = 512;     /* ~0.50 in Q10 */
    result->num_classes = 6;
    memset(result->logits_q, 0, sizeof(result->logits_q));
    result->logits_q[result->predicted_label] = 900;

    s_seq++;
    return 0;
}

void swarmsense_model_get_metadata(uint8_t* out_num_classes, int* out_window_size, int* out_in_channels)
{
    if (out_num_classes) *out_num_classes = 6;
    if (out_window_size) *out_window_size = 128;
    if (out_in_channels) *out_in_channels = 9;
}
