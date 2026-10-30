/* Five-feature signed INT8 affine residual kernel.  Build as a shared object
 * and call affine_forward through ctypes; it has no file or model-header ABI. */
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#define AFFINE_FEATURES 5
#define AFFINE_Q30 ((int64_t)1073741824)

static int valid_parameters(const int8_t *weights, int32_t bias, int64_t multiplier) {
    int index;
    int64_t bound = bias < 0 ? -(int64_t)bias : (int64_t)bias;
    if (multiplier < 0) return 0;
    for (index = 0; index < AFFINE_FEATURES; ++index) {
        int64_t weight = weights[index];
        if (weight == INT8_MIN) return 0;
        if (weight < 0) weight = -weight;
        bound += 127 * weight;
    }
    if (bound > INT32_MAX) return 0;
    return multiplier == 0 || bound <= (INT64_MAX - 1) / multiplier;
}

static int64_t round_q30_even(int64_t value) {
    uint64_t magnitude = value < 0 ? (uint64_t)(-value) : (uint64_t)value;
    uint64_t quotient = magnitude / (uint64_t)AFFINE_Q30;
    uint64_t remainder = magnitude % (uint64_t)AFFINE_Q30;
    if (remainder > (uint64_t)(AFFINE_Q30 / 2) ||
        (remainder == (uint64_t)(AFFINE_Q30 / 2) && (quotient & 1U))) ++quotient;
    return value < 0 ? -(int64_t)quotient : (int64_t)quotient;
}

/* Return 1 on success and 0 for null, domain, or proven-overflow rejection. */
int affine_forward(const int8_t *x, size_t rows, const int8_t *weights,
                   int32_t bias, int64_t multiplier, int64_t *out) {
    size_t row;
    if (!x || !weights || !out || rows > SIZE_MAX / AFFINE_FEATURES ||
        !valid_parameters(weights, bias, multiplier)) return 0;
    for (row = 0; row < rows; ++row) {
        const int8_t *input = x + row * AFFINE_FEATURES;
        int64_t accumulator = bias;
        int index;
        for (index = 0; index < AFFINE_FEATURES; ++index) {
            if (input[index] == INT8_MIN) return 0;
            accumulator += (int64_t)input[index] * (int64_t)weights[index];
        }
        if (accumulator < INT32_MIN || accumulator > INT32_MAX) return 0;
        /* valid_parameters proves this multiplication cannot overflow. */
        out[row] = round_q30_even(accumulator * multiplier);
    }
    return 1;
}
