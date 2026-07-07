#ifndef FLOAT16_UTILS_H
#define FLOAT16_UTILS_H

#include <stdint.h>
#include <stddef.h>

// Float32 to Float16 (IEEE 754 half-precision)
static inline uint16_t f32_to_f16(float f32) {
    uint32_t bits = *(uint32_t*)&f32;
    uint16_t sign = (bits >> 16) & 0x8000;
    int32_t exp = (int)((bits >> 23) & 0xFF) - 127 + 15;
    uint16_t mantissa = (bits >> 13) & 0x3FF;

    if (exp <= 0) {
        return sign;  // denormal or zero
    } else if (exp >= 31) {
        return sign | 0x7C00 | ((exp == 31 && mantissa != 0) ? 0x200 : 0);
    }
    return sign | (exp << 10) | mantissa;
}

// Float16 to Float32
static inline float f16_to_f32(uint16_t f16) {
    uint32_t bits = ((f16 & 0x8000) << 16);
    int exp = (f16 >> 10) & 0x1F;
    uint16_t mantissa = f16 & 0x3FF;

    if (exp == 0) {
        // denormal or zero
        float significand = mantissa / 1024.0f;
        return bits | significand;
    } else if (exp == 31) {
        // inf or nan
        bits |= 0x7F800000 | (mantissa << 13);
        return *(float*)&bits;
    }

    bits |= ((exp - 15 + 127) << 23) | (mantissa << 13);
    return *(float*)&bits;
}

// Batch conversions
static inline void f32_array_to_f16(const float *in, uint16_t *out, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = f32_to_f16(in[i]);
    }
}

static inline void f16_array_to_f32(const uint16_t *in, float *out, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = f16_to_f32(in[i]);
    }
}

#endif // FLOAT16_UTILS_H