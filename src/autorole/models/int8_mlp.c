#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "model.h"

#if MODEL_DIM < 1 || MODEL_DIM > 512
#error "MODEL_DIM must be in [1, 512]"
#endif
#if MODEL_HIDDEN < 1 || MODEL_HIDDEN > 128
#error "MODEL_HIDDEN must be in [1, 128]"
#endif
#if MODEL_CLASSES < 2 || MODEL_CLASSES > 32
#error "MODEL_CLASSES must be in [2, 32]"
#endif

static int valid_model(void) {
    int h, c, d;
    if (MODEL_HIDDEN_MULTIPLIER_Q30 <= 0 || MODEL_HIDDEN_MULTIPLIER_Q30 > INT32_MAX) return 0;
    for (h = 0; h < MODEL_HIDDEN; ++h) {
        int64_t bound = llabs((long long)MODEL_B1[h]);
        for (d = 0; d < MODEL_DIM; ++d) {
            if (MODEL_W1[h][d] == INT8_MIN) return 0;
            bound += 127LL * llabs((long long)MODEL_W1[h][d]);
        }
        if (bound > INT32_MAX || bound > (INT64_MAX - (1LL << 29)) / MODEL_HIDDEN_MULTIPLIER_Q30) return 0;
    }
    for (c = 0; c < MODEL_CLASSES; ++c) {
        int64_t bound = llabs((long long)MODEL_B2[c]);
        for (h = 0; h < MODEL_HIDDEN; ++h) {
            if (MODEL_W2[c][h] == INT8_MIN) return 0;
            bound += 127LL * llabs((long long)MODEL_W2[c][h]);
        }
        if (bound > INT32_MAX) return 0;
    }
    return 1;
}

static int write_i32_le(FILE *out, int32_t value) {
    uint32_t u = (uint32_t)value;
    unsigned char b[4] = {(unsigned char)u, (unsigned char)(u >> 8),
                          (unsigned char)(u >> 16), (unsigned char)(u >> 24)};
    return fwrite(b, 1, 4, out) == 4;
}

static int infer(const int8_t *x, int32_t *result) {
    int8_t hidden[MODEL_HIDDEN];
    int h, c, d;
    for (h = 0; h < MODEL_HIDDEN; ++h) {
        int64_t acc = MODEL_B1[h];
        int64_t product;
        for (d = 0; d < MODEL_DIM; ++d) acc += (int64_t)MODEL_W1[h][d] * x[d];
        if (acc <= 0) { hidden[h] = 0; continue; }
        if (acc > (INT64_MAX - (1LL << 29)) / MODEL_HIDDEN_MULTIPLIER_Q30) return 0;
        product = acc * MODEL_HIDDEN_MULTIPLIER_Q30 + (1LL << 29);
        product >>= 30;
        hidden[h] = (int8_t)(product > 127 ? 127 : product);
    }
    for (c = 0; c < MODEL_CLASSES; ++c) {
        int64_t acc = MODEL_B2[c];
        for (h = 0; h < MODEL_HIDDEN; ++h) acc += (int64_t)MODEL_W2[c][h] * hidden[h];
        if (acc < INT32_MIN || acc > INT32_MAX) return 0;
        result[c] = (int32_t)acc;
    }
    return 1;
}

int main(int argc, char **argv) {
    FILE *in, *out;
    int8_t x[MODEL_DIM];
    int32_t result[MODEL_CLASSES];
    if (argc != 3 || !valid_model()) return 2;
    in = fopen(argv[1], "rb");
    out = fopen(argv[2], "wbx");
    if (!in || !out) { if (in) fclose(in); if (out) fclose(out); return 3; }
    for (;;) {
        size_t got = fread(x, 1, MODEL_DIM, in);
        int d, c;
        if (got == 0) { if (ferror(in)) { fclose(in); fclose(out); return 4; } break; }
        if (got != MODEL_DIM) { fclose(in); fclose(out); return 5; }
        for (d = 0; d < MODEL_DIM; ++d) if (x[d] == INT8_MIN) { fclose(in); fclose(out); return 6; }
        if (!infer(x, result)) { fclose(in); fclose(out); return 7; }
        for (c = 0; c < MODEL_CLASSES; ++c) if (!write_i32_le(out, result[c])) { fclose(in); fclose(out); return 8; }
    }
    { int close_in = fclose(in); int close_out = fclose(out); if (close_in || close_out) return 9; }
    return 0;
}
