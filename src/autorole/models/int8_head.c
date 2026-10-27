#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include "model.h"

#ifndef MODEL_CLASSES
#define MODEL_CLASSES 3
#endif

#if MODEL_DIM < 1 || MODEL_DIM > 512
#error "MODEL_DIM must be in [1, 512]"
#endif
#if MODEL_CLASSES < 2 || MODEL_CLASSES > 32
#error "MODEL_CLASSES must be in [2, 32]"
#endif

static int valid_model(void) {
    int c, d;
    for (c = 0; c < MODEL_CLASSES; ++c) {
        int64_t bound = llabs((long long)MODEL_BIAS[c]);
        for (d = 0; d < MODEL_DIM; ++d) {
            if (MODEL_WEIGHTS[c][d] == INT8_MIN) return 0;
            bound += 127LL * llabs((long long)MODEL_WEIGHTS[c][d]);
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

int main(int argc, char **argv) {
    FILE *in, *out;
    int8_t x[MODEL_DIM];
    if (argc != 3 || !valid_model()) return 2;
    in = fopen(argv[1], "rb");
    out = fopen(argv[2], "wbx");
    if (!in || !out) { if (in) fclose(in); if (out) fclose(out); return 3; }
    for (;;) {
        size_t got = fread(x, 1, MODEL_DIM, in);
        int c, d;
        if (got == 0) { if (ferror(in)) { fclose(in); fclose(out); return 4; } break; }
        if (got != MODEL_DIM) { fclose(in); fclose(out); return 5; }
        for (d = 0; d < MODEL_DIM; ++d) if (x[d] == INT8_MIN) { fclose(in); fclose(out); return 6; }
        for (c = 0; c < MODEL_CLASSES; ++c) {
            int32_t acc = MODEL_BIAS[c];
            for (d = 0; d < MODEL_DIM; ++d) acc += (int32_t)MODEL_WEIGHTS[c][d] * (int32_t)x[d];
            if (!write_i32_le(out, acc)) { fclose(in); fclose(out); return 7; }
        }
    }
    { int close_in = fclose(in); int close_out = fclose(out); if (close_in || close_out) return 8; }
    return 0;
}
