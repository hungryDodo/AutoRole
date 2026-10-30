#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "pool_model.h"

static int read_exact(unsigned char *dst, size_t length) {
    size_t got = fread(dst, 1, length, stdin);
    if (got == 0 && !ferror(stdin)) return 0;
    return got == length ? 1 : -1;
}

static int32_t read_i32(const unsigned char *p) {
    uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return (int32_t)u;
}

static int put_i64(int64_t value) {
    uint64_t u = (uint64_t)value; unsigned char p[8]; int i;
    for (i = 0; i < 8; ++i) p[i] = (unsigned char)(u >> (8 * i));
    return fwrite(p, 1, 8, stdout) == 8;
}

static int output(const int64_t sum[19]) {
    int c, best = 0;
    for (c = 0; c < 19; ++c) { if (!put_i64(sum[c])) return 0; if (sum[c] > sum[best]) best = c; }
    return fputc(best, stdout) != EOF;
}

static int score_record(void) {
    unsigned char record[4 * 77]; int64_t sum[19] = {0}; int entry, c, state = read_exact(record, sizeof(record));
    if (state <= 0) return state;
    for (entry = 0; entry < 4; ++entry) {
        const unsigned char *p = record + entry * 77;
        if (p[0] > 1) return -1;
        for (c = 0; c < 19; ++c) { int32_t value = read_i32(p + 1 + 4 * c); if (!p[0] && value) return -1; if (p[0]) sum[c] += value; }
    }
    return output(sum) ? 1 : -1;
}

static int hidden_record(void) {
    unsigned char record[4 * 33]; int64_t hidden[32] = {0}, sum[19]; int entry, h, c, n = 0, state = read_exact(record, sizeof(record));
    if (state <= 0) return state;
    for (entry = 0; entry < 4; ++entry) {
        const unsigned char *p = record + entry * 33;
        if (p[0] > 1) return -1;
        if (p[0]) n++;
        for (h = 0; h < 32; ++h) { if (p[1 + h] > 127 || (!p[0] && p[1 + h])) return -1; if (p[0]) hidden[h] += p[1 + h]; }
    }
    for (c = 0; c < 19; ++c) { sum[c] = (int64_t)n * POOL_B2[c]; for (h = 0; h < 32; ++h) sum[c] += hidden[h] * POOL_W2[h][c]; }
    return output(sum) ? 1 : -1;
}

int main(int argc, char **argv) {
    int (*next)(void), state;
    if (argc != 2) return 2;
    if (!strcmp(argv[1], "--scores")) next = score_record;
    else if (!strcmp(argv[1], "--hidden")) next = hidden_record;
    else return 2;
    while ((state = next()) > 0) {}
    return state < 0 || ferror(stdout) ? 3 : 0;
}
