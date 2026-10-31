/* Source-free exact rational kernel for the prospective gas frontend. */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

static int sub_i64(int64_t a, int64_t b, int64_t *out) {
    if ((b > 0 && a < INT64_MIN + b) || (b < 0 && a > INT64_MAX + b)) return 0;
    *out = a - b;
    return 1;
}

static int mul_i64(int64_t a, int64_t b, int64_t *out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if ((a == -1 && b == INT64_MIN) || (b == -1 && a == INT64_MIN)) return 0;
    if (a > 0) {
        if ((b > 0 && a > INT64_MAX / b) || (b < 0 && b < INT64_MIN / a)) return 0;
    } else if ((b > 0 && a < INT64_MIN / b) || (b < 0 && a < INT64_MAX / b)) return 0;
    *out = a * b;
    return 1;
}

static uint64_t magnitude_i64(int64_t value) {
    return value < 0 ? (uint64_t)(-(value + 1)) + 1U : (uint64_t)value;
}

int gas_quantize_ratio(int64_t S, int64_t n, int64_t B, int64_t N, int8_t *out) {
    int64_t sn, nb, difference, numerator, denominator;
    uint64_t magnitude, quotient, remainder, rounded;
    if (out == NULL || S < 0 || n <= 0 || B <= 0 || N <= 0) return 0;
    if (!mul_i64(S, N, &sn) || !mul_i64(n, B, &nb) || !sub_i64(sn, nb, &difference)) return 0;
    if (!mul_i64(127, difference, &numerator) || !mul_i64(2, nb, &denominator)) return 0;
    magnitude = magnitude_i64(numerator);
    quotient = magnitude / (uint64_t)denominator;
    remainder = magnitude % (uint64_t)denominator;
    rounded = quotient + (remainder > (uint64_t)denominator - remainder ||
                          (remainder == (uint64_t)denominator - remainder && (quotient & 1U)));
    if (rounded > 127U) *out = numerator < 0 ? -127 : 127;
    else *out = numerator < 0 ? -(int8_t)rounded : (int8_t)rounded;
    return 1;
}

/* One tuple per line: S n B N.  A line's output is q; invalid input is ERR. */
int main(void) {
    int64_t S, n, B, N;
    int8_t q;
    while (scanf("%" SCNd64 " %" SCNd64 " %" SCNd64 " %" SCNd64, &S, &n, &B, &N) == 4) {
        if (gas_quantize_ratio(S, n, B, N, &q)) printf("%d\n", (int)q);
        else puts("ERR");
    }
    return ferror(stdin) ? 1 : 0;
}
