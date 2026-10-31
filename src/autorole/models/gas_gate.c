/* Frozen gas gate C API. Define GAS_GATE_CLI for a simple parity CLI. */
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define GAS_GATE_LOGITS 10
#define GAS_GATE_FEATURES 30

static int64_t round_even(int64_t value, int64_t denominator) {
    uint64_t magnitude = value < 0 ? (uint64_t)(-value) : (uint64_t)value;
    uint64_t quotient = magnitude / (uint64_t)denominator;
    uint64_t remainder = magnitude % (uint64_t)denominator;
    if (remainder * 2U > (uint64_t)denominator || (remainder * 2U == (uint64_t)denominator && (quotient & 1U))) ++quotient;
    return value < 0 ? -(int64_t)quotient : (int64_t)quotient;
}

/* Inputs are current INT32 cheap accumulators and past already-rounded UINT8 belief. */
int gas_gate_feature_codes(const int32_t cheap[GAS_GATE_LOGITS], const uint8_t probability[GAS_GATE_LOGITS],
                           uint32_t age, uint8_t node_id, int32_t fit_max_abs_accumulator,
                           int8_t out[GAS_GATE_FEATURES]) {
    int index;
    if (!cheap || !probability || !out || node_id > 8 || fit_max_abs_accumulator <= 0) return 0;
    if (age > 8) age = 8;
    for (index = 0; index < GAS_GATE_LOGITS; ++index) {
        int64_t scaled = (int64_t)cheap[index] * 127;
        int64_t code = round_even(scaled, fit_max_abs_accumulator);
        if (code < -127) code = -127;
        if (code > 127) code = 127;
        out[index] = (int8_t)code;
        out[10 + index] = (int8_t)(round_even((int64_t)probability[index] * 254, 255) - 127);
    }
    out[20] = (int8_t)round_even((int64_t)age * 127, 8);
    for (index = 0; index < 9; ++index) out[21 + index] = index == node_id ? 127 : 0;
    return 1;
}

int gas_gate_accumulate(const int8_t features[GAS_GATE_FEATURES], const int8_t weights[GAS_GATE_FEATURES],
                        int32_t bias, int32_t *accumulator) {
    int index; int64_t total = bias;
    if (!features || !weights || !accumulator) return 0;
    for (index = 0; index < GAS_GATE_FEATURES; ++index) {
        if (features[index] == INT8_MIN || weights[index] == INT8_MIN) return 0;
        total += (int64_t)features[index] * weights[index];
    }
    if (total < INT32_MIN || total > INT32_MAX) return 0;
    *accumulator = (int32_t)total; return 1;
}

int gas_gate_action(const int8_t features[GAS_GATE_FEATURES], const int8_t weights[GAS_GATE_FEATURES],
                    int32_t bias, int32_t threshold, int32_t *accumulator, int *choose_full) {
    if (!choose_full || !gas_gate_accumulate(features, weights, bias, accumulator)) return 0;
    *choose_full = *accumulator > threshold; return 1;
}

#ifdef GAS_GATE_CLI
/* feature MAX AGE NODE 10 scores 10 probabilities; gate THRESHOLD BIAS 30 features 30 weights. */
int main(int argc, char **argv) {
    int i, choice; int32_t scores[10], threshold, bias, accumulator, maximum;
    uint8_t probability[10], age, node; int8_t features[30], weights[30];
    if (argc < 2) return 2;
    if (argv[1][0] == 'f' && argc == 25) {
        maximum = (int32_t)strtol(argv[2], NULL, 10); age = (uint8_t)strtoul(argv[3], NULL, 10); node = (uint8_t)strtoul(argv[4], NULL, 10);
        for (i = 0; i < 10; ++i) scores[i] = (int32_t)strtol(argv[5 + i], NULL, 10);
        for (i = 0; i < 10; ++i) probability[i] = (uint8_t)strtoul(argv[15 + i], NULL, 10);
        if (!gas_gate_feature_codes(scores, probability, age, node, maximum, features)) return 3;
        for (i = 0; i < 30; ++i) printf("%s%d", i ? "," : "", features[i]); return puts("") < 0 ? 4 : 0;
    }
    if (argv[1][0] == 'g' && argc == 64) {
        threshold = (int32_t)strtol(argv[2], NULL, 10); bias = (int32_t)strtol(argv[3], NULL, 10);
        for (i = 0; i < 30; ++i) features[i] = (int8_t)strtol(argv[4 + i], NULL, 10);
        for (i = 0; i < 30; ++i) weights[i] = (int8_t)strtol(argv[34 + i], NULL, 10);
        if (!gas_gate_action(features, weights, bias, threshold, &accumulator, &choice)) return 3;
        return printf("%" PRId32 " %d\n", accumulator, choice) < 0 ? 4 : 0;
    }
    return 2;
}
#endif
