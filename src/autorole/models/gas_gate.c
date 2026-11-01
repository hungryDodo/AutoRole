/* Frozen gas gate C API. Define GAS_GATE_CLI for a simple parity CLI. */
#include "gas_gate.h"

#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

static int disjoint(const void *a, size_t an, const void *b, size_t bn) {
    uintptr_t ap = (uintptr_t)a, bp = (uintptr_t)b;
    return ap + an <= bp || bp + bn <= ap;
}

static int observed_regions(const gas_gate_model *model, const int32_t *cheap, const uint8_t *probability,
                            gas_gate_workspace *workspace, int32_t *accumulator, uint8_t *choice,
                            gas_gate_traffic *traffic) {
    const void *regions[] = {model, cheap, probability, workspace, accumulator, choice, traffic};
    const size_t sizes[] = {sizeof(*model), sizeof(int32_t) * GAS_GATE_LOGITS, sizeof(uint8_t) * GAS_GATE_LOGITS,
                            sizeof(*workspace), sizeof(*accumulator), sizeof(*choice), sizeof(*traffic)};
    int i, j;
    for (i = 0; i < 7; ++i) {
        if (!regions[i]) return 0;
        for (j = 0; j < i; ++j) if (!disjoint(regions[i], sizes[i], regions[j], sizes[j])) return 0;
    }
    return 1;
}

static int observed_model_valid(const gas_gate_model *model, gas_gate_traffic *traffic) {
    int index; int64_t bound;
    int32_t bias = model->bias; traffic->model_read_bytes += sizeof(bias);
    if ((traffic->model_read_bytes += sizeof(model->fit_max_abs_accumulator), model->fit_max_abs_accumulator <= 0)) return 0;
    bound = bias < 0 ? -(int64_t)bias : bias;
    for (index = 0; index < GAS_GATE_FEATURES; ++index) {
        int8_t weight = model->weights[index]; traffic->model_read_bytes++;
        if (weight == INT8_MIN) return 0;
        bound += 127 * (weight < 0 ? -(int64_t)weight : weight);
    }
    return bound <= INT32_MAX;
}

int gas_gate_execute_observed(const gas_gate_model *model, const int32_t cheap[GAS_GATE_LOGITS],
                              const uint8_t probability[GAS_GATE_LOGITS], uint32_t age, uint8_t node_id,
                              gas_gate_workspace *workspace, int32_t *accumulator, uint8_t *choice,
                              gas_gate_traffic *traffic) {
    gas_gate_traffic next = {0, 0, 0, 0, 0};
    int index; int64_t total;
    if (!observed_regions(model, cheap, probability, workspace, accumulator, choice, traffic) || node_id > 8) return 0;
    if (!observed_model_valid(model, &next)) return 0;
    if (age > 8) age = 8;
    for (index = 0; index < GAS_GATE_LOGITS; ++index) {
        int32_t score = cheap[index]; int64_t code;
        next.input_read_bytes += sizeof(score);
        code = round_even((int64_t)score * 127, model->fit_max_abs_accumulator);
        next.model_read_bytes += sizeof(model->fit_max_abs_accumulator);
        if (code < -127) code = -127;
        if (code > 127) code = 127;
        workspace->features[index] = (int8_t)code; next.workspace_write_bytes++;
        workspace->features[10 + index] = (int8_t)(round_even((int64_t)probability[index] * 254, 255) - 127);
        next.input_read_bytes++; next.workspace_write_bytes++;
    }
    workspace->features[20] = (int8_t)round_even((int64_t)age * 127, 8); next.workspace_write_bytes++;
    for (index = 0; index < 9; ++index) { workspace->features[21 + index] = index == node_id ? 127 : 0; next.workspace_write_bytes++; }
    total = model->bias; next.model_read_bytes += sizeof(model->bias);
    for (index = 0; index < GAS_GATE_FEATURES; ++index) {
        int8_t feature = workspace->features[index], weight = model->weights[index];
        next.workspace_read_bytes++; next.model_read_bytes++;
        total += (int64_t)feature * weight;
    }
    if (total < INT32_MIN || total > INT32_MAX) return 0;
    *accumulator = (int32_t)total; next.output_write_bytes += sizeof(*accumulator);
    *choice = (uint8_t)(total > model->threshold); next.model_read_bytes += sizeof(model->threshold); next.output_write_bytes += sizeof(*choice);
    *traffic = next;
    return 1;
}

size_t gas_gate_model_sizeof(void) { return sizeof(gas_gate_model); }
size_t gas_gate_workspace_sizeof(void) { return sizeof(gas_gate_workspace); }
size_t gas_gate_traffic_sizeof(void) { return sizeof(gas_gate_traffic); }
size_t gas_gate_accumulator_sizeof(void) { return sizeof(int32_t); }
size_t gas_gate_choice_sizeof(void) { return sizeof(uint8_t); }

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
