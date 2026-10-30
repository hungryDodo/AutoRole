/* Standalone static source-free chronological-bin transform for WEAR snapshots. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define main wear_frontend_original_main
#include "wear_frontend.c"
#undef main

#define TEMPORAL_FEATURES 34
#define COST_FIELDS 10

static int read_snapshot(FILE *in, unsigned char snapshot[STATE_BYTES]) {
    size_t got = fread(snapshot, 1, STATE_BYTES, in);
    if (got == STATE_BYTES) return 1;
    if (got == 0 && feof(in)) return 0;
    return -1;
}

static int decode_snapshot(const unsigned char snapshot[STATE_BYTES], Frontend *state,
                           int8_t chronological[WINDOW][3], uint8_t observed[WINDOW]) {
    int slot, index, retained, first;
    memset(state, 0, sizeof(*state));
    state->next_tick = (uint16_t)(snapshot[0] | ((uint16_t)snapshot[1] << 8));
    for (slot = 0; slot < WINDOW; ++slot) {
        for (index = 0; index < 3; ++index) {
            int value = snapshot[2 + 3 * slot + index];
            if (value > 127) value -= 256;
            if (value == -128) return 0;
            state->codes[slot][index] = (int8_t)value;
        }
        state->valid[slot] = snapshot[302 + slot];
        if (state->valid[slot] > 1) return 0;
        if (!state->valid[slot] && (state->codes[slot][0] || state->codes[slot][1] || state->codes[slot][2])) return 0;
    }
    retained = state->next_tick < WINDOW ? state->next_tick : WINDOW;
    first = state->next_tick - retained;
    memset(chronological, 0, WINDOW * 3);
    memset(observed, 0, WINDOW);
    for (index = 0; index < retained; ++index) {
        slot = (first + index) % WINDOW;
        observed[WINDOW - retained + index] = state->valid[slot];
        memcpy(chronological[WINDOW - retained + index], state->codes[slot], 3);
    }
    for (slot = 0; slot < WINDOW; ++slot) {
        int active = state->next_tick >= WINDOW || slot < state->next_tick;
        if (!active && (state->valid[slot] || state->codes[slot][0] || state->codes[slot][1] || state->codes[slot][2])) return 0;
    }
    return 1;
}

static int rounded(int64_t numerator, int64_t denominator) { return round_div(numerator, denominator); }

static void bin_values(const int8_t chronological[WINDOW][3], const uint8_t observed[WINDOW],
                       int8_t out[16], uint64_t cost[COST_FIELDS]) {
    int64_t sums[4][3] = {{0}}; uint32_t counts[4] = {0}; int index, axis, bin;
    for (index = 0; index < WINDOW; ++index) {
        if (!observed[index]) continue;
        bin = index / 25;
        for (axis = 0; axis < 3; ++axis) { sums[bin][axis] += chronological[index][axis]; cost[1]++; }
        counts[bin]++; cost[2]++;
    }
    for (bin = 0; bin < 4; ++bin) {
        if (!counts[bin]) { memset(out + 4 * bin, 0, 4); continue; }
        for (axis = 0; axis < 3; ++axis) out[4 * bin + axis] = (int8_t)rounded(sums[bin][axis], counts[bin]);
        out[4 * bin + 3] = (int8_t)rounded(127 * (int64_t)counts[bin], 25);
        cost[3] += 4;
    }
}

static int tuple_greater(const int8_t left[3], const int8_t right[3], uint64_t cost[COST_FIELDS]) {
    int axis; cost[4]++;
    for (axis = 0; axis < 3; ++axis) { cost[5]++; if (left[axis] != right[axis]) return left[axis] > right[axis]; }
    return 0;
}

static void sorted_values(const int8_t chronological[WINDOW][3], const uint8_t observed[WINDOW],
                          int8_t out[16], uint64_t cost[COST_FIELDS]) {
    int8_t values[WINDOW][3], key[3]; int64_t sums[4][3] = {{0}}; uint32_t counts[4] = {0};
    int count = 0, index, position, cursor = 0, axis, bin;
    for (index = 0; index < WINDOW; ++index) if (observed[index]) {
        memcpy(values[count++], chronological[index], 3); cost[6]++;
    }
    for (index = 1; index < count; ++index) {
        memcpy(key, values[index], 3); cost[6]++; position = index;
        while (position && tuple_greater(values[position - 1], key, cost)) {
            memcpy(values[position], values[position - 1], 3); cost[6]++; --position;
        }
        memcpy(values[position], key, 3); cost[6]++;
    }
    for (index = 0; index < WINDOW; ++index) if (observed[index]) {
        bin = index / 25;
        for (axis = 0; axis < 3; ++axis) { sums[bin][axis] += values[cursor][axis]; cost[1]++; }
        counts[bin]++; cost[2]++; cursor++;
    }
    for (bin = 0; bin < 4; ++bin) {
        if (!counts[bin]) { memset(out + 4 * bin, 0, 4); continue; }
        for (axis = 0; axis < 3; ++axis) out[4 * bin + axis] = (int8_t)rounded(sums[bin][axis], counts[bin]);
        out[4 * bin + 3] = (int8_t)rounded(127 * (int64_t)counts[bin], 25);
        cost[3] += 4;
    }
}

static int write_u64s(FILE *out, const uint64_t costs[COST_FIELDS]) {
    int index;
    for (index = 0; index < COST_FIELDS; ++index) if (!write_u64_le(out, costs[index])) return 0;
    return 1;
}

int main(int argc, char **argv) {
    FILE *in, *feature_out, *cost_out; unsigned char snapshot[STATE_BYTES];
    Frontend state; int8_t chronological[WINDOW][3], result[TEMPORAL_FEATURES]; uint8_t observed[WINDOW];
    uint64_t costs[COST_FIELDS]; int family, read_status, failed = 0;
    if (argc != 5) return 2;
    if (!strcmp(argv[4], "SUMMARY_PADDED")) family = 0;
    else if (!strcmp(argv[4], "TEMPORAL")) family = 1;
    else if (!strcmp(argv[4], "SORTED")) family = 2;
    else return 4;
    if (!strcmp(argv[1], argv[2]) || !strcmp(argv[1], argv[3]) || !strcmp(argv[2], argv[3])) return 4;
    in = fopen(argv[1], "rb"); if (!in) return 3;
    feature_out = fopen(argv[2], "wbx");
    if (!feature_out) { fclose(in); return 5; }
    cost_out = fopen(argv[3], "wbx");
    if (!cost_out) { fclose(in); fclose(feature_out); return 5; }
    while ((read_status = read_snapshot(in, snapshot)) > 0) {
        if (!decode_snapshot(snapshot, &state, chronological, observed)) { failed = 1; break; }
        memset(costs, 0, sizeof(costs));
        features(&state, result);
        memset(result + FEATURES, 0, 16);
        costs[7] = 16; costs[9] = STATE_BYTES;
        if (family == 1) {
            costs[0] = WINDOW; costs[8] = 112; bin_values(chronological, observed, result + FEATURES, costs);
        } else if (family == 2) {
            costs[0] = 2 * WINDOW; costs[8] = 415; sorted_values(chronological, observed, result + FEATURES, costs);
        }
        if (fwrite(result, 1, TEMPORAL_FEATURES, feature_out) != TEMPORAL_FEATURES || !write_u64s(cost_out, costs)) {
            failed = 1; break;
        }
    }
    if (read_status < 0) failed = 1;
    if (fclose(in)) failed = 1;
    if (fclose(feature_out)) failed = 1;
    if (fclose(cost_out)) failed = 1;
    return failed ? 6 : 0;
}
