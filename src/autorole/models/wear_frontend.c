/* Standalone SOURCEFREE causal WEAR integer frontend reference CLI. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define WINDOW 100
#define FEATURES 18
#define STATE_BYTES 402
#define RECORD_BYTES 468

typedef struct {
    uint16_t next_tick;
    int8_t codes[WINDOW][3];
    uint8_t valid[WINDOW];
    uint64_t cost[6];
} Frontend;

static int round_div(int64_t numerator, int64_t denominator) {
    int64_t magnitude;
    if (denominator <= 0) return 0;
    magnitude = (2 * (numerator < 0 ? -numerator : numerator) + denominator) / (2 * denominator);
    return (int)(numerator < 0 ? -magnitude : magnitude);
}

static void clear_state(Frontend *state) {
    memset(state->codes, 0, sizeof(state->codes));
    memset(state->valid, 0, sizeof(state->valid));
    state->next_tick = 0;
    state->cost[2] += STATE_BYTES;
}

static void initialize(Frontend *state) {
    memset(state, 0, sizeof(*state));
    clear_state(state);
}

static void step(Frontend *state, unsigned flags, const unsigned char raw[3]) {
    unsigned slot;
    if (flags & 2U) clear_state(state);
    slot = state->next_tick % WINDOW;
    if (flags & 1U) {
        state->codes[slot][0] = (int8_t)raw[0];
        state->codes[slot][1] = (int8_t)raw[1];
        state->codes[slot][2] = (int8_t)raw[2];
        state->valid[slot] = 1;
        state->cost[0]++;
    } else {
        state->codes[slot][0] = state->codes[slot][1] = state->codes[slot][2] = 0;
        state->valid[slot] = 0;
    }
    state->next_tick++;
    state->cost[1] += 4;
}

static void features(Frontend *state, int8_t out[FEATURES]) {
    int tick, axis, count = 0, first = -1, last = -1;
    int start = state->next_tick > WINDOW ? state->next_tick - WINDOW : 0;
    int64_t sum[3] = {0, 0, 0}, absolute[3] = {0, 0, 0}, squares[3] = {0, 0, 0};
    int minimum[3] = {127, 127, 127}, maximum[3] = {-127, -127, -127};
    int previous[3] = {0, 0, 0}, differences[3] = {0, 0, 0}, have_previous = 0;
    state->cost[3] += state->next_tick < WINDOW ? state->next_tick : WINDOW;
    for (tick = start; tick < state->next_tick; ++tick) {
        if (state->valid[tick % WINDOW]) {
            int slot = tick % WINDOW;
            count++; if (first < 0) first = tick; last = tick;
            for (axis = 0; axis < 3; ++axis) {
                int value = state->codes[slot][axis];
                sum[axis] += value;
                absolute[axis] += value < 0 ? -value : value;
                squares[axis] += value * value;
                if (value < minimum[axis]) minimum[axis] = value;
                if (value > maximum[axis]) maximum[axis] = value;
                if (have_previous) differences[axis] += value >= previous[axis] ? value - previous[axis] : previous[axis] - value;
                previous[axis] = value;
            }
            have_previous = 1;
        }
    }
    memset(out, 0, FEATURES);
    if (!count) { out[16] = 127; return; }
    for (axis = 0; axis < 3; ++axis) {
        out[axis] = (int8_t)round_div(sum[axis], count);
        out[3 + axis] = (int8_t)round_div(absolute[axis], count);
        out[6 + axis] = (int8_t)round_div(squares[axis], 127 * count);
        out[9 + axis] = (int8_t)round_div(maximum[axis] - minimum[axis], 2);
        out[12 + axis] = (int8_t)(count > 1 ? round_div(differences[axis], 2 * (count - 1)) : 0);
    }
    state->cost[4] += 3 * count;
    state->cost[5] += 3 * (count - 1);
    out[15] = (int8_t)round_div(127 * count, WINDOW);
    out[16] = (int8_t)round_div(127 * (state->next_tick - 1 - last), 99);
    out[17] = (int8_t)(count > 1 ? round_div(127 * (last - first), 99) : 0);
}

static int write_u64_le(FILE *out, uint64_t value) {
    unsigned char bytes[8]; int index;
    for (index = 0; index < 8; ++index) bytes[index] = (unsigned char)(value >> (8 * index));
    return fwrite(bytes, 1, 8, out) == 8;
}

static int write_record(FILE *out, Frontend *state) {
    int8_t result[FEATURES]; int index;
    unsigned char tick[2] = {(unsigned char)state->next_tick, (unsigned char)(state->next_tick >> 8)};
    features(state, result);
    if (fwrite(result, 1, FEATURES, out) != FEATURES || fwrite(tick, 1, 2, out) != 2 ||
        fwrite(state->codes, 1, 300, out) != 300 || fwrite(state->valid, 1, 100, out) != 100) return 0;
    for (index = 0; index < 6; ++index) if (!write_u64_le(out, state->cost[index])) return 0;
    return 1;
}

static int valid_record(const unsigned char record[4], unsigned *episode_ticks) {
    if ((record[0] & ~3U) || ((record[0] & 1U) &&
        (record[1] == 128U || record[2] == 128U || record[3] == 128U))) return 0;
    if (record[0] & 2U) *episode_ticks = 0;
    if (*episode_ticks == 65535U) return 0;
    (*episode_ticks)++;
    return 1;
}

int main(int argc, char **argv) {
    FILE *in, *out; unsigned char record[4]; Frontend state; size_t got; unsigned episode_ticks = 0; int failed = 0;
    if (argc != 3) return 2;
    in = fopen(argv[1], "rb");
    if (!in) return 3;
    out = fopen(argv[2], "wbx");
    if (!out) { fclose(in); return 5; }
    initialize(&state);
    while ((got = fread(record, 1, sizeof(record), in)) != 0) {
        if (got != sizeof(record) || !valid_record(record, &episode_ticks)) { failed = 1; break; }
        step(&state, record[0], record + 1);
        if (!write_record(out, &state)) { failed = 1; break; }
    }
    if (ferror(in)) failed = 1;
    if (fclose(in)) failed = 1;
    if (fclose(out)) failed = 1;
    return failed ? 6 : 0;
}
