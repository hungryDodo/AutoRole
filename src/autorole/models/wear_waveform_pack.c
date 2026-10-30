/* Exact source-free dual-view WEAR waveform packer. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define WINDOW 100
#define SNAPSHOT_BYTES 402
#define VIEW_BYTES 400
#define COST_FIELDS 8
#define RECORD_BYTES (2 * VIEW_BYTES + 8 * COST_FIELDS)

static int read_snapshot(FILE *in, unsigned char snapshot[SNAPSHOT_BYTES]) {
    size_t got = fread(snapshot, 1, SNAPSHOT_BYTES, in);
    if (got == SNAPSHOT_BYTES) return 1;
    if (got == 0 && feof(in)) return 0;
    return -1;
}

static int tuple_greater(const int8_t left[3], const int8_t right[3], uint64_t cost[COST_FIELDS]) {
    int axis;
    cost[4]++;
    for (axis = 0; axis < 3; ++axis) {
        cost[5]++;
        if (left[axis] != right[axis]) return left[axis] > right[axis];
    }
    return 0;
}

static int decode_and_pack(const unsigned char snapshot[SNAPSHOT_BYTES],
                           int8_t chronological[WINDOW][4], int8_t sorted[WINDOW][4],
                           uint64_t cost[COST_FIELDS]) {
    int8_t codes[WINDOW][3], values[WINDOW][3], key[3];
    uint8_t valid[WINDOW];
    uint16_t next_tick = (uint16_t)(snapshot[0] | ((uint16_t)snapshot[1] << 8));
    int retained = next_tick < WINDOW ? next_tick : WINDOW;
    int first = (int)next_tick - retained;
    int count = 0, slot, index, axis, position, cursor;
    memset(chronological, 0, WINDOW * 4);
    memset(sorted, 0, WINDOW * 4);
    memset(cost, 0, COST_FIELDS * sizeof(*cost));
    cost[0] = WINDOW; cost[1] = 3 * WINDOW; cost[2] = WINDOW;
    for (slot = 0; slot < WINDOW; ++slot) {
        for (axis = 0; axis < 3; ++axis) {
            int value = snapshot[2 + 3 * slot + axis];
            if (value > 127) value -= 256;
            if (value == -128) return 0;
            codes[slot][axis] = (int8_t)value;
        }
        valid[slot] = snapshot[302 + slot];
        if (valid[slot] > 1) return 0;
        if (!valid[slot] && (codes[slot][0] || codes[slot][1] || codes[slot][2])) return 0;
    }
    for (slot = 0; slot < WINDOW; ++slot) {
        int active = next_tick >= WINDOW || slot < next_tick;
        if (!active && (valid[slot] || codes[slot][0] || codes[slot][1] || codes[slot][2])) return 0;
    }
    for (index = 0; index < retained; ++index) {
        slot = (first + index) % WINDOW;
        if (!valid[slot]) continue;
        for (axis = 0; axis < 3; ++axis) chronological[WINDOW - retained + index][axis] = codes[slot][axis];
        chronological[WINDOW - retained + index][3] = 127;
        memcpy(values[count++], codes[slot], 3);
        cost[7]++;
    }
    if (count) cost[6] += (uint64_t)count;
    for (index = 1; index < count; ++index) {
        memcpy(key, values[index], 3); cost[6]++;
        position = index;
        while (position && tuple_greater(values[position - 1], key, cost)) {
            memcpy(values[position], values[position - 1], 3); cost[6]++; --position;
        }
        memcpy(values[position], key, 3); cost[6]++;
    }
    cursor = 0;
    for (index = 0; index < WINDOW; ++index) if (chronological[index][3]) {
        memcpy(sorted[index], values[cursor++], 3);
        sorted[index][3] = 127;
        cost[6]++;
    }
    cost[3] = 800 + 3 * (uint64_t)count;
    return 1;
}

static int write_u64_le(FILE *out, uint64_t value) {
    unsigned char bytes[8]; int index;
    for (index = 0; index < 8; ++index) bytes[index] = (unsigned char)(value >> (8 * index));
    return fwrite(bytes, 1, 8, out) == 8;
}

#ifndef AUTOROLE_WEAR_WAVEFORM_PACK_NO_MAIN
int main(int argc, char **argv) {
    FILE *in, *out; unsigned char snapshot[SNAPSHOT_BYTES];
    int8_t chronological[WINDOW][4], sorted[WINDOW][4]; uint64_t cost[COST_FIELDS];
    int status, failed = 0, index;
    if (argc != 3 || !strcmp(argv[1], argv[2])) return 2;
    in = fopen(argv[1], "rb"); if (!in) return 3;
    out = fopen(argv[2], "wbx"); if (!out) { fclose(in); return 5; }
    while ((status = read_snapshot(in, snapshot)) > 0) {
        if (!decode_and_pack(snapshot, chronological, sorted, cost) ||
            fwrite(chronological, 1, VIEW_BYTES, out) != VIEW_BYTES ||
            fwrite(sorted, 1, VIEW_BYTES, out) != VIEW_BYTES) { failed = 1; break; }
        for (index = 0; index < COST_FIELDS; ++index) if (!write_u64_le(out, cost[index])) { failed = 1; break; }
        if (failed) break;
    }
    if (status < 0 || ferror(in)) failed = 1;
    if (fclose(in)) failed = 1;
    if (fclose(out)) failed = 1;
    return failed ? 6 : 0;
}
#endif
