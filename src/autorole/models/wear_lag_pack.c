/* Exact source-free WEAR RMS lag packer; reuses the qualified snapshot decoder. */
#define AUTOROLE_WEAR_WAVEFORM_PACK_NO_MAIN
#include "wear_waveform_pack.c"
#undef COST_FIELDS
#undef RECORD_BYTES

#define LAG_COST_FIELDS 34
#define JOINT_BYTES 30
#define SELECTED_BYTES 25
/* Legacy fields 0..7 retain their qualified waveform-packer meanings. */
enum {
    SLOT_VISITS, SNAPSHOT_AXIS_READS, SNAPSHOT_MASK_READS, VIEW_BYTE_STORES,
    TUPLE_COMPARISONS, AXIS_COMPARISONS, TUPLE_COPIES, VALID_COUNT_ADDITIONS,
    COMMON_READS, COMMON_ACCUMULATIONS, COMMON_MULTIPLICATIONS, COMMON_QUOTIENTS,
    COMMON_RANGE_COMPARISONS, PAIR_MASK_READS, PAIR_PREDICATES,
    PAIR_COUNT_ADDITIONS, PAIR_AXIS_READS, PAIR_SUBTRACTIONS, PAIR_SQUARES,
    PAIR_SUM_ADDITIONS, RMS_NORMALIZER_QUOTIENTS,
    RMS_NORMALIZER_MULTIPLICATIONS, ISQRT_STEPS, ISQRT_SQUARES,
    ISQRT_COMPARISONS, THRESHOLD_MULTIPLICATIONS, THRESHOLD_COMPARISONS,
    ROUND_INCREMENTS, SUPPORT_WORK, JOINT_BYTE_STORES, SELECTED_BYTE_STORES,
    BASE_ZERO_STORES, INPUT_BYTE_READS, STATE_BYTE_WRITES
};

static int write_u64s(FILE *out, const uint64_t cost[LAG_COST_FIELDS]) {
    int index;
    for (index = 0; index < LAG_COST_FIELDS; ++index)
        if (!write_u64_le(out, cost[index])) return 0;
    return 1;
}

static int8_t rounded_div(int64_t numerator, int64_t denominator,
                          uint64_t cost[LAG_COST_FIELDS], int common) {
    int64_t magnitude = numerator < 0 ? -numerator : numerator;
    int64_t result;
    if (common) cost[COMMON_QUOTIENTS]++; else cost[RMS_NORMALIZER_QUOTIENTS]++;
    result = (magnitude + denominator / 2) / denominator;
    return (int8_t)(numerator < 0 ? -result : result);
}

static int8_t support_code(int64_t n, int lag, uint64_t cost[LAG_COST_FIELDS]) {
    int64_t value;
    cost[SUPPORT_WORK]++;
    value = (127 * n + (100 - lag) / 2) / (100 - lag);
    return (int8_t)value;
}

static int8_t rms_code(int8_t view[WINDOW][4], int lag,
                       int64_t *support, uint64_t cost[LAG_COST_FIELDS]) {
    int index, axis, root = 0;
    int64_t sum = 0, n = 0, normalized, square, threshold, m;
    for (index = lag; index < WINDOW; ++index) {
        int64_t d;
        cost[PAIR_MASK_READS] += 2; cost[PAIR_PREDICATES]++;
        if (!view[index][3] || !view[index - lag][3]) continue;
        n++; cost[PAIR_COUNT_ADDITIONS]++;
        for (axis = 0; axis < 3; ++axis) {
            cost[PAIR_AXIS_READS] += 2;
            d = (int64_t)view[index][axis] - (int64_t)view[index - lag][axis];
            cost[PAIR_SUBTRACTIONS]++; d *= d; cost[PAIR_SQUARES]++;
            sum += d; cost[PAIR_SUM_ADDITIONS]++;
        }
    }
    *support = n;
    if (!n) return 0;
    normalized = sum / (12 * n);
    cost[RMS_NORMALIZER_MULTIPLICATIONS]++; cost[RMS_NORMALIZER_QUOTIENTS]++;
    for (index = 6; index >= 0; --index) {
        int candidate = root | (1 << index);
        square = (int64_t)candidate * candidate;
        cost[ISQRT_STEPS]++; cost[ISQRT_SQUARES]++; cost[ISQRT_COMPARISONS]++;
        if (square <= normalized) root = candidate;
    }
    m = 2 * (int64_t)root + 1;
    threshold = 3 * n * m * m;
    cost[THRESHOLD_MULTIPLICATIONS] += 4; cost[THRESHOLD_COMPARISONS]++;
    if (sum >= threshold) { root++; cost[ROUND_INCREMENTS]++; }
    return (int8_t)root;
}

/* q18-compatible common fields excluding the old total-variation slots. */
static void common_pack(int8_t view[WINDOW][4], int8_t out[15],
                        uint64_t cost[LAG_COST_FIELDS]) {
    int axis, index, first = -1, last = -1;
    int minimum[3] = {127, 127, 127}, maximum[3] = {-127, -127, -127};
    int64_t count = 0, sum[3] = {0, 0, 0}, absolute[3] = {0, 0, 0};
    int64_t squares[3] = {0, 0, 0};
    for (index = 0; index < WINDOW; ++index) {
        cost[COMMON_READS]++;
        if (view[index][3]) {
            count++; cost[COMMON_ACCUMULATIONS]++;
            if (first < 0) first = index;
            last = index;
            for (axis = 0; axis < 3; ++axis) {
                int value = view[index][axis];
                cost[COMMON_READS]++;
                squares[axis] += (int64_t)value * value;
                sum[axis] += value; absolute[axis] += value < 0 ? -value : value;
                cost[COMMON_ACCUMULATIONS] += 3; cost[COMMON_MULTIPLICATIONS]++;
                cost[COMMON_RANGE_COMPARISONS] += 2;
                if (value < minimum[axis]) minimum[axis] = value;
                if (value > maximum[axis]) maximum[axis] = value;
            }
        }
    }
    for (axis = 0; axis < 3; ++axis) {
        if (count) {
            out[axis] = rounded_div(sum[axis], count, cost, 1);
            out[3 + axis] = rounded_div(absolute[axis], count, cost, 1);
            out[6 + axis] = rounded_div(squares[axis], 127 * count, cost, 1);
            cost[COMMON_MULTIPLICATIONS]++;
            out[9 + axis] = rounded_div((int64_t)maximum[axis] - minimum[axis], 2, cost, 1);
        }
    }
    if (!count) { out[13] = 127; return; }
    out[12] = (int8_t)((127 * count + 50) / 100); cost[COMMON_QUOTIENTS]++; cost[COMMON_MULTIPLICATIONS]++;
    out[13] = (int8_t)((127 * (99 - last) + 49) / 99); cost[COMMON_QUOTIENTS]++; cost[COMMON_MULTIPLICATIONS]++;
    out[14] = (int8_t)((127 * (last - first) + 49) / 99); cost[COMMON_QUOTIENTS]++; cost[COMMON_MULTIPLICATIONS]++;
}

static int pack_record(const unsigned char snapshot[SNAPSHOT_BYTES], int family, int joint_mode,
                       unsigned char payload[JOINT_BYTES],
                       uint64_t final_cost[LAG_COST_FIELDS]) {
    int8_t chronological[WINDOW][4], sorted[WINDOW][4], common[15] = {0}, joint[JOINT_BYTES];
    int8_t crms[5], srms[5], support[5];
    uint64_t old_cost[8], cost[LAG_COST_FIELDS] = {0}; int64_t n;
    static const int lags[5] = {10, 20, 30, 40, 50};
    int index, selected = family == 0 ? 0 : family == 1 ? 1 : 2;
    if (!decode_and_pack(snapshot, chronological, sorted, old_cost)) return 0;
    memcpy(cost, old_cost, sizeof(old_cost)); cost[INPUT_BYTE_READS] = SNAPSHOT_BYTES;
    common_pack(chronological, common, cost);
    for (index = 0; index < 5; ++index) {
        crms[index] = rms_code(chronological, lags[index], &n, cost);
        support[index] = support_code(n, lags[index], cost);
        srms[index] = rms_code(sorted, lags[index], &n, cost);
    }
    memcpy(joint, common, 15); memcpy(joint + 15, crms, 5); memcpy(joint + 20, srms, 5); memcpy(joint + 25, support, 5);
    cost[JOINT_BYTE_STORES] += JOINT_BYTES;
    if (joint_mode) { memcpy(payload, joint, JOINT_BYTES); }
    else {
        memcpy(payload, common, 15); cost[SELECTED_BYTE_STORES] += 15;
        if (selected == 0) { memcpy(payload + 15, crms, 5); cost[SELECTED_BYTE_STORES] += 5; }
        else if (selected == 1) { memcpy(payload + 15, srms, 5); cost[SELECTED_BYTE_STORES] += 5; }
        else { memset(payload + 15, 0, 5); cost[SELECTED_BYTE_STORES] += 5; cost[BASE_ZERO_STORES] += 5; }
        memcpy(payload + 20, support, 5); cost[SELECTED_BYTE_STORES] += 5;
    }
    memcpy(final_cost, cost, sizeof(cost));
    return 1;
}

int main(int argc, char **argv) {
    FILE *in, *out; unsigned char snapshot[SNAPSHOT_BYTES], payload[JOINT_BYTES];
    uint64_t cost[LAG_COST_FIELDS];
    int status, family = 0, joint_mode, failed = 0;
    if (argc != 3 && argc != 4) return 2;
    if (!strcmp(argv[1], argv[2])) return 2;
    joint_mode = argc == 3;
    if (argc == 4) {
        if (!strcmp(argv[3], "CHRONOLOGICAL")) family = 0;
        else if (!strcmp(argv[3], "SORTED_VALUES")) family = 1;
        else if (!strcmp(argv[3], "BASE_PADDED")) family = 2;
        else return 2;
    }
    in = fopen(argv[1], "rb"); if (!in) return 3;
    out = fopen(argv[2], "wbx"); if (!out) { fclose(in); return 5; }
    while ((status = read_snapshot(in, snapshot)) > 0) {
        size_t payload_bytes = joint_mode ? JOINT_BYTES : SELECTED_BYTES;
        if (!pack_record(snapshot, family, joint_mode, payload, cost) || fwrite(payload, 1, payload_bytes, out) != payload_bytes || !write_u64s(out, cost)) { failed = 1; break; }
    }
    if (status < 0 || ferror(in)) failed = 1;
    if (fclose(in)) failed = 1;
    if (fclose(out)) failed = 1;
    return failed ? 6 : 0;
}
