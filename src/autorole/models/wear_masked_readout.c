/* SOURCEVALIDITY-masked WEAR readout: OBS=1, RESET=2, ATTEMPT=4. */
#define main autorole_masked_frontend_entry
#include "wear_frontend.c"
#undef main

int main(int argc, char **argv) {
    FILE *in, *out, *tail;
    Frontend state;
    unsigned char record[4];
    size_t got;
    uint64_t rows = 0, readouts = 0, attempts = 0, invalid_attempts = 0;
    unsigned episode_ticks = 0;
    int failed = 0, full, index;
    if (argc != 5 || (strcmp(argv[4], "FULL") && strcmp(argv[4], "CHEAP"))) return 2;
    full = !strcmp(argv[4], "FULL");
    in = fopen(argv[1], "rb"); if (!in) return 3;
    out = fopen(argv[2], "wbx"); if (!out) { fclose(in); return 5; }
    tail = fopen(argv[3], "wbx"); if (!tail) { fclose(in); fclose(out); return 5; }
    initialize(&state);
    while ((got = fread(record, 1, 4, in)) != 0) {
        unsigned local = (unsigned)(rows % 10000);
        unsigned scheduled = (full || local % 10 == 9 ? 4U : 0U) | (local == 0 ? 2U : 0U);
        unsigned core = record[0] & 3U;
        unsigned char core_record[4] = {(unsigned char)core, record[1], record[2], record[3]};
        if (got != 4 || (record[0] & ~7U) || ((record[0] & ~1U) != scheduled) ||
            ((record[0] & 1U) && !(record[0] & 4U)) || ((record[0] & 1U) &&
             (record[1] == 128U || record[2] == 128U || record[3] == 128U)) ||
            !valid_record(core_record, &episode_ticks)) { failed = 1; break; }
        if (record[0] & 4U) { attempts++; if (!(record[0] & 1U)) invalid_attempts++; }
        step(&state, core, record + 1); rows++;
        if (local >= 99 && (local - 99) % 50 == 0) {
            if (!write_record(out, &state)) { failed = 1; break; }
            readouts++;
        }
    }
    if (ferror(in)) failed = 1;
    for (index = 0; index < 6; index++) if (!write_u64_le(tail, state.cost[index])) failed = 1;
    if (!write_u64_le(tail, rows) || !write_u64_le(tail, readouts) ||
        !write_u64_le(tail, attempts) || !write_u64_le(tail, invalid_attempts)) failed = 1;
    if (fclose(in)) failed = 1;
    if (fclose(out)) failed = 1;
    if (fclose(tail)) failed = 1;
    return failed ? 6 : 0;
}
