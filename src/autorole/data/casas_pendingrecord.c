/* Bounded pending-record CASAS kernel.  This is a new fork of the qualified
 * queue-ring implementation: diagnostic job counters are host-output scratch,
 * never deployment-persistent state.  stdin is [on,off] u16 LE for 31 nodes. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef PENDING_RULE
#define PENDING_RULE 0
#endif
#ifndef SOURCE_TICK_OFFSET
#define SOURCE_TICK_OFFSET 0u
#endif

#if PENDING_RULE < 0 || PENDING_RULE > 2
#error "PENDING_RULE must be 0 (LIFO), 1 (newest ON), or 2 (newest OFF)"
#endif

#define NODES 31u
#define WINDOW 30u
#define PENDING_MASK ((1u << WINDOW) - 1u)

typedef struct {
    uint16_t current_on, current_off;
    uint16_t ring_on[WINDOW], ring_off[WINDOW];
    uint32_t sum_on, sum_off;
    uint8_t age_on, age_off, index;
    uint32_t pending;
} node_state;

static node_state nodes[NODES];

static int put8(uint8_t value) { return fputc(value, stdout) != EOF; }
static int put16(uint16_t value) { return put8((uint8_t)value) && put8((uint8_t)(value >> 8)); }
static int put32(uint32_t value) {
    return put8((uint8_t)value) && put8((uint8_t)(value >> 8)) &&
           put8((uint8_t)(value >> 16)) && put8((uint8_t)(value >> 24));
}
static int get16(uint16_t *value) {
    int lo = fgetc(stdin), hi = fgetc(stdin);
    if (lo == EOF && hi == EOF) return 0;
    if (lo == EOF || hi == EOF) return -1;
    *value = (uint16_t)((unsigned)lo | ((unsigned)hi << 8)); return 1;
}
static void bits(uint8_t *packet, unsigned offset, unsigned width, uint32_t value) {
    unsigned bit;
    for (bit = 0; bit < width; ++bit)
        if ((value >> bit) & 1u) packet[(offset + bit) / 8u] |= (uint8_t)(1u << ((offset + bit) % 8u));
}
static unsigned raw_packet(uint8_t *packet, uint8_t node, uint32_t tick, uint16_t on, uint16_t off) {
    unsigned escape = on >= 32u || off >= 32u, bytes = escape ? 9u : 6u;
    memset(packet, 0, bytes); bits(packet, 0, 5, node); bits(packet, 5, 32, tick); bits(packet, 37, 1, escape);
    bits(packet, 38, escape ? 16u : 5u, on); bits(packet, escape ? 54u : 43u, escape ? 16u : 5u, off);
    return bytes;
}
static int expire(uint8_t node, uint32_t source, uint16_t on, uint16_t off, uint32_t delivery) {
    return put8(1) && put8(node) && put32(source) && put16(on) && put16(off) && put32(delivery);
}
/* Type 0 is the old 25-byte header and zero, six, or nine raw bytes, followed
 * by three host-diagnostic scratch bytes: slot tests, content checks, preferred. */
static int job(uint8_t node, uint32_t tick, const node_state *state, const uint8_t *packet, unsigned bytes,
               uint8_t slot_tests, uint8_t content_checks, uint8_t preferred_found) {
    return put8(0) && put8(node) && put32(tick) && put16(state->current_on) && put16(state->current_off) &&
           put8(state->age_on) && put8(state->age_off) && put32(state->sum_on) && put32(state->sum_off) &&
           put32(state->pending) && put8((uint8_t)bytes) && fwrite(packet, 1, bytes, stdout) == bytes &&
           put8(slot_tests) && put8(content_checks) && put8(preferred_found);
}
static int end_record(uint32_t next_tick) {
    uint8_t node, slot;
    if (!put8(2)) return 0;
    for (node = 0; node < NODES; ++node) {
        const node_state *state = &nodes[node];
        if (!put16(state->current_on) || !put16(state->current_off)) return 0;
        for (slot = 0; slot < WINDOW; ++slot) if (!put16(state->ring_on[slot])) return 0;
        for (slot = 0; slot < WINDOW; ++slot) if (!put16(state->ring_off[slot])) return 0;
        if (!put32(state->sum_on) || !put32(state->sum_off) || !put8(state->age_on) || !put8(state->age_off) ||
            !put8(state->index) || !put32(state->pending)) return 0;
    }
    return put32(next_tick);
}
static int layout(void) {
    return printf("{\"node_payload_bytes\":139,\"charged_payload_bytes\":143,\"node_host_bytes\":%u,\"charged_host_bytes\":%u,\"limit_bytes\":247}\n",
                  (unsigned)sizeof(node_state), (unsigned)(sizeof(node_state) + sizeof(uint32_t))) > 0;
}
/* One newest-to-oldest pass.  Empty queues have zero scans; LIFO returns the
 * first pending slot without a content read.  Content rules retain that first
 * pending source as fallback and stop at the newest matching ON/OFF record. */
static int choose(const node_state *state, uint8_t *slot_tests, uint8_t *content_checks, uint8_t *preferred_found) {
    int age, fallback = -1;
    *slot_tests = *content_checks = *preferred_found = 0;
    if (state->pending == 0) return -1;
    for (age = 0; age < (int)WINDOW; ++age) {
        uint8_t slot = (uint8_t)((state->index + WINDOW - (unsigned)age) % WINDOW);
        ++*slot_tests;
        if (!(state->pending & (1u << slot))) continue;
        if (fallback < 0) fallback = age;
#if PENDING_RULE == 0
        return age;
#else
        ++*content_checks;
        if ((PENDING_RULE == 1 && state->ring_on[slot] > 0u) ||
            (PENDING_RULE == 2 && state->ring_off[slot] > 0u)) {
            *preferred_found = 1;
            return age;
        }
#endif
    }
    return fallback;
}
int main(int argc, char **argv) {
    uint32_t relative = 0, tick;
    uint8_t node;
    if (argc == 2 && strcmp(argv[1], "--layout") == 0) return layout() ? 0 : 6;
    if (argc != 1) return 2;
    for (node = 0; node < NODES; ++node) nodes[node].age_on = nodes[node].age_off = WINDOW;
    for (;;) {
        uint16_t on[NODES], off[NODES]; int read, any = 0;
        for (node = 0; node < NODES; ++node) {
            read = get16(&on[node]); if (read == 0 && node == 0) { if (ferror(stdin)) return 3; goto done; }
            if (read != 1 || get16(&off[node]) != 1) return 4;
            any = 1;
        }
        if (!any || (uint64_t)relative + (uint64_t)SOURCE_TICK_OFFSET >= (uint64_t)UINT32_MAX) return 5;
        tick = SOURCE_TICK_OFFSET + relative; ++relative;
        for (node = 0; node < NODES; ++node) {
            node_state *state = &nodes[node]; uint8_t slot = state->index; uint32_t bit = 1u << slot;
            if (state->pending & bit) {
                if (!expire(node, tick - WINDOW, state->ring_on[slot], state->ring_off[slot], tick)) return 6;
            }
            state->pending &= ~bit; state->sum_on -= state->ring_on[slot]; state->sum_off -= state->ring_off[slot];
            state->current_on = on[node]; state->current_off = off[node]; state->ring_on[slot] = on[node]; state->ring_off[slot] = off[node];
            state->sum_on += on[node]; state->sum_off += off[node];
            state->age_on = on[node] ? 0 : (state->age_on < WINDOW ? state->age_on + 1u : WINDOW);
            state->age_off = off[node] ? 0 : (state->age_off < WINDOW ? state->age_off + 1u : WINDOW);
            if (on[node] || off[node]) state->pending |= bit;
            if ((state->pending & ~PENDING_MASK) || state->sum_on > WINDOW * 65535u || state->sum_off > WINDOW * 65535u) return 7;
        }
        { uint8_t first = (uint8_t)((2u * (tick % NODES)) % NODES), second = (uint8_t)((2u * (tick % NODES) + 1u) % NODES), selected[2]; unsigned grant;
          selected[0] = first < second ? first : second; selected[1] = first < second ? second : first;
          for (grant = 0; grant < 2; ++grant) {
              node_state *state = &nodes[selected[grant]]; uint8_t packet[9], slot_tests, content_checks, preferred_found;
              int age = choose(state, &slot_tests, &content_checks, &preferred_found); unsigned bytes = 0;
              if (age >= 0) { uint8_t source_slot = (uint8_t)((state->index + WINDOW - (unsigned)age) % WINDOW); uint32_t source = tick - (unsigned)age;
                  bytes = raw_packet(packet, selected[grant], source, state->ring_on[source_slot], state->ring_off[source_slot]); state->pending &= ~(1u << source_slot); }
              if (!job(selected[grant], tick, state, packet, bytes, slot_tests, content_checks, preferred_found)) return 6;
          }
        }
        for (node = 0; node < NODES; ++node) nodes[node].index = (uint8_t)((nodes[node].index + 1u) % WINDOW);
    }
done:
    return end_record(SOURCE_TICK_OFFSET + relative) ? 0 : 6;
}
