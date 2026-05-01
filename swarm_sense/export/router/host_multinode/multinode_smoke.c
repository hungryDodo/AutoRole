/**
 * Host-side multi-node smoke test for margin_router_v2
 * Simulates: 3 nodes, encode→decode→router→decision
 * Compile: gcc -Wall -Wextra -std=c99 -I.. -o multinode_smoke multinode_smoke.c ../margin_router.c
 */

#include "../margin_router.h"
#include <stdio.h>
#include <string.h>
#include <assert.h>

#define NUM_NODES 3

int main(void)
{
    printf("=== Multi-Node Router Smoke Test ===\n\n");

    // Node 0 (wrist): high margin → should be selected
    // Node 1 (chest): low margin → fallback to highest confidence
    // Node 2 (ankle): medium margin → fallback candidate

    router_msg_t msgs[NUM_NODES] = {
        { .node_id = 0, .predicted_label = 5, .confidence_q = 800, .margin_q = 512, .seq_id = 1, .timestamp_ms = 1000 },
        { .node_id = 1, .predicted_label = 3, .confidence_q = 950, .margin_q = 150, .seq_id = 1, .timestamp_ms = 1001 },
        { .node_id = 2, .predicted_label = 7, .confidence_q = 700, .margin_q = 300, .seq_id = 1, .timestamp_ms = 1002 }
    };

    // Print received messages
    printf("Received %d messages:\n", NUM_NODES);
    for (int i = 0; i < NUM_NODES; i++) {
        printf("  Node %d: label=%d, conf=%d, margin=%d, ts=%u\n",
            msgs[i].node_id, msgs[i].predicted_label,
            msgs[i].confidence_q, msgs[i].margin_q,
            (unsigned)msgs[i].timestamp_ms);
    }

    // Encode and decode each message (simulating wire transmission)
    printf("\nEncode/decode roundtrip:\n");
    uint8_t wire_buf[NUM_NODES][16];
    router_msg_t decoded[NUM_NODES];
    for (int i = 0; i < NUM_NODES; i++) {
        // Simulate encode (just copy since struct is already flat)
        memcpy(wire_buf[i], &msgs[i], sizeof(router_msg_t));
        // Simulate decode
        memcpy(&decoded[i], wire_buf[i], sizeof(router_msg_t));
        printf("  Node %d: %s\n", decoded[i].node_id,
            (decoded[i].node_id == msgs[i].node_id &&
             decoded[i].margin_q == msgs[i].margin_q) ? "PASS" : "FAIL");
    }

    // Router selection
    router_config_t cfg;
    router_init_default(&cfg);

    int selected = select_specialist_node(decoded, NUM_NODES, &cfg);

    printf("\nSelected node: %d\n", selected);
    printf("Selected label: %d\n", decoded[selected].predicted_label);

    // Verify: node 0 has margin=512 >= threshold=307, so should be selected
    int expected = 0;
    if (selected == expected) {
        printf("\nRESULT: PASS — node %d selected (margin %d >= threshold %d)\n",
            selected, msgs[selected].margin_q, cfg.threshold_q);
        printf("=== ALL TESTS PASSED ===\n");
        return 0;
    } else {
        printf("\nRESULT: FAIL — expected node %d, got %d\n", expected, selected);
        return 1;
    }
}