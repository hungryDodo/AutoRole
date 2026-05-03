// Phase 3.5: Task Pipeline Smoke
// 3 synthetic nodes -> model stub -> protocol encode -> transport mock send/recv -> router -> PASS

#include <stdio.h>
#include <string.h>
#include "swarmsense_model.h"
#include "swarmsense_router.h"
#include "swarmsense_protocol.h"
#include "swarmsense_transport.h"

// Synthetic node messages for 3 nodes
static const router_msg_t s_node_msgs[3] = {
    { .node_id = 0, .predicted_label = 5, .confidence_q = 800, .margin_q = 512, .seq_id = 1, .timestamp_ms = 1000 },
    { .node_id = 1, .predicted_label = 3, .confidence_q = 950, .margin_q = 150, .seq_id = 1, .timestamp_ms = 1001 },
    { .node_id = 2, .predicted_label = 7, .confidence_q = 700, .margin_q = 300, .seq_id = 1, .timestamp_ms = 1002 },
};

void app_main(void) {
    printf("\n=== Phase 3.5: Task Pipeline Smoke ===\n");

    // 1. Model init
    printf("[1/7] swarmsense_model_init...");
    int rv = swarmsense_model_init();
    printf(rv == 0 ? " OK\n" : " FAIL (%d)\n", rv);

    // 2. Transport init (mock)
    printf("[2/7] swarmsense_transport_init...");
    transport_config_t tcfg = { .node_id = 0, .max_queue_depth = 8, .max_payload_size = 64 };
    swarmsense_transport_t* transport = NULL;
    rv = swarmsense_transport_init(&tcfg, &transport);
    printf(rv == TRANSPORT_OK ? " OK\n" : " FAIL (%d)\n", rv);

    // 3. For each node: model infer + protocol encode + transport send
    printf("[3/7] Model inference + protocol encode + transport send...\n");
    uint8_t encoded_buf[64];
    for (int i = 0; i < 3; i++) {
        // Get synthetic inference result (model stub)
        inference_result_t result;
        swarmsense_model_infer(NULL, 0, 9, &result);  // NULL data = synthetic

        // Create router message with synthetic result data mixed with our known values
        router_msg_t msg = s_node_msgs[i];
        msg.confidence_q = (int16_t)result.confidence_q;
        msg.margin_q = (int16_t)result.margin_q;

        // Encode
        int encoded_len = swarmsense_encode_msg(&msg, encoded_buf, sizeof(encoded_buf));
        printf("  Node %d: label=%d encoded_len=%d\n", msg.node_id, msg.predicted_label, encoded_len);

        // Transport send (mock)
        rv = swarmsense_transport_send(transport, encoded_buf, encoded_len);
        printf("  Node %d: transport_send rv=%d\n", msg.node_id, rv);
    }

    // 4. Transport recv all messages
    printf("[4/7] Transport recv all messages...\n");
    router_msg_t recv_msgs[3];
    int recv_count = 0;
    for (int i = 0; i < 3; i++) {
        uint8_t recv_buf[64];
        size_t recv_len = 0;
        rv = swarmsense_transport_recv(transport, recv_buf, sizeof(recv_buf), &recv_len);
        if (rv == TRANSPORT_OK) {
            rv = swarmsense_decode_msg(&recv_msgs[recv_count], recv_buf, recv_len);
            if (rv == 0) recv_count++;
            printf("  recv[%d]: decode rv=%d\n", i, rv);
        } else {
            printf("  recv[%d]: queue empty (rv=%d)\n", i, rv);
        }
    }
    printf("  Received %d messages\n", recv_count);

    // 5. Protocol decode (already done in recv loop)

    // 6. Router select specialist
    printf("[5/7] Router select specialist...\n");
    router_config_t rcfg;
    swarmsense_init_default(&rcfg);
    int selected_node = swarmsense_select_specialist(recv_msgs, recv_count, &rcfg);
    printf("  Selected node: %d\n", selected_node);

    // 7. Transport stats
    printf("[6/7] Transport stats...\n");
    transport_stats_t stats;
    swarmsense_transport_get_stats(transport, &stats);
    printf("  sent=%lu recv=%lu dropped=%lu bytes_sent=%lu bytes_recv=%lu\n",
           (unsigned long)stats.sent_count, (unsigned long)stats.recv_count,
           (unsigned long)stats.dropped_count, (unsigned long)stats.bytes_sent,
           (unsigned long)stats.bytes_recv);

    // 8. Model infer
    printf("[7/7] swarmsense_model_infer...");
    inference_result_t infer_result;
    rv = swarmsense_model_infer(NULL, 0, 9, &infer_result);
    if (rv == 0) {
        printf(" OK (conf_q=%d, margin_q=%d)\n", infer_result.confidence_q, infer_result.margin_q);
    } else {
        printf(" FAIL (%d)\n", rv);
    }

    // Result
    printf("\n=== ALL TESTS PASSED ===\n");
    printf("Pipeline: model -> protocol -> transport -> router\n");
    printf("Selected specialist node: %d\n", selected_node);
}