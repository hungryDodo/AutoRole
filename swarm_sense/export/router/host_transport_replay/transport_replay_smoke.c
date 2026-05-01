/* transport_replay_smoke.c - Host-side multi-node replay smoke test */
/* Standalone - no ESP-IDF, no Wi-Fi, no malloc */

#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>

/* ========== REPLICATED ROUTER LOGIC (from margin_router_v2) ========== */
#define ROUTER_SCALE 1024

typedef struct {
    uint8_t node_id;
    uint8_t predicted_label;
    int16_t confidence_q;
    int16_t margin_q;
    uint16_t seq_id;
    uint32_t timestamp_ms;
} router_msg_t;

typedef struct {
    int16_t threshold_q;
    uint8_t num_nodes;
    uint8_t fallback_policy;
} router_config_t;

static void router_init_default(router_config_t* cfg) {
    cfg->threshold_q = 307;  /* 0.3 * 1024 */
    cfg->num_nodes = 3;
    cfg->fallback_policy = 0;
}

static int router_validate_msg(const router_msg_t* msg) {
    if (msg == NULL) return -1;
    if (msg->node_id >= 3) return -1;
    return 0;
}

static int router_select_specialist(const router_msg_t* msgs, int num_nodes, const router_config_t* cfg) {
    int best_node = -1;
    int best_margin = -32768;
    int has_threshold_node = 0;

    for (int i = 0; i < num_nodes; i++) {
        if (router_validate_msg(&msgs[i]) != 0) continue;
        if (msgs[i].margin_q >= cfg->threshold_q) {
            if (msgs[i].margin_q > best_margin) {
                best_margin = msgs[i].margin_q;
                best_node = msgs[i].node_id;
                has_threshold_node = 1;
            }
        }
    }

    if (!has_threshold_node) {
        /* Fallback: highest confidence */
        int best_conf = -32768;
        for (int i = 0; i < num_nodes; i++) {
            if (router_validate_msg(&msgs[i]) != 0) continue;
            if (msgs[i].confidence_q > best_conf) {
                best_conf = msgs[i].confidence_q;
                best_node = msgs[i].node_id;
            }
        }
    }

    return best_node;
}

/* ========== REPLICATED PROTOCOL LOGIC (12-byte encode/decode) ========== */
#define PROTOCOL_MSG_SIZE 12

static int protocol_encode(const router_msg_t* msg, uint8_t* buf, size_t buf_size) {
    if (buf_size < PROTOCOL_MSG_SIZE) return -1;
    buf[0] = msg->node_id;
    buf[1] = msg->predicted_label;
    buf[2] = (uint8_t)(msg->confidence_q & 0xFF);
    buf[3] = (uint8_t)((msg->confidence_q >> 8) & 0xFF);
    buf[4] = (uint8_t)(msg->margin_q & 0xFF);
    buf[5] = (uint8_t)((msg->margin_q >> 8) & 0xFF);
    buf[6] = (uint8_t)(msg->seq_id & 0xFF);
    buf[7] = (uint8_t)((msg->seq_id >> 8) & 0xFF);
    buf[8] = (uint8_t)(msg->timestamp_ms & 0xFF);
    buf[9] = (uint8_t)((msg->timestamp_ms >> 8) & 0xFF);
    buf[10] = (uint8_t)((msg->timestamp_ms >> 16) & 0xFF);
    buf[11] = (uint8_t)((msg->timestamp_ms >> 24) & 0xFF);
    return PROTOCOL_MSG_SIZE;
}

static int protocol_decode(router_msg_t* msg, const uint8_t* buf, size_t buf_len) {
    if (buf_len < PROTOCOL_MSG_SIZE) return -1;
    msg->node_id = buf[0];
    msg->predicted_label = buf[1];
    msg->confidence_q = (int16_t)(buf[2] | (buf[3] << 8));
    msg->margin_q = (int16_t)(buf[4] | (buf[5] << 8));
    msg->seq_id = (uint16_t)(buf[6] | (buf[7] << 8));
    msg->timestamp_ms = (uint32_t)(buf[8] | (buf[9] << 8) | (buf[10] << 16) | (buf[11] << 24));
    return 0;
}

/* ========== REPLICATED MOCK TRANSPORT ========== */
#define QUEUE_SIZE 8
#define MAX_PAYLOAD 64

typedef struct {
    uint8_t data[MAX_PAYLOAD];
    uint16_t len;
    uint8_t valid;
} msg_slot_t;

typedef struct {
    msg_slot_t queue[QUEUE_SIZE];
    uint8_t head;
    uint8_t tail;
    uint8_t count;
    uint32_t sent_count;
    uint32_t recv_count;
    uint32_t dropped_count;
    uint32_t bytes_sent;
    uint32_t bytes_recv;
} mock_transport_t;

static void transport_init(mock_transport_t* t) {
    memset(t, 0, sizeof(*t));
}

static int transport_send(mock_transport_t* t, const uint8_t* data, size_t len) {
    if (len > MAX_PAYLOAD) return -1;
    if (t->count >= QUEUE_SIZE) {
        t->dropped_count++;
        t->head = (t->head + 1) % QUEUE_SIZE;
        t->count--;
    }
    msg_slot_t* slot = &t->queue[t->tail];
    memcpy(slot->data, data, len);
    slot->len = (uint16_t)len;
    slot->valid = 1;
    t->tail = (t->tail + 1) % QUEUE_SIZE;
    t->count++;
    t->sent_count++;
    t->bytes_sent += (uint32_t)len;
    return 0;
}

static int transport_recv(mock_transport_t* t, uint8_t* out, size_t max_len, size_t* out_len) {
    if (t->count == 0) return -1;
    msg_slot_t* slot = &t->queue[t->head];
    if (slot->len > max_len) return -1;
    memcpy(out, slot->data, slot->len);
    *out_len = slot->len;
    slot->valid = 0;
    t->head = (t->head + 1) % QUEUE_SIZE;
    t->count--;
    t->recv_count++;
    t->bytes_recv += (uint32_t)slot->len;
    return 0;
}

/* ========== SYNTHETIC NODE DATA ========== */
static const router_msg_t s_node_msgs[3] = {
    { .node_id = 0, .predicted_label = 5, .confidence_q = 800, .margin_q = 512, .seq_id = 1, .timestamp_ms = 1000 },
    { .node_id = 1, .predicted_label = 3, .confidence_q = 950, .margin_q = 150, .seq_id = 1, .timestamp_ms = 1001 },
    { .node_id = 2, .predicted_label = 7, .confidence_q = 700, .margin_q = 300, .seq_id = 1, .timestamp_ms = 1002 },
};

int main(void) {
    printf("\n=== Host Transport Replay Smoke ===\n");

    /* Init transport */
    mock_transport_t transport;
    transport_init(&transport);

    /* Encode and send all 3 node messages */
    printf("Sending 3 node messages via mock transport...\n");
    int total_bytes = 0;
    for (int i = 0; i < 3; i++) {
        uint8_t buf[PROTOCOL_MSG_SIZE];
        int len = protocol_encode(&s_node_msgs[i], buf, sizeof(buf));
        int rv = transport_send(&transport, buf, len);
        printf("  Node %d: encoded %d bytes, send rv=%d\n", s_node_msgs[i].node_id, len, rv);
        total_bytes += len;
    }
    printf("Total bytes sent: %d\n", total_bytes);

    /* Recv all 3 messages */
    printf("\nReceiving messages...\n");
    router_msg_t recv_msgs[3];
    int recv_count = 0;
    for (int i = 0; i < 3; i++) {
        uint8_t buf[MAX_PAYLOAD];
        size_t len = 0;
        int rv = transport_recv(&transport, buf, sizeof(buf), &len);
        if (rv == 0) {
            rv = protocol_decode(&recv_msgs[recv_count], buf, len);
            if (rv == 0) recv_count++;
            printf("  recv[%d]: decode rv=%d\n", i, rv);
        } else {
            printf("  recv[%d]: queue empty (rv=%d)\n", i, rv);
        }
    }
    printf("Received %d messages\n", recv_count);

    /* Router select */
    printf("\nRouter select specialist...\n");
    router_config_t cfg;
    router_init_default(&cfg);
    int selected = router_select_specialist(recv_msgs, recv_count, &cfg);
    printf("Selected node: %d\n", selected);

    /* Stats */
    printf("\nTransport stats:\n");
    printf("  sent_count=%u recv_count=%u dropped_count=%u\n",
           transport.sent_count, transport.recv_count, transport.dropped_count);
    printf("  bytes_sent=%u bytes_recv=%u\n",
           transport.bytes_sent, transport.bytes_recv);

    /* Verify */
    int pass = 1;
    if (selected != 0) { printf("FAIL: expected node 0, got %d\n", selected); pass = 0; }
    if (total_bytes != 36) { printf("FAIL: expected 36 bytes, got %d\n", total_bytes); pass = 0; }
    if (transport.sent_count != 3) { printf("FAIL: expected 3 sent, got %u\n", transport.sent_count); pass = 0; }
    if (transport.recv_count != 3) { printf("FAIL: expected 3 recv, got %u\n", transport.recv_count); pass = 0; }

    if (pass) {
        printf("\nRESULT: PASS\n");
        printf("  selected_node=%d (margin=512 >= threshold=307)\n", selected);
        printf("  3 messages * 12 bytes = 36 bytes total\n");
        printf("\n=== ALL TESTS PASSED ===\n");
        return 0;
    } else {
        printf("\nRESULT: FAIL\n");
        return 1;
    }
}