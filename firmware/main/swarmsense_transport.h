#ifndef SWARMSENSE_TRANSPORT_H
#define SWARMSENSE_TRANSPORT_H

#include <stdint.h>

typedef struct __attribute__((packed)) {
    uint16_t sender_id;           // 2B
    uint32_t timestamp_ms;        // 4B
    uint8_t  current_role;        // 1B (autorole_role_t)
    uint16_t role_confidence_fp16;// 2B (float16)
    uint16_t class_probs_fp16[6]; // 12B (float16 × 6, K=6 classes)
    uint16_t class_conf_fp16;     // 2B (float16)
    uint8_t  hmac_truncated[8];   // 8B
} gossip_message_t;

static_assert(sizeof(gossip_message_t) == 31, "gossip_message_t must be exactly 31 bytes");

#endif // SWARMSENSE_TRANSPORT_H