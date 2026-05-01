/**
 * @file swarmsense_protocol.c
 * @brief Metadata message encode/decode for 12-byte protocol
 */

#include "swarmsense_protocol.h"
#include "swarmsense_router.h"
#include <string.h>

int swarmsense_encode_msg(const void* msg, uint8_t* buf, size_t buf_size)
{
    if (!msg || !buf || buf_size < 12) {
        return -1;
    }

    const router_msg_t* m = (const router_msg_t*)msg;
    size_t offset = 0;

    buf[offset++] = m->node_id;
    buf[offset++] = m->predicted_label;

    /* little-endian int16 */
    buf[offset++] = (uint8_t)(m->confidence_q & 0xFF);
    buf[offset++] = (uint8_t)((m->confidence_q >> 8) & 0xFF);

    buf[offset++] = (uint8_t)(m->margin_q & 0xFF);
    buf[offset++] = (uint8_t)((m->margin_q >> 8) & 0xFF);

    /* little-endian uint16 */
    buf[offset++] = (uint8_t)(m->seq_id & 0xFF);
    buf[offset++] = (uint8_t)((m->seq_id >> 8) & 0xFF);

    /* little-endian uint32 */
    buf[offset++] = (uint8_t)(m->timestamp_ms & 0xFF);
    buf[offset++] = (uint8_t)((m->timestamp_ms >> 8) & 0xFF);
    buf[offset++] = (uint8_t)((m->timestamp_ms >> 16) & 0xFF);
    buf[offset++] = (uint8_t)((m->timestamp_ms >> 24) & 0xFF);

    return (int)offset;
}

int swarmsense_decode_msg(void* msg, const uint8_t* buf, size_t buf_len)
{
    if (!msg || !buf || buf_len < 12) {
        return -1;
    }

    router_msg_t* m = (router_msg_t*)msg;
    size_t offset = 0;

    m->node_id = buf[offset++];
    m->predicted_label = buf[offset++];

    m->confidence_q = (int16_t)(buf[offset] | (buf[offset + 1] << 8));
    offset += 2;

    m->margin_q = (int16_t)(buf[offset] | (buf[offset + 1] << 8));
    offset += 2;

    m->seq_id = (uint16_t)(buf[offset] | (buf[offset + 1] << 8));
    offset += 2;

    m->timestamp_ms = (uint32_t)buf[offset]
                    | ((uint32_t)buf[offset + 1] << 8)
                    | ((uint32_t)buf[offset + 2] << 16)
                    | ((uint32_t)buf[offset + 3] << 24);

    return 0;
}

size_t swarmsense_msg_size(void)
{
    return 12;
}
