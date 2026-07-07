/**
 * @file swarmsense_cw_gossip.c
 * @brief CW-Gossip protocol encode/decode implementation
 */

#include "swarmsense_cw_gossip.h"
#include <string.h>

/* CRC-16-CCITT polynomial */
#define CRC16_POLY 0x1021
#define CRC16_INIT 0xFFFF

uint16_t cw_gossip_crc16(const uint8_t* data, size_t len)
{
    uint16_t crc = CRC16_INIT;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (int j = 0; j < 8; j++) {
            if (crc & 0x8000) {
                crc = (crc << 1) ^ CRC16_POLY;
            } else {
                crc <<= 1;
            }
        }
    }
    return crc;
}

int encode_cw_gossip_msg(const cw_gossip_msg_t* msg, uint8_t* buf, size_t buf_size)
{
    if (!msg || !buf || buf_size < sizeof(cw_gossip_msg_t)) {
        return -1;
    }

    size_t offset = 0;

    /* version */
    buf[offset++] = msg->version;

    /* node_id */
    buf[offset++] = msg->node_id;

    /* seq (little-endian) */
    buf[offset++] = (uint8_t)(msg->seq & 0xFF);
    buf[offset++] = (uint8_t)((msg->seq >> 8) & 0xFF);

    /* label */
    buf[offset++] = msg->label;

    /* confidence_q (little-endian int16) */
    buf[offset++] = (uint8_t)(msg->confidence_q & 0xFF);
    buf[offset++] = (uint8_t)((msg->confidence_q >> 8) & 0xFF);

    /* margin_q (little-endian int16) */
    buf[offset++] = (uint8_t)(msg->margin_q & 0xFF);
    buf[offset++] = (uint8_t)((msg->margin_q >> 8) & 0xFF);

    /* weight */
    buf[offset++] = msg->weight;

    /* flags */
    buf[offset++] = msg->flags;

    /* Calculate CRC over everything except the crc16 field itself (last 2 bytes) */
    uint16_t crc = cw_gossip_crc16(buf, offset);
    buf[offset++] = (uint8_t)(crc & 0xFF);
    buf[offset++] = (uint8_t)((crc >> 8) & 0xFF);

    /* Store calculated CRC in msg for verification (decode side) */
    /* Note: We don't modify msg, just write to buffer */

    return (int)offset;
}

int decode_cw_gossip_msg(cw_gossip_msg_t* msg, const uint8_t* buf, size_t buf_len)
{
    if (!msg || !buf || buf_len < sizeof(cw_gossip_msg_t)) {
        return -1;
    }

    /* Reconstruct message from buffer */
    size_t offset = 0;

    /* version */
    uint8_t version = buf[offset++];
    if (version != CW_GOSSIP_MSG_VERSION) {
        return -1;  /* Invalid version */
    }
    msg->version = version;

    /* node_id */
    msg->node_id = buf[offset++];

    /* seq (little-endian) */
    msg->seq = (uint16_t)(buf[offset] | (buf[offset + 1] << 8));
    offset += 2;

    /* label */
    msg->label = buf[offset++];

    /* confidence_q (little-endian int16) */
    msg->confidence_q = (int16_t)(buf[offset] | (buf[offset + 1] << 8));
    offset += 2;

    /* margin_q (little-endian int16) */
    msg->margin_q = (int16_t)(buf[offset] | (buf[offset + 1] << 8));
    offset += 2;

    /* weight */
    msg->weight = buf[offset++];

    /* flags */
    msg->flags = buf[offset++];

    /* crc16 (little-endian) */
    uint16_t stored_crc = (uint16_t)(buf[offset] | (buf[offset + 1] << 8));

    /* Verify CRC: calculate over everything except the crc16 field itself */
    uint16_t calculated_crc = cw_gossip_crc16(buf, offset);

    if (stored_crc != calculated_crc) {
        return -1;  /* CRC mismatch */
    }

    msg->crc16 = stored_crc;

    return 0;
}

size_t cw_gossip_msg_size(void)
{
    return sizeof(cw_gossip_msg_t);
}