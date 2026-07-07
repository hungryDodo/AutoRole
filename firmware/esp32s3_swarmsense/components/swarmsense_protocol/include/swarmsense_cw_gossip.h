/**
 * @file swarmsense_cw_gossip.h
 * @brief CW-Gossip protocol for ESP-NOW transport
 * @version 1.0
 *
 * Compact gossip message format for cross-node consensus over ESP-NOW.
 * Target size: <= 64 bytes, hard limit: <= 250 bytes.
 */

#ifndef SWARMSENSE_CW_GOSSIP_H
#define SWARMSENSE_CW_GOSSIP_H

#include <stdint.h>

/** Protocol version */
#define CW_GOSSIP_MSG_VERSION 1

/** Target max payload size (64 bytes) */
#define CW_GOSSIP_MSG_SIZE_MAX 64

/** Hard limit for ESP-NOW payload */
#define CW_GOSSIP_MSG_SIZE_HARD_LIMIT 250

/**
 * @brief CW-Gossip message structure
 *
 * Compact format for ESP-NOW transport. All multi-byte fields are little-endian.
 * Total size: 13 bytes
 *
 * Layout:
 *   [0]   version     - uint8_t  (protocol version)
 *   [1]   node_id     - uint8_t  (sender node identifier)
 *   [2-3] seq         - uint16_t (sequence number)
 *   [4]   label       - uint8_t  (predicted label)
 *   [5-6] confidence_q- int16_t   (confidence, scale=1024)
 *   [7-8] margin_q    - int16_t   (margin, scale=1024)
 *   [9]   weight      - uint8_t  (trust weight 0-255)
 *   [10]  flags       - uint8_t  (control flags)
 *   [11-12] crc16     - uint16_t (CRC-16 checksum)
 */
typedef struct __attribute__((packed)) {
    uint8_t  version;        /**< Protocol version (must be 1) */
    uint8_t  node_id;        /**< Sender node identifier (0-2) */
    uint16_t seq;            /**< Sequence number for deduplication */
    uint8_t  label;          /**< Predicted label (argmax) */
    int16_t  confidence_q;   /**< Confidence as int16 (scale=1024) */
    int16_t  margin_q;       /**< Margin as int16 (scale=1024) */
    uint8_t  weight;         /**< Trust weight (0-255) */
    uint8_t  flags;          /**< Control flags */
    uint16_t crc16;          /**< CRC-16 checksum (CRC-16-CCITT, initial=0xFFFF) */
} cw_gossip_msg_t;

/* Static assertion to verify struct size at compile time */
_Static_assert(sizeof(cw_gossip_msg_t) <= CW_GOSSIP_MSG_SIZE_MAX,
                "cw_gossip_msg_t exceeds 64 byte target");

_Static_assert(sizeof(cw_gossip_msg_t) <= CW_GOSSIP_MSG_SIZE_HARD_LIMIT,
                "cw_gossip_msg_t exceeds 250 byte hard limit");

/**
 * @brief Encode CW-Gossip message to byte buffer
 *
 * @param msg    Pointer to message to encode
 * @param buf    Output buffer (must be at least CW_GOSSIP_MSG_SIZE_MAX bytes)
 * @param buf_size Size of output buffer
 * @return Number of bytes written, or -1 on error
 */
int encode_cw_gossip_msg(const cw_gossip_msg_t* msg, uint8_t* buf, size_t buf_size);

/**
 * @brief Decode CW-Gossip message from byte buffer
 *
 * @param msg    Output message structure (must be at least sizeof(cw_gossip_msg_t))
 * @param buf    Input buffer
 * @param buf_len Length of input buffer
 * @return 0 on success, -1 on error (invalid version, crc mismatch, or buffer too small)
 */
int decode_cw_gossip_msg(cw_gossip_msg_t* msg, const uint8_t* buf, size_t buf_len);

/**
 * @brief Get the encoded message size in bytes
 * @return Size of encoded message (13 bytes)
 */
size_t cw_gossip_msg_size(void);

/**
 * @brief Calculate CRC-16 checksum
 *
 * Uses CRC-16-CCITT (polynomial 0x1021, initial 0xFFFF).
 * Excludes the crc16 field itself from calculation.
 *
 * @param data   Data to checksum
 * @param len    Length of data in bytes
 * @return CRC-16 checksum
 */
uint16_t cw_gossip_crc16(const uint8_t* data, size_t len);

#endif /* SWARMSENSE_CW_GOSSIP_H */