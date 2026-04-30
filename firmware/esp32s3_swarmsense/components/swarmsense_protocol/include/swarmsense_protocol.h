#ifndef SWARMSENSE_PROTOCOL_H
#define SWARMSENSE_PROTOCOL_H

#include <stdint.h>
#include <stddef.h>

/**
 * @brief Encode a router message to byte buffer
 * @param msg Source message
 * @param buf Output buffer
 * @param buf_size Buffer size (must be >= 12)
 * @return bytes written, or -1 on error
 */
int swarmsense_encode_msg(const void* msg, uint8_t* buf, size_t buf_size);

/**
 * @brief Decode a router message from byte buffer
 * @param msg Output message
 * @param buf Input buffer
 * @param buf_len Bytes available
 * @return 0 on success, -1 on error
 */
int swarmsense_decode_msg(void* msg, const uint8_t* buf, size_t buf_len);

/**
 * @brief Get encoded message size
 * @return message size in bytes
 */
size_t swarmsense_msg_size(void);

#endif /* SWARMSENSE_PROTOCOL_H */