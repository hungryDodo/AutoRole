/**
 * @file swarmsense_udp_replay.h
 * @brief UDP replay receiver for packet injection from PC
 *
 * NOT board-proven in this phase.
 */

#ifndef SWARMSENSE_UDP_REPLAY_H
#define SWARMSENSE_UDP_REPLAY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initialize UDP replay receiver
 * @param port UDP port to bind
 * @return 0 on success, -1 on error
 *
 * Creates UDP socket, binds to specified port, and prepares for receive.
 */
int swarmsense_udp_replay_init(uint16_t port);

/**
 * @brief Receive a fixed-size window packet (blocking)
 * @param buf Output buffer for float32 samples (shape 1,100,27 = 2700 floats)
 * @param n_samples On input: max samples to write. On output: actual samples written
 * @return 0 on success, -1 on error
 *
 * Packet format:
 *   bytes 0-3:   seq (uint32_t, little-endian)
 *   bytes 4-7:   window_id (uint32_t, little-endian)
 *   bytes 8+:     float32 data [window_id * 2700]
 */
int swarmsense_udp_replay_recv(float* buf, size_t* n_samples);

#ifdef __cplusplus
}
#endif

#endif /* SWARMSENSE_UDP_REPLAY_H */