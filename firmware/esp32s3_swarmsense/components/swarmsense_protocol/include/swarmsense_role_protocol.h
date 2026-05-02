/**
 * @file swarmsense_role_protocol.h
 * @brief CW-Gossip-Role protocol for distributed role auction
 * @version 1.0
 *
 * Two-round role auction protocol for distributed specialist role assignment.
 *
 * Protocol:
 *   Round 0: Nodes broadcast role claims + bid (confidence/quality metric)
 *   Round 1: Nodes submit updated bids based on competitors
 *   Round 2: Deterministic winner selection
 *
 * Designed for ESP-NOW 250-byte payload with 16-byte role message.
 */

#ifndef SWARMSENSE_ROLE_PROTOCOL_H
#define SWARMSENSE_ROLE_PROTOCOL_H

#include <stdint.h>
#include <stddef.h>

/* Protocol constants */
#define ROLE_PROTOCOL_MSG_SIZE 16  /* bytes */
#define ROLE_MAX_ROLES 3           /* wrist, chest, ankle */
#define ROLE_AUCTION_ROUNDS 3      /* round 0, 1, 2 */

/**
 * @brief Protocol states for role auction state machine
 */
typedef enum {
    AUCTION_ROUND_0 = 0,   /**< Initial broadcast round */
    AUCTION_ROUND_1 = 1,   /**< Updated bid round */
    AUCTION_ROUND_2 = 2,   /**< Winner determination round */
    AUCTION_DECIDED = 3,   /**< Auction complete */
} role_auction_state_t;

/**
 * @brief Role message for distributed role auction
 *
 * 16-byte message structure for ESP-NOW transmission.
 * All fields are little-endian.
 *
 * Format:
 *   [0]: node_id (uint8)
 *   [1]: role_claim (uint8)
 *   [2-5]: role_bid (float32, little-endian)
 *   [6]: auction_round (uint8, 0/1/2)
 *   [7-15]: padding (reserved for future use)
 */
typedef struct {
    uint8_t  node_id;          /**< Specialist node identifier (0-2) */
    uint8_t  role_claim;       /**< Role this node is offering (0=wrist, 1=chest, 2=ankle) */
    float    role_bid;         /**< Confidence/quality metric (higher = better) */
    uint8_t  auction_round;    /**< Current auction round (0, 1, or 2) */
} role_msg_t;

/**
 * @brief Initialize role message to zero state
 * @param msg Output message to initialize
 */
void role_msg_init(role_msg_t* msg);

/**
 * @brief Encode role message to byte buffer
 * @param msg Source message
 * @param buf Output buffer (must be at least ROLE_PROTOCOL_MSG_SIZE bytes)
 * @param buf_size Buffer size
 * @return bytes written, or -1 on error
 */
int role_encode_msg(const role_msg_t* msg, uint8_t* buf, size_t buf_size);

/**
 * @brief Decode role message from byte buffer
 * @param msg Output message
 * @param buf Input buffer
 * @param buf_len Bytes available
 * @return 0 on success, -1 on error
 */
int role_decode_msg(role_msg_t* msg, const uint8_t* buf, size_t buf_len);

/**
 * @brief Get encoded message size
 * @return message size in bytes
 */
size_t role_msg_size(void);

/**
 * @brief Run one round of the role auction state machine
 * @param state Current auction state (updated in place)
 * @param msg Role message to process
 * @return 0 if state transition successful, -1 on error
 *
 * State transitions:
 *   AUCTION_ROUND_0 -> AUCTION_ROUND_1 (after receiving bids)
 *   AUCTION_ROUND_1 -> AUCTION_ROUND_2 (after updated bids)
 *   AUCTION_ROUND_2 -> AUCTION_DECIDED (after winner selection)
 */
int role_auction_tick(role_auction_state_t* state, const role_msg_t* msg);

/**
 * @brief Determine auction winner from collected bids
 * @param bids Array of role messages from all participants
 * @param num_bids Number of bids in array
 * @param winner_idx Output index of winning bid
 * @return 0 on success, -1 on error
 *
 * Selection: highest bid wins, tie-break by lowest node_id
 */
int role_auction_select_winner(const role_msg_t* bids, int num_bids, int* winner_idx);

#endif /* SWARMSENSE_ROLE_PROTOCOL_H */
