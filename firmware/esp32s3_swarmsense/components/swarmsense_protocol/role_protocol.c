/**
 * @file role_protocol.c
 * @brief CW-Gossip-Role protocol implementation
 * @version 1.0
 *
 * Minimal encode/decode for 16-byte role message used in distributed
 * role auction over ESP-NOW.
 */

#include "swarmsense_role_protocol.h"
#include <string.h>

/* Error codes */
#define ROLE_ERR_INVALID_PARAM -1
#define ROLE_ERR_NOT_IMPLEMENTED -2
#define ROLE_ERR_BUFFER_TOO_SMALL -3

void role_msg_init(role_msg_t* msg)
{
    if (!msg) {
        return;
    }
    memset(msg, 0, sizeof(role_msg_t));
}

int role_encode_msg(const role_msg_t* msg, uint8_t* buf, size_t buf_size)
{
    if (!msg || !buf) {
        return ROLE_ERR_INVALID_PARAM;
    }
    if (buf_size < ROLE_PROTOCOL_MSG_SIZE) {
        return ROLE_ERR_BUFFER_TOO_SMALL;
    }

    buf[0] = msg->node_id;
    buf[1] = msg->role_claim;
    memcpy(buf + 2, &msg->role_bid, 4);
    buf[6] = msg->auction_round;
    /* bytes 7-15: padding/reserved — zero-initialize */
    memset(buf + 7, 0, ROLE_PROTOCOL_MSG_SIZE - 7);

    return ROLE_PROTOCOL_MSG_SIZE;
}

int role_decode_msg(role_msg_t* msg, const uint8_t* buf, size_t buf_len)
{
    if (!msg || !buf) {
        return ROLE_ERR_INVALID_PARAM;
    }
    if (buf_len < ROLE_PROTOCOL_MSG_SIZE) {
        return ROLE_ERR_BUFFER_TOO_SMALL;
    }

    msg->node_id = buf[0];
    msg->role_claim = buf[1];
    memcpy(&msg->role_bid, buf + 2, 4);
    msg->auction_round = buf[6];
    /* bytes 7-15: reserved, intentionally not copied */

    return 0;
}

size_t role_msg_size(void)
{
    return ROLE_PROTOCOL_MSG_SIZE;
}

int role_auction_tick(role_auction_state_t* state, const role_msg_t* msg)
{
    (void)state;
    (void)msg;
    /* Stub: state machine not implemented */
    return ROLE_ERR_NOT_IMPLEMENTED;
}

int role_auction_select_winner(const role_msg_t* bids, int num_bids, int* winner_idx)
{
    (void)bids;
    (void)num_bids;
    (void)winner_idx;
    /* Stub: winner selection not implemented */
    return ROLE_ERR_NOT_IMPLEMENTED;
}