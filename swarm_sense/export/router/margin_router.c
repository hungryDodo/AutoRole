/**
 * @file margin_router.c
 * @brief Margin-based specialist router implementation
 * @version 1.0
 *
 * Pure C implementation for ESP32-S3. No dynamic allocation.
 */

#include "margin_router.h"

/* C standard library - no malloc required */
#include <string.h>

#define INVALID_NODE_ID 255

void router_init_default(router_config_t* cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->threshold_q = (int16_t)(0.3f * ROUTER_SCALE);  /* threshold_q = 307 (0.3 * 1024) */
    cfg->num_nodes = ROUTER_NUM_NODES;
    cfg->fallback_policy = FALLBACK_HIGHEST_CONFIDENCE;
}

int router_validate_msg(const router_msg_t* msg)
{
    if (msg == NULL) {
        return -1;
    }
    if (msg->node_id >= ROUTER_NUM_NODES) {
        return -1;
    }
    /* confidence_q and margin_q should be non-negative (scale=1024, values in [0, 1024]) */
    if (msg->confidence_q < 0 || msg->margin_q < 0) {
        return -1;
    }
    return 0;
}

int select_specialist_node(const router_msg_t* msgs, int num_nodes, const router_config_t* cfg)
{
    int i;
    int best_margin_node = 0;
    int best_confidence_node = 0;
    int16_t best_margin = -1;
    int16_t best_confidence = -1;

    /* Validate inputs */
    if (msgs == NULL || cfg == NULL) {
        return INVALID_NODE_ID;
    }

    if (num_nodes <= 0 || num_nodes > ROUTER_NUM_NODES) {
        return INVALID_NODE_ID;
    }

    /* Find best margin and best confidence nodes in single pass */
    for (i = 0; i < num_nodes; i++) {
        int16_t margin = msgs[i].margin_q;
        int16_t confidence = msgs[i].confidence_q;

        /* Track node with maximum margin */
        if (margin > best_margin) {
            best_margin = margin;
            best_margin_node = i;
        }

        /* Track node with maximum confidence */
        if (confidence > best_confidence) {
            best_confidence = confidence;
            best_confidence_node = i;
        }
    }

    /* Margin-based selection: use best margin if >= threshold */
    if (best_margin >= cfg->threshold_q) {
        return (int)msgs[best_margin_node].node_id;
    }

    /* Fallback: use highest confidence node */
    if (cfg->fallback_policy == FALLBACK_HIGHEST_CONFIDENCE) {
        return (int)msgs[best_confidence_node].node_id;
    }

    /* Default fallback: node 0 (wrist) */
    return NODE_WRIST;
}