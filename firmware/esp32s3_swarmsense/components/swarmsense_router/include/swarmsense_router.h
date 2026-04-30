/**
 * @file swarmsense_router.h
 * @brief Margin-based specialist router for ESP32-S3 deployment
 * @version 1.0
 *
 * Fixed-point router using margin-based node selection with confidence fallback.
 * Quantization: int16 with scale=1024
 *
 * Renamed from margin_router.h for swarmsense project:
 * - router_msg_t -> swarmsense_msg_t (kept as router_msg_t for app_main compatibility)
 * - router_config_t -> swarmsense_config_t (kept as router_config_t for app_main compatibility)
 * - select_specialist_node() -> swarmsense_select_specialist()
 * - router_init_default() -> swarmsense_init_default()
 * - router_validate_msg() -> swarmsense_validate_msg()
 */

#ifndef SWARMSENSE_ROUTER_H
#define SWARMSENSE_ROUTER_H

#include <stdint.h>

/* Scale factor for fixed-point representation (2^10 = 1024) */
#define ROUTER_SCALE 1024

/* Number of specialist nodes */
#define ROUTER_NUM_NODES 3

/* Node IDs */
#define NODE_WRIST  0
#define NODE_CHEST  1
#define NODE_ANKLE  2

/* Fallback policies */
#define FALLBACK_HIGHEST_CONFIDENCE 0
#define FALLBACK_NODE_0             1

/**
 * @brief Router message from each specialist node
 *
 * Transmitted via UART/I2C from each node to the router.
 * All fields are little-endian.
 */
typedef struct {
    uint8_t  node_id;          /**< Specialist node identifier (0-2) */
    uint8_t  predicted_label;  /**< Argmax of local softmax */
    int16_t  confidence_q;     /**< Confidence as int16 (scale=1024) */
    int16_t  margin_q;         /**< Margin as int16 (scale=1024) */
    uint16_t seq_id;           /**< Sequence number for deduplication */
    uint32_t timestamp_ms;     /**< Message arrival timestamp in ms */
} router_msg_t;

/**
 * @brief Router configuration
 */
typedef struct {
    int16_t  threshold_q;      /**< Margin threshold in int16 scale=1024 (default: 307 = 0.3*1024) */
    uint8_t  num_nodes;         /**< Number of active nodes (default: 3) */
    uint8_t  fallback_policy;   /**< Fallback policy when margin < threshold */
} router_config_t;

/**
 * @brief Select the best specialist node based on margin
 *
 * Implements margin_router_v2 algorithm:
 * 1. Find node with maximum margin_q >= threshold_q
 * 2. If no node meets threshold, fallback to highest confidence
 *
 * @param msgs     Array of router messages from each node
 * @param num_nodes Number of nodes (must be <= ROUTER_NUM_NODES)
 * @param cfg      Router configuration
 *
 * @return Selected node_id (0, 1, or 2), or 255 if error
 *
 * @note Pure C, no dynamic allocation, no malloc
 * @note O(n) time complexity with n = num_nodes
 */
int swarmsense_select_specialist(const router_msg_t* msgs, int num_nodes, const router_config_t* cfg);

/**
 * @brief Initialize router with default configuration
 *
 * @param cfg Output configuration struct to initialize
 */
void swarmsense_init_default(router_config_t* cfg);

/**
 * @brief Validate router message integrity
 *
 * @param msg Pointer to message to validate
 * @return 0 if valid, -1 if invalid
 */
int swarmsense_validate_msg(const router_msg_t* msg);

/* Compatibility aliases for app_main.c */
#define select_specialist_node(msgs, num_nodes, cfg) swarmsense_select_specialist(msgs, num_nodes, cfg)
#define router_init_default(cfg) swarmsense_init_default(cfg)
#define router_validate_msg(msg) swarmsense_validate_msg(msg)

#endif /* SWARMSENSE_ROUTER_H */