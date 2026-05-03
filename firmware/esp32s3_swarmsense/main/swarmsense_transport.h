/**
 * swarmsense_transport.h - Transport + 31B Gossip Message
 *
 * Phase 4.9 Layer 0: Transport interface for ESP-NOW, UDP, and BLE.
 * Defines the 31-byte gossip_message_t for inter-node communication.
 */

#pragma once

#include <stdint.h>
#include "esp_err.h"
#include "autorole_model.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Gossip message for inter-node role negotiation.
 * Packed to exactly 31 bytes for ESP-NOW payload efficiency.
 *
 * Layout:
 *   sender_id       2B  - Node ID (0-65535)
 *   timestamp_ms    4B  - Message timestamp in milliseconds
 *   current_role    1B  - autorole_role_t enum value
 *   role_confidence 2B  - Role confidence (Q8.8 format or u16)
 *   class_probs[6] 12B - Class probabilities (6 classes, 2B each, Q12.4)
 *   class_confidence 2B - Overall classification confidence
 *   hmac[8]        8B  - HMAC for message integrity
 *   TOTAL: 31 bytes
 */
typedef struct __attribute__((packed)) {
    uint16_t sender_id;         /**< 0: Sender node ID */
    uint32_t timestamp_ms;      /**< 2: Timestamp in ms */
    uint8_t  current_role;      /**< 6: Current role (autorole_role_t) */
    uint16_t role_confidence;   /**< 7: Role confidence (u16 or f16) */
    uint16_t class_probs[6];    /**< 9: Class probabilities (12B) */
    uint16_t class_confidence;  /**< 21: Classification confidence */
    uint8_t  hmac[8];           /**< 23: HMAC-SHA256 (first 8 bytes) */
} gossip_message_t;

/* Compile-time assertion to guarantee 31-byte size */
_Static_assert(sizeof(gossip_message_t) == 31, "gossip_message_t must be exactly 31 bytes");

/**
 * Transport handle opaque type.
 */
typedef struct transport_handle* transport_handle_t;

/**
 * Transport backend type.
 */
typedef enum {
    TRANSPORT_BACKEND_ESPNOW = 0,
    TRANSPORT_BACKEND_UDP     = 1,
    TRANSPORT_BACKEND_BLE     = 2,
} transport_backend_t;

/**
 * Transport configuration.
 */
typedef struct {
    uint16_t node_id;
    uint8_t  max_queue_depth;
    uint16_t max_payload_size;
    transport_backend_t backend;
} transport_config_t;

/**
 * Transport statistics.
 */
typedef struct {
    uint32_t sent_count;
    uint32_t recv_count;
    uint32_t dropped_count;
    uint32_t bytes_sent;
    uint32_t bytes_recv;
} transport_stats_t;

/**
 * Initialize transport with specified backend.
 *
 * @param config  Transport configuration
 * @param handle  Output: transport handle
 * @return ESP_OK on success, ESP_ERR_NOT_SUPPORTED for UDP/BLE (stub)
 */
esp_err_t transport_init(const transport_config_t* config, transport_handle_t* handle);

/**
 * Send a gossip message via ESP-NOW.
 *
 * @param handle Transport handle
 * @param msg    Gossip message to send
 * @return ESP_OK on success, ESP_ERR_NOT_SUPPORTED if backend not ESP-NOW
 */
esp_err_t transport_send_gossip(transport_handle_t handle, const gossip_message_t* msg);

/**
 * Receive a gossip message.
 *
 * @param handle   Transport handle
 * @param msg      Output: received gossip message
 * @param timeout_ms Timeout in milliseconds
 * @return ESP_OK on success, ESP_ERR_TIMEOUT if no message available
 */
esp_err_t transport_recv_gossip(transport_handle_t handle,
                                gossip_message_t* msg,
                                uint32_t timeout_ms);

/**
 * Get transport statistics.
 *
 * @param handle Transport handle
 * @param stats  Output: statistics
 */
void transport_get_stats(transport_handle_t handle, transport_stats_t* stats);

/**
 * Close and cleanup transport.
 *
 * @param handle Transport handle
 */
void transport_close(transport_handle_t handle);

#ifdef __cplusplus
}
#endif
