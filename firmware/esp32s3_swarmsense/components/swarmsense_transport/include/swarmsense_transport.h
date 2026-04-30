#ifndef SWARMSENSE_TRANSPORT_H
#define SWARMSENSE_TRANSPORT_H

#include <stdint.h>
#include <stddef.h>

/* Transport statistics */
typedef struct {
    uint32_t sent_count;
    uint32_t recv_count;
    uint32_t dropped_count;
    uint32_t bytes_sent;
    uint32_t bytes_recv;
} transport_stats_t;

/* Transport configuration */
typedef struct {
    uint8_t node_id;           /* This node's ID (0, 1, or 2) */
    uint16_t max_queue_depth;   /* Maximum messages in queue */
    uint16_t max_payload_size;  /* Maximum payload size */
} transport_config_t;

/* Transport handle (opaque) */
typedef struct swarmsense_transport swarmsense_transport_t;

/* Return codes */
#define TRANSPORT_OK           0
#define TRANSPORT_ERR_QUEUE_FULL   -1
#define TRANSPORT_ERR_QUEUE_EMPTY  -2
#define TRANSPORT_ERR_INVALID_PARAM -3
#define TRANSPORT_ERR_NOT_IMPLEMENTED -4

/**
 * @brief Initialize transport
 * @param cfg Configuration
 * @param out_transport Output transport handle
 * @return TRANSPORT_OK or error code
 */
int swarmsense_transport_init(const transport_config_t* cfg, swarmsense_transport_t** out_transport);

/**
 * @brief Send data (mock: enqueue to ring buffer)
 * @param t Transport handle
 * @param data Payload bytes
 * @param len Payload length (must be <= max_payload_size)
 * @return TRANSPORT_OK or TRANSPORT_ERR_QUEUE_FULL
 */
int swarmsense_transport_send(swarmsense_transport_t* t, const uint8_t* data, size_t len);

/**
 * @brief Receive data (mock: dequeue from ring buffer)
 * @param t Transport handle
 * @param out Output buffer (must be at least max_payload_size)
 * @param max_len Output buffer capacity
 * @param out_len Actual bytes received
 * @return TRANSPORT_OK or TRANSPORT_ERR_QUEUE_EMPTY or TRANSPORT_ERR_INVALID_PARAM
 */
int swarmsense_transport_recv(swarmsense_transport_t* t, uint8_t* out, size_t max_len, size_t* out_len);

/**
 * @brief Poll (check if data available, for non-blocking)
 * @param t Transport handle
 * @return 1 if data available, 0 if empty, negative on error
 */
int swarmsense_transport_poll(swarmsense_transport_t* t);

/**
 * @brief Get statistics
 * @param t Transport handle
 * @param out_stats Output stats struct
 * @return TRANSPORT_OK or error
 */
int swarmsense_transport_get_stats(swarmsense_transport_t* t, transport_stats_t* out_stats);

/**
 * @brief Deinitialize transport (no-op for mock, frees alloc if any)
 * @param t Transport handle
 */
void swarmsense_transport_deinit(swarmsense_transport_t* t);

/**
 * @brief Reset statistics
 * @param t Transport handle
 */
void swarmsense_transport_reset_stats(swarmsense_transport_t* t);

#endif /* SWARMSENSE_TRANSPORT_H */
