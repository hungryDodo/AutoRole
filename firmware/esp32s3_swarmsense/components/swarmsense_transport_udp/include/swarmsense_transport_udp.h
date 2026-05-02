// UDP transport skeleton for AutoRole
// Not functional yet — provides interface for future UDP implementation

#include <stdint.h>

typedef enum {
    UDP_OK = 0,
    UDP_ERR_NOT_IMPLEMENTED = -1,
    UDP_ERR_NO_CONNECTION = -2,
} udp_status_t;

typedef struct {
    uint32_t timestamp_ms;
    uint16_t seq_id;
    uint8_t node_id;
    uint8_t predicted_label;
    int16_t confidence_q;
    int16_t margin_q;
} udp_router_msg_t;

udp_status_t swarmsense_transport_udp_init(void);
udp_status_t swarmsense_transport_udp_send(const udp_router_msg_t* msg, uint8_t msg_len);
udp_status_t swarmsense_transport_udp_recv(udp_router_msg_t* msg, uint8_t* msg_len, uint32_t timeout_ms);
udp_status_t swarmsense_transport_udp_deinit(void);