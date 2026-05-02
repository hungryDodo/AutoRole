/**
 * @file swarmsense_transport_udp_stub.c
 * @brief UDP transport stub — all functions return UDP_ERR_NOT_IMPLEMENTED
 *
 * This is a skeleton implementation for Wi-Fi UDP transport.
 * It is NOT yet functional and requires:
 * - Wi-Fi connection to an AP (station mode) or AP mode
 * - UDP socket initialization ( lwIP / esp_netif )
 * - Gateway address configuration
 *
 * Intended as a baseline comparison with ESP-NOW for raw-upload scenarios.
 */

#include "swarmsense_transport_udp.h"

udp_status_t swarmsense_transport_udp_init(void)
{
    return UDP_ERR_NOT_IMPLEMENTED;
}

udp_status_t swarmsense_transport_udp_send(const udp_router_msg_t* msg, uint8_t msg_len)
{
    (void)msg;
    (void)msg_len;
    return UDP_ERR_NOT_IMPLEMENTED;
}

udp_status_t swarmsense_transport_udp_recv(udp_router_msg_t* msg, uint8_t* msg_len, uint32_t timeout_ms)
{
    (void)msg;
    (void)msg_len;
    (void)timeout_ms;
    return UDP_ERR_NOT_IMPLEMENTED;
}

udp_status_t swarmsense_transport_udp_deinit(void)
{
    return UDP_ERR_NOT_IMPLEMENTED;
}