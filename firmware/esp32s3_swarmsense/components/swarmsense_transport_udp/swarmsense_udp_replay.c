/**
 * @file swarmsense_udp_replay.c
 * @brief UDP replay receiver skeleton implementation
 *
 * NOT board-proven in this phase.
 *
 * Packet format from PC:
 *   bytes 0-3:   seq (uint32_t, little-endian)
 *   bytes 4-7:   window_id (uint32_t, little-endian)
 *   bytes 8+:    float32 data [2700 floats = 10800 bytes]
 */

#include "swarmsense_udp_replay.h"
#include "swarmsense_sensor_input.h"  // for CNN1D_SMALL_TIMESTEPS/CHANNELS

#include <string.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#include "esp_log.h"
#include "esp_err.h"

static const char* TAG = "udp_replay";

// NOTE: UDP_REPLAY not board-measured in this phase

static int s_socket_fd = -1;

/**
 * Window shape: 1 batch, 100 timesteps, 27 channels = 2700 floats
 */
#define UDP_REPLAY_WINDOW_FLOATS  (CNN1D_SMALL_TIMESTEPS * CNN1D_SMALL_CHANNELS)

int swarmsense_udp_replay_init(uint16_t port)
{
    // NOTE: UDP_REPLAY not board-measured in this phase

    if (s_socket_fd >= 0) {
        ESP_LOGW(TAG, "UDP replay already initialized");
        return 0;
    }

    s_socket_fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (s_socket_fd < 0) {
        ESP_LOGE(TAG, "socket() failed: %d", s_socket_fd);
        return -1;
    }

    struct sockaddr_in bind_addr = {
        .sin_family = AF_INET,
        .sin_port = htons(port),
        .sin_addr.s_addr = htonl(INADDR_ANY),
    };

    int ret = bind(s_socket_fd, (struct sockaddr*)&bind_addr, sizeof(bind_addr));
    if (ret < 0) {
        ESP_LOGE(TAG, "bind() to port %d failed: %d", port, ret);
        close(s_socket_fd);
        s_socket_fd = -1;
        return -1;
    }

    ESP_LOGI(TAG, "UDP replay bound to port %d (socket=%d)", port, s_socket_fd);
    return 0;
}

int swarmsense_udp_replay_recv(float* buf, size_t* n_samples)
{
    // NOTE: UDP_REPLAY not board-measured in this phase

    if (s_socket_fd < 0) {
        ESP_LOGE(TAG, "UDP replay not initialized");
        return -1;
    }

    // Expected packet size: 8 bytes header + 2700 * 4 = 11008 bytes
    uint8_t packet[8 + UDP_REPLAY_WINDOW_FLOATS * sizeof(float)];
    struct sockaddr_in from_addr;
    socklen_t from_len = sizeof(from_addr);

    int recv_len = recvfrom(s_socket_fd, packet, sizeof(packet), 0,
                            (struct sockaddr*)&from_addr, &from_len);

    if (recv_len < 0) {
        ESP_LOGE(TAG, "recvfrom() failed");
        return -1;
    }

    // Parse header
    uint32_t seq = 0;
    uint32_t window_id = 0;
    memcpy(&seq, &packet[0], 4);
    memcpy(&window_id, &packet[4], 4);

    ESP_LOGD(TAG, "UDP_RECV seq=%u window_id=%u len=%d", seq, window_id, recv_len);

    // Determine how many floats we received
    size_t payload_floats = 0;
    if (recv_len > 8) {
        payload_floats = (size_t)((recv_len - 8) / sizeof(float));
    }

    // Copy data to output buffer
    size_t copy_count = (payload_floats < *n_samples) ? payload_floats : *n_samples;
    if (copy_count > 0) {
        memcpy(buf, &packet[8], copy_count * sizeof(float));
    }
    *n_samples = copy_count;

    (void)window_id;  // reserved for future sequencing

    return 0;
}