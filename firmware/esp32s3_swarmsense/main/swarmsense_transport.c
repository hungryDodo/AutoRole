/**
 * swarmsense_transport.c - Transport + 31B Gossip Message Implementation
 *
 * Phase 4.9 Layer 0: Transport interface for ESP-NOW, UDP, and BLE.
 *
 * NOTE: UDP and BLE are explicitly stubbed to return ESP_ERR_NOT_SUPPORTED.
 * ESP-NOW path may connect to existing implementation or stub.
 */

#include <string.h>
#include "swarmsense_transport.h"
#include "esp_log.h"
#include "esp_err.h"

static const char* TAG = "transport";

/* Verify struct size at compile time */
_Static_assert(sizeof(gossip_message_t) == 31, "gossip_message_t must be exactly 31 bytes");

/* Stub transport handle */
struct transport_handle {
    transport_backend_t backend;
    uint16_t node_id;
    uint32_t sent_count;
    uint32_t recv_count;
    uint32_t dropped_count;
    uint32_t bytes_sent;
    uint32_t bytes_recv;
};

esp_err_t transport_init(const transport_config_t* config, transport_handle_t* handle) {
    if (config == NULL || handle == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    /* Allocate stub handle */
    transport_handle_t h = calloc(1, sizeof(struct transport_handle));
    if (h == NULL) {
        return ESP_ERR_NO_MEM;
    }

    h->backend = config->backend;
    h->node_id = config->node_id;

    *handle = h;

    if (config->backend == TRANSPORT_BACKEND_UDP) {
        ESP_LOGW(TAG, "transport_init: UDP backend not supported (stub)");
        return ESP_ERR_NOT_SUPPORTED;
    }

    if (config->backend == TRANSPORT_BACKEND_BLE) {
        ESP_LOGW(TAG, "transport_init: BLE backend not supported (stub)");
        return ESP_ERR_NOT_SUPPORTED;
    }

    ESP_LOGI(TAG, "transport_init: ESP-NOW stub (node_id=%u)", config->node_id);
    return ESP_OK;
}

esp_err_t transport_send_gossip(transport_handle_t handle, const gossip_message_t* msg) {
    if (handle == NULL || msg == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    if (handle->backend != TRANSPORT_BACKEND_ESPNOW) {
        ESP_LOGW(TAG, "transport_send_gossip: backend not ESP-NOW");
        return ESP_ERR_NOT_SUPPORTED;
    }

    /* Stub: just update stats */
    handle->sent_count++;
    handle->bytes_sent += sizeof(gossip_message_t);

    ESP_LOGD(TAG, "transport_send_gossip: stub sent to node (size=%u)",
             (unsigned)sizeof(gossip_message_t));

    return ESP_OK;
}

esp_err_t transport_recv_gossip(transport_handle_t handle,
                                gossip_message_t* msg,
                                uint32_t timeout_ms) {
    (void)handle;
    (void)timeout_ms;

    if (handle == NULL || msg == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    if (handle->backend != TRANSPORT_BACKEND_ESPNOW) {
        return ESP_ERR_NOT_SUPPORTED;
    }

    /* Stub: no message available */
    return ESP_ERR_TIMEOUT;
}

void transport_get_stats(transport_handle_t handle, transport_stats_t* stats) {
    if (handle == NULL || stats == NULL) {
        return;
    }

    memset(stats, 0, sizeof(*stats));
    stats->sent_count = handle->sent_count;
    stats->recv_count = handle->recv_count;
    stats->dropped_count = handle->dropped_count;
    stats->bytes_sent = handle->bytes_sent;
    stats->bytes_recv = handle->bytes_recv;
}

void transport_close(transport_handle_t handle) {
    if (handle != NULL) {
        ESP_LOGI(TAG, "transport_close: node_id=%u", handle->node_id);
        free(handle);
    }
}
