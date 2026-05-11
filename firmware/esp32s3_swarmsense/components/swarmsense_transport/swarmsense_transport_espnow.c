/**
 * @file swarmsense_transport_espnow.c
 * @brief ESP-NOW transport implementation for real hardware
 *
 * Requires CONFIG_AUTOROE_TRANSPORT_ESPNOW.
 * Uses broadcast peer FF:FF:FF:FF:FF:FF for two-node smoke.
 */

#include "swarmsense_transport.h"
#include "swarmsense_protocol.h"
#include "swarmsense_router.h"
#include "swarmsense_profiler.h"

#include <string.h>
#include "esp_now.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_log.h"
#include "nvs_flash.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "esp_timer.h"

static const char* TAG = "espnow_transport";

#define ESPNOW_QUEUE_SIZE 8
#define ESPNOW_MAX_PAYLOAD 250

static const uint8_t s_broadcast_mac[ESP_NOW_ETH_ALEN] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

struct swarmsense_transport {
    transport_config_t cfg;
    transport_stats_t stats;
    /* Receive queue */
    uint8_t queue[ESPNOW_QUEUE_SIZE][ESPNOW_MAX_PAYLOAD];
    size_t queue_len[ESPNOW_QUEUE_SIZE];
    int q_head;
    int q_tail;
    int q_count;
    SemaphoreHandle_t mutex;
    bool initialized;
};

static struct swarmsense_transport s_espnow_transport;

static void espnow_send_cb(const esp_now_send_info_t* tx_info, esp_now_send_status_t status)
{
    (void)tx_info;
    if (status != ESP_NOW_SEND_SUCCESS) {
        ESP_LOGW(TAG, "Send fail");
    }
}

static void espnow_recv_cb(const esp_now_recv_info_t* info, const uint8_t* data, int len)
{
    (void)info;
    if (!data || len <= 0 || len > ESPNOW_MAX_PAYLOAD) return;

    ESP_LOGI(TAG, "ENERGY_MARK_ESPNOW_RECV time=%llu len=%d", (unsigned long long)esp_timer_get_time(), len);

    struct swarmsense_transport* t = &s_espnow_transport;
    if (!t->initialized) return;

    if (xSemaphoreTake(t->mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
        if (t->q_count < ESPNOW_QUEUE_SIZE) {
            memcpy(t->queue[t->q_head], data, (size_t)len);
            t->queue_len[t->q_head] = (size_t)len;
            t->q_head = (t->q_head + 1) % ESPNOW_QUEUE_SIZE;
            t->q_count++;
            t->stats.recv_count++;
            t->stats.bytes_recv += (uint32_t)len;
        } else {
            t->stats.dropped_count++;
        }
        xSemaphoreGive(t->mutex);
    }
}

static esp_err_t wifi_init_softap(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());

    /* Set channel 1 for broadcast consistency */
    ESP_ERROR_CHECK(esp_wifi_set_channel(1, WIFI_SECOND_CHAN_NONE));

    ESP_LOGI(TAG, "WiFi STA initialized, channel 1");
    return ESP_OK;
}

int swarmsense_transport_init(const transport_config_t* cfg, swarmsense_transport_t** out_transport)
{
    if (!cfg || !out_transport) return TRANSPORT_ERR_INVALID_PARAM;

    struct swarmsense_transport* t = &s_espnow_transport;
    memset(t, 0, sizeof(*t));
    t->cfg = *cfg;
    t->mutex = xSemaphoreCreateMutex();
    if (!t->mutex) return TRANSPORT_ERR_INVALID_PARAM;

    /* NVS init */
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    /* WiFi init */
    ESP_ERROR_CHECK(wifi_init_softap());

    /* ESP-NOW init */
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_send_cb(espnow_send_cb));
    ESP_ERROR_CHECK(esp_now_register_recv_cb(espnow_recv_cb));

    /* Add broadcast peer */
    esp_now_peer_info_t peer = {0};
    memcpy(peer.peer_addr, s_broadcast_mac, ESP_NOW_ETH_ALEN);
    peer.channel = 1;
    peer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));

    t->initialized = true;
    *out_transport = t;

    ESP_LOGI(TAG, "ESP-NOW transport initialized (broadcast)");
    return TRANSPORT_OK;
}

int swarmsense_transport_send(swarmsense_transport_t* t, const uint8_t* data, size_t len)
{
    if (!t || !data || len == 0) return TRANSPORT_ERR_INVALID_PARAM;
    if (len > ESPNOW_MAX_PAYLOAD) return TRANSPORT_ERR_INVALID_PARAM;

    swarmsense_profiler_mark(PROF_PHASE_TX, PROF_MARK_BEGIN);
    ESP_LOGI(TAG, "ENERGY_MARK_ESPNOW_SEND time=%llu len=%d", (unsigned long long)esp_timer_get_time(), (int)len);

    esp_err_t err = esp_now_send(s_broadcast_mac, data, (int)len);

    swarmsense_profiler_mark(PROF_PHASE_TX, PROF_MARK_END);

    if (err != ESP_OK) {
        ESP_LOGW(TAG, "esp_now_send failed: %s", esp_err_to_name(err));
        t->stats.dropped_count++;
        return TRANSPORT_ERR_QUEUE_FULL;
    }

    t->stats.sent_count++;
    t->stats.bytes_sent += (uint32_t)len;
    return TRANSPORT_OK;
}

int swarmsense_transport_recv(swarmsense_transport_t* t, uint8_t* out, size_t max_len, size_t* out_len)
{
    if (!t || !out || !out_len) return TRANSPORT_ERR_INVALID_PARAM;

    if (xSemaphoreTake(t->mutex, pdMS_TO_TICKS(10)) != pdTRUE) {
        return TRANSPORT_ERR_QUEUE_EMPTY;
    }

    if (t->q_count <= 0) {
        xSemaphoreGive(t->mutex);
        return TRANSPORT_ERR_QUEUE_EMPTY;
    }

    size_t len = t->queue_len[t->q_tail];
    if (len > max_len) {
        xSemaphoreGive(t->mutex);
        return TRANSPORT_ERR_INVALID_PARAM;
    }

    memcpy(out, t->queue[t->q_tail], len);
    *out_len = len;
    t->q_tail = (t->q_tail + 1) % ESPNOW_QUEUE_SIZE;
    t->q_count--;

    xSemaphoreGive(t->mutex);
    return TRANSPORT_OK;
}

int swarmsense_transport_poll(swarmsense_transport_t* t)
{
    if (!t) return -1;
    return t->q_count > 0 ? 1 : 0;
}

int swarmsense_transport_get_stats(swarmsense_transport_t* t, transport_stats_t* out_stats)
{
    if (!t || !out_stats) return TRANSPORT_ERR_INVALID_PARAM;
    *out_stats = t->stats;
    return TRANSPORT_OK;
}

void swarmsense_transport_deinit(swarmsense_transport_t* t)
{
    if (t && t->initialized) {
        esp_now_deinit();
        t->initialized = false;
    }
}

void swarmsense_transport_reset_stats(swarmsense_transport_t* t)
{
    if (t) memset(&t->stats, 0, sizeof(t->stats));
}
