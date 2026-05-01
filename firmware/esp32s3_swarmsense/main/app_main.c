/**
 * @file app_main.c
 * @brief ESP-NOW two-node metadata smoke test
 *
 * Sender: generates synthetic metadata, encodes, broadcasts via ESPNOW.
 * Receiver: receives ESPNOW packets, decodes, runs router, prints results.
 *
 * Role selection: #define AUTOROE_ROLE_SENDER or AUTOROE_ROLE_RECEIVER
 * Default: SENDER. Change via CMakeLists.txt CFLAGS.
 */

#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_mac.h"

#include "swarmsense_router.h"
#include "swarmsense_protocol.h"
#include "swarmsense_model.h"
#include "swarmsense_transport.h"

static const char* TAG = "swarmsense";

#ifndef AUTOROE_ROLE_RECEIVER
#define AUTOROE_ROLE_SENDER 1
#endif

#ifdef AUTOROE_ROLE_SENDER
#define ROLE_NAME "SENDER"
#define IS_SENDER 1
#else
#define ROLE_NAME "RECEIVER"
#define IS_SENDER 0
#endif

#define SEND_INTERVAL_MS 1000
#define NODE_ID 0

static void print_mac(void)
{
    uint8_t mac[6];
    esp_read_mac(mac, ESP_MAC_WIFI_STA);
    ESP_LOGI(TAG, "Board MAC: %02X:%02X:%02X:%02X:%02X:%02X",
             mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
}

static void sender_task(void* arg)
{
    swarmsense_transport_t* transport = (swarmsense_transport_t*)arg;
    uint32_t seq = 0;

    ESP_LOGI(TAG, "Sender started, interval=%dms", SEND_INTERVAL_MS);

    while (1) {
        router_msg_t msg;
        msg.node_id = NODE_ID;
        msg.predicted_label = (uint8_t)(seq % 6);
        msg.confidence_q = 800;
        msg.margin_q = 512;
        msg.seq_id = (uint16_t)(seq & 0xFFFF);
        msg.timestamp_ms = (uint32_t)(xTaskGetTickCount() * portTICK_PERIOD_MS);

        uint8_t buf[12];
        int encoded = swarmsense_encode_msg(&msg, buf, sizeof(buf));
        if (encoded < 0) {
            vTaskDelay(pdMS_TO_TICKS(SEND_INTERVAL_MS));
            continue;
        }

        int ret = swarmsense_transport_send(transport, buf, (size_t)encoded);
        if (ret == TRANSPORT_OK) {
            ESP_LOGI(TAG, "SEND seq=%lu label=%d conf=%d margin=%d len=%d",
                     (unsigned long)seq, msg.predicted_label,
                     msg.confidence_q, msg.margin_q, encoded);
        } else {
            ESP_LOGW(TAG, "SEND FAIL seq=%lu ret=%d", (unsigned long)seq, ret);
        }

        seq++;
        vTaskDelay(pdMS_TO_TICKS(SEND_INTERVAL_MS));
    }
}

static void receiver_task(void* arg)
{
    swarmsense_transport_t* transport = (swarmsense_transport_t*)arg;
    uint32_t recv_count = 0;
    uint32_t decode_ok = 0;
    uint32_t router_count = 0;
    bool pass_printed = false;

    router_config_t router_cfg;
    swarmsense_init_default(&router_cfg);

    ESP_LOGI(TAG, "Receiver started, waiting for ESP-NOW packets...");

    while (1) {
        uint8_t buf[16];
        size_t recv_len = 0;
        int ret = swarmsense_transport_recv(transport, buf, sizeof(buf), &recv_len);
        if (ret != TRANSPORT_OK) {
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }

        recv_count++;

        router_msg_t msg;
        if (swarmsense_decode_msg(&msg, buf, recv_len) != 0) {
            ESP_LOGW(TAG, "RECV #%lu decode FAIL len=%lu",
                     (unsigned long)recv_count, (unsigned long)recv_len);
            continue;
        }
        decode_ok++;

        ESP_LOGI(TAG, "RECV #%lu node=%d label=%d conf=%d margin=%d seq=%d len=%lu",
                 (unsigned long)recv_count, msg.node_id, msg.predicted_label,
                 msg.confidence_q, msg.margin_q, msg.seq_id, (unsigned long)recv_len);

        /* Build 3-node message array: remote + local synthetic + placeholder */
        router_msg_t msgs[3];

        msgs[0] = msg;

        msgs[1].node_id = (msg.node_id == 0) ? 1 : 0;
        msgs[1].predicted_label = (msg.predicted_label + 1) % 6;
        msgs[1].confidence_q = 700;
        msgs[1].margin_q = 200;
        msgs[1].seq_id = msg.seq_id;
        msgs[1].timestamp_ms = msg.timestamp_ms;

        msgs[2].node_id = 2;
        msgs[2].predicted_label = (msg.predicted_label + 2) % 6;
        msgs[2].confidence_q = 600;
        msgs[2].margin_q = 100;
        msgs[2].seq_id = msg.seq_id;
        msgs[2].timestamp_ms = msg.timestamp_ms;

        int selected = swarmsense_select_specialist(msgs, 3, &router_cfg);
        router_count++;

        ESP_LOGI(TAG, "ROUTER selected_node=%d (remote=%d local=%d placeholder=%d)",
                 selected, msgs[0].node_id, msgs[1].node_id, msgs[2].node_id);

        transport_stats_t stats;
        swarmsense_transport_get_stats(transport, &stats);
        ESP_LOGI(TAG, "STATS recv=%lu decode_ok=%lu router=%lu sent=%lu dropped=%lu",
                 (unsigned long)stats.recv_count, (unsigned long)decode_ok,
                 (unsigned long)router_count, (unsigned long)stats.sent_count,
                 (unsigned long)stats.dropped_count);

        if (!pass_printed && router_count >= 1) {
            ESP_LOGI(TAG, "*** PASS — ESP-NOW metadata smoke test succeeded ***");
            ESP_LOGI(TAG, "  Remote node_id=%d, label=%d, conf=%d, margin=%d",
                     msg.node_id, msg.predicted_label, msg.confidence_q, msg.margin_q);
            ESP_LOGI(TAG, "  Router selected node=%d", selected);
            pass_printed = true;
        }
    }
}

void app_main(void)
{
    ESP_LOGI(TAG, "=== SwarmSense ESP-NOW Two-Node Smoke ===");
    ESP_LOGI(TAG, "Role: %s", ROLE_NAME);
    ESP_LOGI(TAG, "Node ID: %d", NODE_ID);

    print_mac();

    swarmsense_model_init();
    ESP_LOGI(TAG, "Model stub initialized");

    transport_config_t tcfg = {
        .node_id = NODE_ID,
        .max_queue_depth = 8,
        .max_payload_size = 16,
    };
    swarmsense_transport_t* transport = NULL;
    int ret = swarmsense_transport_init(&tcfg, &transport);
    if (ret != TRANSPORT_OK) {
        ESP_LOGE(TAG, "Transport init failed: %d", ret);
        return;
    }
    ESP_LOGI(TAG, "Transport initialized (ESP-NOW broadcast)");

#if IS_SENDER
    xTaskCreate(sender_task, "sender", 4096, transport, 5, NULL);
#else
    xTaskCreate(receiver_task, "receiver", 4096, transport, 5, NULL);
#endif
}
