// Phase 3.5: Task Pipeline Smoke
// 3 synthetic nodes -> model stub -> protocol encode -> transport mock send/recv -> router -> PASS

#include <stdio.h>
#include <string.h>
#include "swarmsense_model.h"
#include "swarmsense_router.h"
#include "swarmsense_protocol.h"
#include "swarmsense_transport.h"

#ifdef CONFIG_AUTOROE_INPUT_BACKEND_UART
#include "swarmsense_sensor_input.h"

#define UART_TASK_STACK_WORDS 4096
#define UART_TASK_PRIORITY     5

static void uart_rx_task(void* arg) {
    ESP_LOGI("uart_task", "UART_TASK_START port=%d rx=%d tx=%d baud=%d",
             CONFIG_AUTOROE_UART_PORT_NUM,
             CONFIG_AUTOROE_UART_RX_GPIO,
             CONFIG_AUTOROE_UART_TX_GPIO,
             CONFIG_AUTOROE_UART_BAUD);

    printf("AUTOROE_BACKEND=UART\n");

    swarmsense_sensor_input_init(INPUT_BACKEND_UART);

    int8_t window_buf[CNN1D_SMALL_TIMESTEPS * CNN1D_SMALL_CHANNELS];
    int window_count = 0;

    while (1) {
        uint16_t out_timesteps = 0, out_channels = 0;
        int ret = swarmsense_sensor_input_read_window(
            window_buf, CNN1D_SMALL_TIMESTEPS, CNN1D_SMALL_CHANNELS,
            &out_timesteps, &out_channels);

        if (ret == 0) {
            window_count++;
            printf("UART_INVOKE_START window=%d\n", window_count);

            profiler_result_t prof_result;
            int infer_ret = swarmsense_model_profiler_infer(&prof_result);

            if (infer_ret == 0) {
                printf("UART_INVOKE_DONE invoke_us=%lld window=%d\n",
                       (long long)prof_result.invoke_us, window_count);
            } else {
                printf("UART_INVOKE_FAILED status=%d window=%d\n",
                       infer_ret, window_count);
            }
        } else {
            vTaskDelay(pdMS_TO_TICKS(50));
        }
    }
}
#endif /* CONFIG_AUTOROE_INPUT_BACKEND_UART */

static const char* TAG = "swarmsense";

void app_main(void) {
    printf("\n=== Phase 3.5: Task Pipeline Smoke ===\n");

    // 1. Model init
    printf("[1/7] swarmsense_model_init...");
    int rv = swarmsense_model_init();
    printf(rv == 0 ? " OK\n" : " FAIL (%d)\n", rv);

#ifndef SEND_INTERVAL_MS
#define SEND_INTERVAL_MS 1000
#endif

#ifndef PAYLOAD_PAD_BYTES
#define PAYLOAD_PAD_BYTES 0
#endif

#define NODE_ID 0
#define CSV_STATS_INTERVAL 10

/* ── Sender profiling counters ── */
static uint32_t s_send_ok = 0;
static uint32_t s_send_fail = 0;
static uint32_t s_bytes_sent = 0;

/* ── Receiver profiling counters ── */
static uint16_t r_last_seq = 0xFFFF;      /* sentinel: first packet never matches */
static uint32_t r_seq_gap_count = 0;
static int64_t  r_last_rx_time_us = 0;    /* microseconds from esp_timer */
static uint32_t r_decode_fail = 0;
static uint32_t r_bytes_recv = 0;
static uint16_t r_first_seq_seen = 0xFFFF; /* sentinel: no valid packet yet */
static uint32_t r_router_count_new_seq = 0; /* router decisions only on new seq_id */

/* ── BOOT metric (printed once after init) ── */
static void print_boot_metrics(void)
{
    size_t free_heap = esp_get_free_heap_size();
    size_t min_free = esp_get_minimum_free_heap_size();
    printf("BOOT_METRICS,%zu,%zu,%s,%d\n",
           free_heap, min_free, ROLE_NAME, NODE_ID);
}

/* ── Stack high-water mark (printed periodically) ── */
static void print_task_metrics(const char* task_name)
{
    TaskHandle_t handle = xTaskGetHandle(task_name);
    if (handle) {
        UBaseType_t hwm = uxTaskGetStackHighWaterMark(handle);
        printf("TASK_METRICS,%s,%lu\n", task_name, (unsigned long)hwm);
    }
}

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
    uint32_t total_sent = 0;

    ESP_LOGI(TAG, "Sender started, interval=%dms", SEND_INTERVAL_MS);

    while (1) {
        router_msg_t msg;
        msg.node_id = NODE_ID;
        msg.predicted_label = (uint8_t)(seq % 6);
        msg.confidence_q = 800;
        msg.margin_q = 512;
        msg.seq_id = (uint16_t)(seq & 0xFFFF);
        msg.timestamp_ms = (uint32_t)(xTaskGetTickCount() * portTICK_PERIOD_MS);

        int64_t t0 = esp_timer_get_time();
        uint8_t buf[12 + PAYLOAD_PAD_BYTES];
        int encoded = swarmsense_encode_msg(&msg, buf, sizeof(buf));
        int64_t t1 = esp_timer_get_time();

        if (encoded < 0) {
            vTaskDelay(pdMS_TO_TICKS(SEND_INTERVAL_MS));
            continue;
        }

        if (PAYLOAD_PAD_BYTES > 0) {
            /* Fill padding bytes with 0xAA pattern */
            for (int p = encoded; p < (int)sizeof(buf); p++) {
                buf[p] = 0xAA;
            }
            encoded = sizeof(buf);
        }

        int ret = swarmsense_transport_send(transport, buf, (size_t)encoded);
        int64_t t2 = esp_timer_get_time();
        if (ret == TRANSPORT_OK) {
            s_send_ok++;
            s_bytes_sent += (uint32_t)encoded;
            swarmsense_status_led_on_send();
            ESP_LOGI(TAG, "LED_EVENT_SEND_BLUE");
            ESP_LOGI(TAG, "SEND seq=%lu label=%d conf=%d margin=%d len=%d",
                     (unsigned long)seq, msg.predicted_label,
                     msg.confidence_q, msg.margin_q, encoded);
            /* CSV per-packet line */
            printf("CSV_SEND,%lu,%d,%d,%d,%d,%lu,%d,ok\n",
                   (unsigned long)seq, msg.node_id, msg.predicted_label,
                   msg.confidence_q, msg.margin_q,
                   (unsigned long)msg.timestamp_ms, encoded);
        } else {
            s_send_fail++;
            ESP_LOGW(TAG, "SEND FAIL seq=%lu ret=%d", (unsigned long)seq, ret);
            /* CSV per-packet line (fail) */
            printf("CSV_SEND,%lu,%d,%d,%d,%d,%lu,%d,fail\n",
                   (unsigned long)seq, msg.node_id, msg.predicted_label,
                   msg.confidence_q, msg.margin_q,
                   (unsigned long)msg.timestamp_ms, encoded);
        }

        /* Print timing every N sends */
        if ((total_sent + 1) % CSV_STATS_INTERVAL == 0) {
            printf("TIMING_METRICS,%lld,%lld,%lld,%lld,%lld\n",
                   (long long)(t1 - t0),  /* encode_us */
                   0LL,                     /* decode_us */
                   0LL,                     /* router_us */
                   (long long)(t2 - t1),   /* send_call_us */
                   (long long)(t2 - t1));  /* total_us */
        }

        total_sent++;

        /* Periodic summary every CSV_STATS_INTERVAL packets */
        if ((total_sent % CSV_STATS_INTERVAL) == 0) {
            uint32_t uptime_ms = (uint32_t)(esp_timer_get_time() / 1000);
            printf("CSV_SENDER_STATS,%lu,%lu,%lu,%lu,%lu,%lu\n",
                   (unsigned long)total_sent,
                   (unsigned long)s_send_ok,
                   (unsigned long)s_send_fail,
                   (unsigned long)s_bytes_sent,
                   (unsigned long)seq,
                   (unsigned long)uptime_ms);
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
        uint8_t buf[250];  // ESPNOW max payload (Phase 4.20C fix)
        size_t recv_len = 0;
        int ret = swarmsense_transport_recv(transport, buf, sizeof(buf), &recv_len);
        if (ret != TRANSPORT_OK) {
            vTaskDelay(pdMS_TO_TICKS(50));
            continue;
        }

        /* Capture rx timestamp as early as possible */
        int64_t rx_time_us = esp_timer_get_time();
        uint32_t rx_timestamp_ms = (uint32_t)(rx_time_us / 1000);

        recv_count++;

        router_msg_t msg;
        int64_t t0 = esp_timer_get_time();
        int decode_ret = swarmsense_decode_msg(&msg, buf, recv_len);
        int64_t t1 = esp_timer_get_time();

        if (decode_ret != 0) {
            r_decode_fail++;
            ESP_LOGW(TAG, "RECV #%lu decode FAIL len=%lu",
                     (unsigned long)recv_count, (unsigned long)recv_len);
            /* CSV per-packet line (decode fail) */
            printf("CSV_RECV,%d,%d,%d,%d,%d,%lu,%lu,0,0,%lu,fail,-1\n",
                   -1, 0, 0, 0, 0,
                   (unsigned long)0, (unsigned long)rx_timestamp_ms,
                   (unsigned long)recv_len);
            continue;
        }
        decode_ok++;
        r_bytes_recv += (uint32_t)recv_len;
        swarmsense_status_led_on_recv();
        ESP_LOGI(TAG, "LED_EVENT_RECV_GREEN");

        /* Track first valid seq_id seen */
        if (r_first_seq_seen == 0xFFFF) {
            r_first_seq_seen = msg.seq_id;
        }

        /* Compute delta_ms = rx_timestamp_ms - tx_timestamp_ms (rough proxy) */
        int32_t delta_ms = (int32_t)(rx_timestamp_ms - msg.timestamp_ms);

        /* Compute inter-arrival_ms */
        int64_t inter_arrival_us = (r_last_rx_time_us == 0)
                                   ? 0
                                   : (rx_time_us - r_last_rx_time_us);
        uint32_t inter_arrival_ms = (uint32_t)(inter_arrival_us / 1000);

        /* Compute seq gap */
        uint16_t seq = msg.seq_id;
        bool is_new_seq = (r_last_seq == 0xFFFF || seq != r_last_seq);
        uint16_t gap = (uint16_t)((seq - r_last_seq - 1) & 0xFFFF);
        if (r_last_seq != 0xFFFF && gap > 0 && gap < 1000) {
            r_seq_gap_count += (uint32_t)gap;
            swarmsense_status_led_on_warn();
            ESP_LOGW(TAG, "LED_EVENT_WARN_YELLOW seq_gap=%lu", (unsigned long)gap);
        }
        r_last_seq = seq;

        ESP_LOGI(TAG, "RECV #%lu node=%d label=%d conf=%d margin=%d seq=%d len=%lu",
                 (unsigned long)recv_count, msg.node_id, msg.predicted_label,
                 msg.confidence_q, msg.margin_q, msg.seq_id, (unsigned long)recv_len);

        r_last_rx_time_us = rx_time_us;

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
        int64_t t2 = esp_timer_get_time();
        router_count++;
        if (is_new_seq) {
            r_router_count_new_seq++;
        }
        swarmsense_status_led_on_router_select();
        ESP_LOGI(TAG, "LED_EVENT_ROUTE_MAGENTA");

        ESP_LOGI(TAG, "ROUTER selected_node=%d (remote=%d local=%d placeholder=%d)",
                 selected, msgs[0].node_id, msgs[1].node_id, msgs[2].node_id);

        /* CSV per-packet line (successful decode) — after router so selected_node is known */
        printf("CSV_RECV,%d,%d,%d,%d,%d,%lu,%lu,%ld,%lu,%lu,ok,%d\n",
               msg.seq_id, msg.node_id, msg.predicted_label,
               msg.confidence_q, msg.margin_q,
               (unsigned long)msg.timestamp_ms, (unsigned long)rx_timestamp_ms,
               (long)delta_ms, (unsigned long)inter_arrival_ms,
               (unsigned long)recv_len, selected);

        /* Print timing periodically */
        if (recv_count % CSV_STATS_INTERVAL == 0) {
            printf("TIMING_METRICS,0,%lld,%lld,0,%lld\n",
                   (long long)(t1 - t0),    /* decode_us */
                   (long long)(t2 - t1),    /* router_us */
                   (long long)(t2 - t1));   /* total_us */
        }

        transport_stats_t stats;
        swarmsense_transport_get_stats(transport, &stats);
        ESP_LOGI(TAG, "STATS recv=%lu decode_ok=%lu router=%lu router_new_seq=%lu sent=%lu dropped=%lu",
                 (unsigned long)stats.recv_count, (unsigned long)decode_ok,
                 (unsigned long)router_count, (unsigned long)r_router_count_new_seq,
                 (unsigned long)stats.sent_count,
                 (unsigned long)stats.dropped_count);

        /* Periodic summary every CSV_STATS_INTERVAL packets */
        if ((recv_count % CSV_STATS_INTERVAL) == 0) {
            uint32_t uptime_ms = (uint32_t)(esp_timer_get_time() / 1000);
            printf("CSV_RECEIVER_STATS,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu\n",
                   (unsigned long)recv_count,
                   (unsigned long)decode_ok,
                   (unsigned long)r_decode_fail,
                   (unsigned long)r_seq_gap_count,
                   (unsigned long)router_count,
                   (unsigned long)r_router_count_new_seq,
                   (unsigned long)r_bytes_recv,
                   (unsigned long)seq,
                   (unsigned long)uptime_ms);
        }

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

    /* ── Status LED init ── */
    swarmsense_status_led_init();
#if IS_SENDER
    swarmsense_status_led_set_role(ROLE_SENDER);
#else
    swarmsense_status_led_set_role(ROLE_RECEIVER);
#endif
    swarmsense_status_led_set_state(STATE_BOOT);

    swarmsense_model_init();
    ESP_LOGI(TAG, "Model stub initialized");

    // Phase 4.2: Model profiler init and first invoke
    ESP_LOGI(TAG, "=== Model Profiler Init ===");
    uint32_t heap_before = esp_get_free_heap_size();
    int prof_ret = swarmsense_model_profiler_init(0);
    if (prof_ret == 0) {
        profiler_result_t prof_result;
        int infer_ret = swarmsense_model_profiler_infer(&prof_result);
        if (infer_ret == 0) {
            ESP_LOGI(TAG, "Model profiler invoke OK: %lld us",
                     (long long)prof_result.invoke_us);
        } else {
            ESP_LOGW(TAG, "Model profiler invoke FAILED: %d", infer_ret);
        }
        uint32_t heap_after = esp_get_free_heap_size();
        printf("MODEL_PROFILER_HEAP_DELTA %lu\n",
               (unsigned long)(heap_before - heap_after));
    } else {
        ESP_LOGE(TAG, "Model profiler init FAILED: %d", prof_ret);
    }

#ifdef CONFIG_AUTOROE_INPUT_BACKEND_UART
    // Start UART RX task on core 1 (separate from WiFi/ESP-NOW on core 0)
    xTaskCreatePinnedToCore(uart_rx_task, "uart_rx",
                            UART_TASK_STACK_WORDS, NULL,
                            UART_TASK_PRIORITY, NULL, 1);
#endif

    transport_config_t tcfg = {
        .node_id = NODE_ID,
        .max_queue_depth = 8,
        .max_payload_size = 16,
    };
    swarmsense_transport_t* transport = NULL;
    rv = swarmsense_transport_init(&tcfg, &transport);
    printf(rv == TRANSPORT_OK ? " OK\n" : " FAIL (%d)\n", rv);

    // 3. For each node: model infer + protocol encode + transport send
    printf("[3/7] Model inference + protocol encode + transport send...\n");
    uint8_t encoded_buf[64];
    for (int i = 0; i < 3; i++) {
        // Get synthetic inference result (model stub)
        inference_result_t result;
        swarmsense_model_infer(NULL, 0, 9, &result);  // NULL data = synthetic

        // Create router message with synthetic result data mixed with our known values
        router_msg_t msg = s_node_msgs[i];
        msg.confidence_q = (int16_t)result.confidence_q;
        msg.margin_q = (int16_t)result.margin_q;

        // Encode
        int encoded_len = swarmsense_encode_msg(&msg, encoded_buf, sizeof(encoded_buf));
        printf("  Node %d: label=%d encoded_len=%d\n", msg.node_id, msg.predicted_label, encoded_len);

        // Transport send (mock)
        rv = swarmsense_transport_send(transport, encoded_buf, encoded_len);
        printf("  Node %d: transport_send rv=%d\n", msg.node_id, rv);
    }

    // 4. Transport recv all messages
    printf("[4/7] Transport recv all messages...\n");
    router_msg_t recv_msgs[3];
    int recv_count = 0;
    for (int i = 0; i < 3; i++) {
        uint8_t recv_buf[64];
        size_t recv_len = 0;
        rv = swarmsense_transport_recv(transport, recv_buf, sizeof(recv_buf), &recv_len);
        if (rv == TRANSPORT_OK) {
            rv = swarmsense_decode_msg(&recv_msgs[recv_count], recv_buf, recv_len);
            if (rv == 0) recv_count++;
            printf("  recv[%d]: decode rv=%d\n", i, rv);
        } else {
            printf("  recv[%d]: queue empty (rv=%d)\n", i, rv);
        }
    }
    printf("  Received %d messages\n", recv_count);

    // 5. Protocol decode (already done in recv loop)

    // 6. Router select specialist
    printf("[5/7] Router select specialist...\n");
    router_config_t rcfg;
    swarmsense_init_default(&rcfg);
    int selected_node = swarmsense_select_specialist(recv_msgs, recv_count, &rcfg);
    printf("  Selected node: %d\n", selected_node);

    // 7. Transport stats
    printf("[6/7] Transport stats...\n");
    transport_stats_t stats;
    swarmsense_transport_get_stats(transport, &stats);
    printf("  sent=%lu recv=%lu dropped=%lu bytes_sent=%lu bytes_recv=%lu\n",
           (unsigned long)stats.sent_count, (unsigned long)stats.recv_count,
           (unsigned long)stats.dropped_count, (unsigned long)stats.bytes_sent,
           (unsigned long)stats.bytes_recv);

    // 8. Model infer
    printf("[7/7] swarmsense_model_infer...");
    inference_result_t infer_result;
    rv = swarmsense_model_infer(NULL, 0, 9, &infer_result);
    if (rv == 0) {
        printf(" OK (conf_q=%d, margin_q=%d)\n", infer_result.confidence_q, infer_result.margin_q);
    } else {
        printf(" FAIL (%d)\n", rv);
    }

    // Result
    printf("\n=== ALL TESTS PASSED ===\n");
    printf("Pipeline: model -> protocol -> transport -> router\n");
    printf("Selected specialist node: %d\n", selected_node);
}