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
#include "esp_timer.h"
#include "esp_heap_caps.h"

#include "swarmsense_router.h"
#include "swarmsense_protocol.h"
#include "swarmsense_model.h"
#include "swarmsense_transport.h"
#include "swarmsense_status_led.h"
#include "swarmsense_model_profiler.h"
#include "swarmsense_cw_gossip.h"
#include "swarmsense_power_mode.h"

#if CONFIG_AUTOROE_INPUT_BACKEND_UART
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

#if CONFIG_AUTOROE_ENABLE_UDP_REPLAY
// NOTE: UDP_REPLAY not board-measured in this phase
#include "swarmsense_udp_replay.h"

#define UDP_REPLAY_TASK_STACK_WORDS 4096
#define UDP_REPLAY_TASK_PRIORITY     5

static void udp_replay_rx_task(void* arg) {
    (void)arg;
    ESP_LOGI("udp_replay_task", "UDP_REPLAY_TASK_START port=%d",
             CONFIG_AUTOROE_UDP_REPLAY_PORT);

    printf("AUTOROE_BACKEND=UDP_REPLAY\n");

    // NOTE: UDP_REPLAY not board-measured in this phase
    int init_ret = swarmsense_udp_replay_init(CONFIG_AUTOROE_UDP_REPLAY_PORT);
    if (init_ret != 0) {
        ESP_LOGE("udp_replay_task", "UDP_REPLAY init failed: %d", init_ret);
        printf("UDP_REPLAY_INIT_FAILED\n");
        return;
    }

    float window_buf[CNN1D_SMALL_TIMESTEPS * CNN1D_SMALL_CHANNELS];
    int window_count = 0;

    while (1) {
        size_t n_samples = CNN1D_SMALL_TIMESTEPS * CNN1D_SMALL_CHANNELS;
        int ret = swarmsense_udp_replay_recv(window_buf, &n_samples);

        if (ret == 0) {
            window_count++;
            printf("UDP_REPLAY_INVOKE_START window=%d samples=%zu\n", window_count, n_samples);

            profiler_result_t prof_result;
            int infer_ret = swarmsense_model_profiler_infer(&prof_result);

            if (infer_ret == 0) {
                printf("UDP_REPLAY_INVOKE_DONE invoke_us=%lld window=%d\n",
                       (long long)prof_result.invoke_us, window_count);
            } else {
                printf("UDP_REPLAY_INVOKE_FAILED status=%d window=%d\n",
                       infer_ret, window_count);
            }
        } else {
            vTaskDelay(pdMS_TO_TICKS(50));
        }
    }
}
#endif /* CONFIG_AUTOROE_ENABLE_UDP_REPLAY */

static const char* TAG = "swarmsense";

#if CONFIG_AUTOROE_ROLE_RECEIVER
#define AUTOROE_ROLE_RECEIVER 1
#endif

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

/* ── CW-Gossip best-message state (receiver) ── */
static cw_gossip_msg_t s_best_gossip_msg;
static bool s_best_gossip_valid = false;
static int s_gossip_update_count = 0;

/* ── BOOT metric (printed once after init) ── */
static void print_boot_metrics(void)
{
    size_t free_heap = esp_get_free_heap_size();
    size_t min_free = esp_get_minimum_free_heap_size();
    printf("BOOT_METRICS,%zu,%zu,%s,%d\n",
           free_heap, min_free, ROLE_NAME, NODE_ID);
}

/* ── LED state string by power mode ── */
static const char* led_state_for_mode(void)
{
    #if CONFIG_AUTOROE_POWER_MODE_IDLE_LED_OFF
        return "off";
    #elif CONFIG_AUTOROE_POWER_MODE_IDLE_LED_RED
        return "red";
    #elif CONFIG_AUTOROE_POWER_MODE_IDLE_LED_WHITE
        return "white";
    #else
        return "auto";
    #endif
}

/* ── Power mode string from kconfig ── */
static const char* power_mode_kconfig_string(void)
{
    #if CONFIG_AUTOROE_POWER_MODE_IDLE_LED_OFF
        return "IDLE_LED_OFF";
    #elif CONFIG_AUTOROE_POWER_MODE_IDLE_LED_RED
        return "IDLE_LED_RED";
    #elif CONFIG_AUTOROE_POWER_MODE_IDLE_LED_WHITE
        return "IDLE_LED_WHITE";
    #elif CONFIG_AUTOROE_POWER_MODE_MODEL_LOOP
        return "MODEL_LOOP";
    #elif CONFIG_AUTOROE_POWER_MODE_ESPNOW_TX_PERIODIC
        return "ESPNOW_TX_PERIODIC";
    #elif CONFIG_AUTOROE_POWER_MODE_ESPNOW_RX_IDLE
        return "ESPNOW_RX_IDLE";
    #elif CONFIG_AUTOROE_POWER_MODE_CW_GOSSIP_PERIODIC
        return "CW_GOSSIP_PERIODIC";
    #elif CONFIG_AUTOROE_POWER_MODE_FLASH_REPLAY_MODEL_LOOP
        return "FLASH_REPLAY_MODEL_LOOP";
    #elif CONFIG_AUTOROE_POWER_MODE_UDP_REPLAY_RX
        return "UDP_REPLAY_RX";
    #else
        return "IDLE_LED_OFF";
    #endif
}

/* ── Board identity log (printed before any init) ── */
static void print_board_identity(void)
{
    uint8_t mac[6];
    esp_read_mac(mac, ESP_MAC_WIFI_STA);
    printf("BOARD_BOOT role=%s power_mode=%s mac=%02X:%02X:%02X:%02X:%02X:%02X node_id=%d\n",
           ROLE_NAME,
           power_mode_kconfig_string(),
           mac[0], mac[1], mac[2], mac[3], mac[4], mac[5],
           CONFIG_AUTOROE_NODE_ID);
    printf("LED_STATE=%s\n", led_state_for_mode());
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
#if CONFIG_AUTOROE_POWER_MODE_ESPNOW_TX_PERIODIC
        /* ── Raw ESP-NOW TX path (no CW-Gossip, no LED blink) ── */
        uint8_t raw_buf[16];
        memset(raw_buf, 0, sizeof(raw_buf));
        raw_buf[0] = (uint8_t)(seq & 0xFF);
        raw_buf[1] = (uint8_t)((seq >> 8) & 0xFF);

        int ret = swarmsense_transport_send(transport, raw_buf, sizeof(raw_buf));

        if (ret == TRANSPORT_OK) {
            s_send_ok++;
            s_bytes_sent += (uint32_t)sizeof(raw_buf);
        } else {
            s_send_fail++;
            ESP_LOGW(TAG, "SEND FAIL seq=%lu ret=%d", (unsigned long)seq, ret);
        }
#else
        /* ── CW-Gossip path ── */
        cw_gossip_msg_t gossip_msg;
        gossip_msg.version = CW_GOSSIP_MSG_VERSION;
        gossip_msg.node_id = (uint8_t)NODE_ID;
        gossip_msg.seq = (uint16_t)(seq & 0xFFFF);
        gossip_msg.label = (uint8_t)(seq % 6);
        gossip_msg.confidence_q = 800;
        gossip_msg.margin_q = 512;
        gossip_msg.weight = 200;
        gossip_msg.flags = 0;
        gossip_msg.crc16 = 0; /* placeholder, filled by encode */

        uint8_t gossip_buf[64];
        int encoded = encode_cw_gossip_msg(&gossip_msg, gossip_buf, sizeof(gossip_buf));

        if (encoded < 0) {
            vTaskDelay(pdMS_TO_TICKS(SEND_INTERVAL_MS));
            continue;
        }

        int ret = swarmsense_transport_send(transport, gossip_buf, (size_t)encoded);

        if (ret == TRANSPORT_OK) {
            s_send_ok++;
            s_bytes_sent += (uint32_t)encoded;
#if !CONFIG_AUTOROE_POWER_MODE_CW_GOSSIP_PERIODIC
            swarmsense_status_led_on_send();
            ESP_LOGI(TAG, "LED_EVENT_SEND_BLUE");
#endif
            ESP_LOGI(TAG, "CW_GOSSIP_SEND node=%d seq=%lu label=%d confidence=%d margin=%d len=%d",
                     gossip_msg.node_id, (unsigned long)seq,
                     gossip_msg.label, gossip_msg.confidence_q,
                     gossip_msg.margin_q, encoded);
            printf("CSV_GOSSIP_SEND,%lu,%d,%d,%d,%d,%d\n",
                   (unsigned long)seq, gossip_msg.node_id, gossip_msg.label,
                   gossip_msg.confidence_q, gossip_msg.margin_q, encoded);
        } else {
            s_send_fail++;
            ESP_LOGW(TAG, "SEND FAIL seq=%lu ret=%d", (unsigned long)seq, ret);
            printf("CSV_GOSSIP_SEND,%lu,%d,%d,%d,%d,%d,fail\n",
                   (unsigned long)seq, gossip_msg.node_id, gossip_msg.label,
                   gossip_msg.confidence_q, gossip_msg.margin_q, encoded);
        }
#endif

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

        total_sent++;
        seq++;
        vTaskDelay(pdMS_TO_TICKS(SEND_INTERVAL_MS));
    }
}

static void receiver_task(void* arg)
{
    swarmsense_transport_t* transport = (swarmsense_transport_t*)arg;
    uint32_t recv_count = 0;
    uint32_t decode_ok = 0;
    uint32_t r_decode_fail = 0;
    bool pass_printed = false;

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

#if CONFIG_AUTOROE_POWER_MODE_ESPNOW_RX_IDLE
        /* ── Raw ESP-NOW RX path (no CW-Gossip, no LED blink) ── */
        printf("RAW_ESPNOW_RX_ONLY seq=%lu len=%lu\n",
               (unsigned long)recv_count, (unsigned long)recv_len);
        r_bytes_recv += (uint32_t)recv_len;
        r_last_rx_time_us = rx_time_us;
        decode_ok++;
#else
        /* ── CW-Gossip decode path ── */
        cw_gossip_msg_t gossip_msg;
        int64_t t0 = esp_timer_get_time();
        int decode_ret = decode_cw_gossip_msg(&gossip_msg, buf, recv_len);
        int64_t t1 = esp_timer_get_time();

        if (decode_ret != 0) {
            /* Fallback: try legacy router_msg_t decode */
            ESP_LOGW(TAG, "CW_GOSSIP_RECV #%lu decode FAIL, trying legacy path",
                     (unsigned long)recv_count);
            router_msg_t msg;
            decode_ret = swarmsense_decode_msg(&msg, buf, recv_len);
            if (decode_ret != 0) {
                r_decode_fail++;
                ESP_LOGW(TAG, "RECV #%lu decode FAIL len=%lu (both paths failed)",
                         (unsigned long)recv_count, (unsigned long)recv_len);
                continue;
            }
            /* Legacy path: copy to gossip_msg for unified handling */
            gossip_msg.version = CW_GOSSIP_MSG_VERSION;
            gossip_msg.node_id = msg.node_id;
            gossip_msg.seq = msg.seq_id;
            gossip_msg.label = msg.predicted_label;
            gossip_msg.confidence_q = msg.confidence_q;
            gossip_msg.margin_q = msg.margin_q;
            gossip_msg.weight = 0;
            gossip_msg.flags = 0;
            ESP_LOGI(TAG, "LEGACY_RECV node=%d label=%d conf=%d",
                     msg.node_id, msg.predicted_label, msg.confidence_q);
        }

        ESP_LOGI(TAG, "CW_GOSSIP_RECV #%lu node=%d label=%d conf=%d margin=%d seq=%d len=%lu",
                 (unsigned long)recv_count, gossip_msg.node_id, gossip_msg.label,
                 gossip_msg.confidence_q, gossip_msg.margin_q, gossip_msg.seq,
                 (unsigned long)recv_len);

        /* ── CW-Gossip update: keep highest-confidence message ── */
        bool updated = false;
        if (!s_best_gossip_valid ||
            gossip_msg.confidence_q > s_best_gossip_msg.confidence_q) {
            s_best_gossip_msg = gossip_msg;
            s_best_gossip_valid = true;
            updated = true;
            s_gossip_update_count++;
            ESP_LOGI(TAG, "CW_GOSSIP_UPDATE best_conf=%d best_label=%d (updated=%d)",
                     s_best_gossip_msg.confidence_q, s_best_gossip_msg.label, updated);
        }

        /* ── CW-Gossip decision: use current best as decided label ── */
        uint8_t decided_label = s_best_gossip_msg.label;
        ESP_LOGI(TAG, "CW_GOSSIP_DECISION label=%d conf=%d node=%d",
                 decided_label, s_best_gossip_msg.confidence_q, s_best_gossip_msg.node_id);

        decode_ok++;
        r_bytes_recv += (uint32_t)recv_len;
#if !CONFIG_AUTOROE_POWER_MODE_CW_GOSSIP_PERIODIC
        swarmsense_status_led_on_recv();
        ESP_LOGI(TAG, "LED_EVENT_RECV_GREEN");
#endif

        r_last_rx_time_us = rx_time_us;

        /* Print timing periodically */
        if (recv_count % CSV_STATS_INTERVAL == 0) {
            printf("TIMING_METRICS,0,%lld,0,0,%lld\n",
                   (long long)(t1 - t0),
                   (long long)(t1 - t0));
        }

        transport_stats_t stats;
        swarmsense_transport_get_stats(transport, &stats);
        ESP_LOGI(TAG, "STATS recv=%lu decode_ok=%lu gossip_updates=%lu sent=%lu dropped=%lu",
                 (unsigned long)stats.recv_count, (unsigned long)decode_ok,
                 (unsigned long)s_gossip_update_count,
                 (unsigned long)stats.sent_count,
                 (unsigned long)stats.dropped_count);

        /* Periodic summary every CSV_STATS_INTERVAL packets */
        if ((recv_count % CSV_STATS_INTERVAL) == 0) {
            uint32_t uptime_ms = (uint32_t)(esp_timer_get_time() / 1000);
            printf("CSV_RECEIVER_STATS,%lu,%lu,%lu,%lu,%lu,%lu,%lu\n",
                   (unsigned long)recv_count,
                   (unsigned long)decode_ok,
                   (unsigned long)r_decode_fail,
                   (unsigned long)s_gossip_update_count,
                   (unsigned long)r_bytes_recv,
                   (unsigned long)decided_label,
                   (unsigned long)uptime_ms);
        }

        if (!pass_printed && decode_ok >= 1) {
            ESP_LOGI(TAG, "*** PASS — CW-Gossip ESP-NOW test succeeded ***");
            ESP_LOGI(TAG, "  Remote node_id=%d, label=%d, conf=%d, margin=%d",
                     gossip_msg.node_id, gossip_msg.label,
                     gossip_msg.confidence_q, gossip_msg.margin_q);
            ESP_LOGI(TAG, "  Decided label=%d", decided_label);
            pass_printed = true;
        }
#endif
    }
}

/*
 * autorole_led_apply_final_state — single point for final LED state.
 * Called once after all init/blink/demo logic. No later code may
 * call led_off/clear for idle modes.
 */
static void autorole_led_apply_final_state(power_mode_t mode)
{
    switch (mode) {
    case POWER_MODE_IDLE_LED_WHITE:
        /* Use persistent RMT hold — channel stays enabled, GPIO stays driven */
        led_set_persistent(255, 255, 255);
        printf("LED_FINAL_STATE=white_persistent\n");
        break;
    case POWER_MODE_IDLE_LED_OFF:
        led_off();
        printf("LED_FINAL_STATE=off_persistent\n");
        break;
    case POWER_MODE_IDLE_LED_RED:
        led_set_persistent(255, 0, 0);
        printf("LED_FINAL_STATE=red_persistent\n");
        break;
    case POWER_MODE_ESPNOW_TX_PERIODIC:
    case POWER_MODE_ESPNOW_RX_IDLE:
    case POWER_MODE_CW_GOSSIP_PERIODIC:
        led_off();
        printf("LED_FINAL_STATE=off_persistent\n");
        break;
    default:
        /* Non-idle modes manage their own LED state */
        break;
    }
}

void app_main(void)
{
    ESP_LOGI(TAG, "=== SwarmSense ESP-NOW Two-Node Smoke ===");

    /* ── Board identity — printed before any init ── */
    print_board_identity();

    ESP_LOGI(TAG, "Role: %s", ROLE_NAME);
    ESP_LOGI(TAG, "Node ID: %d", NODE_ID);

    print_mac();

    /* ── Status LED init ── */
    swarmsense_status_led_init();
    printf("LED_HW_INIT gpio=%d driver=led_strip brightness=%d\n",
           CONFIG_AUTOROE_STATUS_LED_GPIO, CONFIG_AUTOROE_STATUS_LED_BRIGHTNESS);
#if IS_SENDER
    swarmsense_status_led_set_role(ROLE_SENDER);
#else
    swarmsense_status_led_set_role(ROLE_RECEIVER);
#endif
    swarmsense_status_led_set_state(STATE_BOOT);

    swarmsense_model_init();
    ESP_LOGI(TAG, "Model stub initialized");

    // Phase 4.2: Model profiler init and first invoke
    // Only for MODEL_LOOP mode — other modes skip profiler entirely
    #if defined(CONFIG_AUTOROE_POWER_MODE_MODEL_LOOP)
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
    #else
    ESP_LOGI(TAG, "Model profiler init SKIPPED for radio-disabled mode");
    #endif

#if CONFIG_AUTOROE_INPUT_BACKEND_UART
    // Start UART RX task on core 1 (separate from WiFi/ESP-NOW on core 0)
    xTaskCreatePinnedToCore(uart_rx_task, "uart_rx",
                            UART_TASK_STACK_WORDS, NULL,
                            UART_TASK_PRIORITY, NULL, 1);
#endif

#if CONFIG_AUTOROE_ENABLE_UDP_REPLAY
    // NOTE: UDP_REPLAY not board-measured in this phase
    xTaskCreatePinnedToCore(udp_replay_rx_task, "udp_replay_rx",
                            UDP_REPLAY_TASK_STACK_WORDS, NULL,
                            UDP_REPLAY_TASK_PRIORITY, NULL, 1);
#endif

    /* ── Radio init: only for modes that need ESP-NOW/WiFi ── */
    #if CONFIG_AUTOROE_POWER_MODE_ESPNOW_TX_PERIODIC \
        || CONFIG_AUTOROE_POWER_MODE_ESPNOW_RX_IDLE \
        || CONFIG_AUTOROE_POWER_MODE_CW_GOSSIP_PERIODIC
    transport_config_t tcfg = {
        .node_id = NODE_ID,
        .max_queue_depth = 8,
        .max_payload_size = 16,
    };
    swarmsense_transport_t* transport = NULL;
    int ret = swarmsense_transport_init(&tcfg, &transport);
    if (ret != TRANSPORT_OK) {
        ESP_LOGE(TAG, "Transport init failed: %d", ret);
        swarmsense_status_led_on_error();
        ESP_LOGI(TAG, "LED_EVENT_ERROR_RED");
        return;
    }
    ESP_LOGI(TAG, "Transport initialized (ESP-NOW broadcast)");
    #else
    ESP_LOGI(TAG, "RADIO_DISABLED: transport init skipped for this power mode");
    swarmsense_transport_t* transport = NULL;
    (void)transport;  /* suppress unused variable warning */
    #endif
    print_boot_metrics();

#if CONFIG_AUTOROE_IDENTIFY_BLINK
    /* ── Identify blink: physical board identification before measurement ── */
    if (IS_SENDER) {
        /* Sender blinks once: 500 ms green on, 500 ms off */
        led_set_color(0, 255, 0);
        vTaskDelay(pdMS_TO_TICKS(500));
        led_off();
        vTaskDelay(pdMS_TO_TICKS(500));
    } else {
        /* Receiver blinks twice: 2× (500 ms green on, 500 ms off) */
        for (int i = 0; i < 2; i++) {
            led_set_color(0, 255, 0);
            vTaskDelay(pdMS_TO_TICKS(500));
            led_off();
            if (i < 1) {
                vTaskDelay(pdMS_TO_TICKS(500));
            }
        }
    }
    /* Ensure LED is off before formal measurement begins */
    led_off();
#endif /* CONFIG_AUTOROE_IDENTIFY_BLINK */

    /* ── Power profiling mode markers ── */
    #if CONFIG_AUTOROE_POWER_MODE_IDLE_LED_OFF
        printf("POWER_MODE_START role=%s mode=IDLE_LED_OFF\n", ROLE_NAME);
        printf("RADIO_DISABLED\n");
        printf("LED_STATE=off\n");
        power_mode_t active_mode = POWER_MODE_IDLE_LED_OFF;
    #elif CONFIG_AUTOROE_POWER_MODE_IDLE_LED_RED
        printf("POWER_MODE_START role=%s mode=IDLE_LED_RED\n", ROLE_NAME);
        printf("LED_STATE=red\n");
        power_mode_t active_mode = POWER_MODE_IDLE_LED_RED;
    #elif CONFIG_AUTOROE_POWER_MODE_IDLE_LED_WHITE
        printf("POWER_MODE_START role=%s mode=IDLE_LED_WHITE\n", ROLE_NAME);
        printf("RADIO_DISABLED\n");
        printf("LED_STATE=white\n");
        power_mode_t active_mode = POWER_MODE_IDLE_LED_WHITE;
    #elif CONFIG_AUTOROE_POWER_MODE_MODEL_LOOP
        printf("POWER_MODE_START role=%s mode=MODEL_LOOP\n", ROLE_NAME);
        printf("RADIO_DISABLED\n");
        printf("POWER_EVENT_START type=MODEL_INVOKE\n");
        power_mode_t active_mode = POWER_MODE_MODEL_LOOP;
    #elif CONFIG_AUTOROE_POWER_MODE_ESPNOW_TX_PERIODIC
        printf("POWER_MODE_START role=%s mode=ESPNOW_TX_PERIODIC payload_bytes=16 interval_ms=%d\n", ROLE_NAME, SEND_INTERVAL_MS);
        printf("POWER_EVENT_START type=ESPNOW_TX\n");
        power_mode_t active_mode = POWER_MODE_ESPNOW_TX_PERIODIC;
    #elif CONFIG_AUTOROE_POWER_MODE_ESPNOW_RX_IDLE
        printf("POWER_MODE_START role=%s mode=ESPNOW_RX_IDLE payload_bytes=16\n", ROLE_NAME);
        power_mode_t active_mode = POWER_MODE_ESPNOW_RX_IDLE;
    #elif CONFIG_AUTOROE_POWER_MODE_CW_GOSSIP_PERIODIC
        printf("POWER_MODE_START role=%s mode=CW_GOSSIP_PERIODIC\n", ROLE_NAME);
        power_mode_t active_mode = POWER_MODE_CW_GOSSIP_PERIODIC;
    #elif CONFIG_AUTOROE_POWER_MODE_FLASH_REPLAY_MODEL_LOOP
        printf("POWER_MODE_START role=%s mode=FLASH_REPLAY_MODEL_LOOP\n", ROLE_NAME);
        power_mode_t active_mode = POWER_MODE_FLASH_REPLAY_MODEL_LOOP;
    #elif CONFIG_AUTOROE_POWER_MODE_UDP_REPLAY_RX
        printf("POWER_MODE_START role=%s mode=UDP_REPLAY_RX\n", ROLE_NAME);
        power_mode_t active_mode = POWER_MODE_UDP_REPLAY_RX;
    #else
        printf("POWER_MODE_START role=%s mode=IDLE_LED_OFF\n", ROLE_NAME);
        printf("RADIO_DISABLED\n");
        power_mode_t active_mode = POWER_MODE_IDLE_LED_OFF;
    #endif

    uint32_t heartbeat_count = 0;

    /* ── LED colour demo: skip for power-measurement modes ── */
    #if !CONFIG_AUTOROE_POWER_MODE_IDLE_LED_OFF \
        && !CONFIG_AUTOROE_POWER_MODE_IDLE_LED_RED \
        && !CONFIG_AUTOROE_POWER_MODE_IDLE_LED_WHITE \
        && !CONFIG_AUTOROE_POWER_MODE_ESPNOW_TX_PERIODIC \
        && !CONFIG_AUTOROE_POWER_MODE_ESPNOW_RX_IDLE \
        && !CONFIG_AUTOROE_POWER_MODE_CW_GOSSIP_PERIODIC
    ESP_LOGI(TAG, "LED demo: cycling colours...");
    status_state_t demo_states[] = {
        STATE_BOOT, STATE_ERROR, STATE_SENDING, STATE_WARN,
        STATE_RECV, STATE_PURPLE, STATE_ROUTING, STATE_PASS, STATE_IDLE
    };
    const char* demo_names[] = {
        "BOOT/white", "ERROR/red", "SEND/blue", "WARN/yellow",
        "RECV/green", "MAGENTA", "ROUTE/magenta", "PASS/off", "IDLE/off"
    };
    for (int i = 0; i < sizeof(demo_states) / sizeof(demo_states[0]); i++) {
        ESP_LOGI(TAG, "  LED demo [%d/%d] = %s",
                 i + 1, (int)(sizeof(demo_states) / sizeof(demo_states[0])),
                 demo_names[i]);
        swarmsense_status_led_set_state(demo_states[i]);
        vTaskDelay(pdMS_TO_TICKS(400));
    }
    ESP_LOGI(TAG, "LED demo complete — entering IDLE");
    #else
    ESP_LOGI(TAG, "LED demo skipped (power measurement mode)");
    #endif

    ESP_LOGI(TAG, "LED_EVENT_PASS_GREEN");

    printf("POWER_HEARTBEAT count=%lu\n", (unsigned long)heartbeat_count);

    /* ── Power mode dispatcher ── */
    #if CONFIG_AUTOROE_POWER_MODE_MODEL_LOOP
        ESP_LOGI(TAG, "Power mode: MODEL_LOOP — continuous inference");
        /* Model loop task runs continuously */
    #elif CONFIG_AUTOROE_POWER_MODE_ESPNOW_TX_PERIODIC
        ESP_LOGI(TAG, "Power mode: ESPNOW_TX_PERIODIC — ESP-NOW periodic transmit");
        #if CONFIG_AUTOROE_ENABLE_CW_GOSSIP
        xTaskCreate(sender_task, "sender", 4096, transport, 5, NULL);
        #endif
    #elif CONFIG_AUTOROE_POWER_MODE_ESPNOW_RX_IDLE
        ESP_LOGI(TAG, "Power mode: ESPNOW_RX_IDLE — ESP-NOW receiver idle");
        #if CONFIG_AUTOROE_ENABLE_CW_GOSSIP
        xTaskCreate(receiver_task, "receiver", 4096, transport, 5, NULL);
        #endif
    #elif CONFIG_AUTOROE_POWER_MODE_CW_GOSSIP_PERIODIC
        ESP_LOGI(TAG, "Power mode: CW_GOSSIP_PERIODIC — CW-Gossip at interval");
        #if CONFIG_AUTOROE_ENABLE_CW_GOSSIP
        #if AUTOROE_ROLE_RECEIVER
        xTaskCreate(receiver_task, "receiver", 4096, transport, 5, NULL);
        #else
        xTaskCreate(sender_task, "sender", 4096, transport, 5, NULL);
        #endif
        #endif
    #elif CONFIG_AUTOROE_POWER_MODE_FLASH_REPLAY_MODEL_LOOP
        ESP_LOGI(TAG, "Power mode: FLASH_REPLAY_MODEL_LOOP — embedded sample replay");
        /* Flash replay loop task placeholder */
    #elif CONFIG_AUTOROE_POWER_MODE_UDP_REPLAY_RX
        ESP_LOGI(TAG, "Power mode: UDP_REPLAY_RX — UDP replay receiver");
        /* UDP replay receiver placeholder */
    #else
        /* IDLE_LED_OFF, IDLE_LED_RED, IDLE_LED_WHITE: no extra tasks needed */
        ESP_LOGI(TAG, "Power mode: IDLE — no specific task launched");
    #endif

/* ── CW-Gossip task creation: only for modes that use radio ── */
    /* CW_GOSSIP_PERIODIC creates sender_task via the power-mode dispatcher above.
     * For ESPNOW_TX_PERIODIC/ESPNOW_RX_IDLE the dispatcher also handles task creation.
     * The unconditional block below is replaced by mode-gated creation: */
    #if 0
    /* placeholder — actual creation is in the power-mode dispatcher above */
    #endif

    /* ── MODEL_LOOP: continuous inference loop with profiling ── */
    #if CONFIG_AUTOROE_POWER_MODE_MODEL_LOOP
        ESP_LOGI(TAG, "MODEL_LOOP: continuous inference loop");
        for (int loop_i = 0; ; loop_i++) {
            profiler_result_t loop_result;
            int loop_ret = swarmsense_model_profiler_infer(&loop_result);
            if (loop_ret == 0) {
                printf("MODEL_PROFILER_RESULT invoke_us=%lld iter=%d\n",
                       (long long)loop_result.invoke_us, loop_i);
            } else {
                ESP_LOGW(TAG, "MODEL_LOOP infer FAILED: %d iter=%d", loop_ret, loop_i);
            }
        }
        printf("POWER_EVENT_END type=MODEL_INVOKE\n");
    #endif

    /* ── ESPNOW_TX_PERIODIC: emit end marker ── */
    #if CONFIG_AUTOROE_POWER_MODE_ESPNOW_TX_PERIODIC
        printf("POWER_EVENT_END type=ESPNOW_TX\n");
    #endif

    /* ── Final LED state: apply once after all init/blink/demo logic ── */
    autorole_led_apply_final_state(active_mode);

    /* ── Idle modes: keep task alive ── */
    #if CONFIG_AUTOROE_POWER_MODE_IDLE_LED_WHITE \
        || CONFIG_AUTOROE_POWER_MODE_IDLE_LED_OFF \
        || CONFIG_AUTOROE_POWER_MODE_IDLE_LED_RED
        vTaskDelay(portMAX_DELAY);
    #endif
}
