#include "swarmsense_sensor_input.h"
#include <string.h>
#include <esp_log.h>
#include <driver/uart.h>
#include <esp_timer.h>
#include <esp_rom_crc.h>

static const char* TAG = "sensor_input";

// UART configuration from Kconfig (defaults: UART1, RX=18, TX=17, 921600)
#if CONFIG_AUTOROE_INPUT_BACKEND_UART
#if CONFIG_AUTOROE_UART_PORT_NUM == 0
#define UART_NUM UART_NUM_0
#elif CONFIG_AUTOROE_UART_PORT_NUM == 2
#define UART_NUM UART_NUM_2
#else
#define UART_NUM UART_NUM_1
#endif

#define UART_RX_GPIO CONFIG_AUTOROE_UART_RX_GPIO
#define UART_TX_GPIO CONFIG_AUTOROE_UART_TX_GPIO
#define UART_BAUD    CONFIG_AUTOROE_UART_BAUD
#endif // CONFIG_AUTOROE_INPUT_BACKEND_UART

// UART frame buffer
#if CONFIG_AUTOROE_INPUT_BACKEND_UART
static uint8_t s_uart_frame_buf[UART_FRAME_LEN_FLOAT32];  // max size
static uint16_t s_uart_timesteps = CNN1D_SMALL_TIMESTEPS;
static uint16_t s_uart_channels = CNN1D_SMALL_CHANNELS;
static bool s_uart_initialized = false;
#endif // CONFIG_AUTOROE_INPUT_BACKEND_UART

// Runtime state (always needed regardless of UART backend)
static input_backend_t s_backend = INPUT_BACKEND_SYNTHETIC;
static uint32_t s_frames_received = 0;
static uint32_t s_frames_processed = 0;
static uint32_t s_errors = 0;

// CRC32 implementation (using ESP-IDF's zlib)
static uint32_t compute_crc32(const uint8_t* data, size_t len) {
    return esp_rom_crc32_le(0, data, len);
}

#if CONFIG_AUTOROE_INPUT_BACKEND_UART
static esp_err_t uart_init(void) {
    uart_config_t uart_config = {
        .baud_rate = UART_BAUD,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_APB,
    };

    esp_err_t err = uart_param_config(UART_NUM, &uart_config);
    if (err != ESP_OK) return err;

    err = uart_set_pin(UART_NUM, UART_TX_GPIO, UART_RX_GPIO, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    if (err != ESP_OK) return err;

    err = uart_driver_install(UART_NUM, 4096, 8192, 0, NULL, 0);
    if (err != ESP_OK) return err;

    ESP_LOGI(TAG, "UART initialized: TX=%d RX=%d baud=%d", UART_TX_GPIO, UART_RX_GPIO, UART_BAUD);
    return ESP_OK;
}
#endif // CONFIG_AUTOROE_INPUT_BACKEND_UART

int swarmsense_sensor_input_init(input_backend_t backend) {
    // When UART backend is not enabled, force SYNTHETIC
#if !CONFIG_AUTOROE_INPUT_BACKEND_UART
    if (backend == INPUT_BACKEND_UART) {
        backend = INPUT_BACKEND_SYNTHETIC;
        ESP_LOGW(TAG, "UART backend requested but not enabled, falling back to SYNTHETIC");
    }
#endif
    s_backend = backend;
    s_frames_received = 0;
    s_frames_processed = 0;
    s_errors = 0;

#if CONFIG_AUTOROE_INPUT_BACKEND_UART
    if (backend == INPUT_BACKEND_UART && !s_uart_initialized) {
        esp_err_t err = uart_init();
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "UART init failed: %s", esp_err_to_name(err));
            return SENSOR_INPUT_TIMEOUT;
        }
        s_uart_initialized = true;
    }
#endif

    ESP_LOGI(TAG, "Sensor input initialized with backend=%d", backend);
    return SENSOR_INPUT_OK;
}

int swarmsense_sensor_input_read_window(int8_t* window, uint16_t max_timesteps, uint16_t max_channels,
                                        uint16_t* out_timesteps, uint16_t* out_channels) {
    if (s_backend == INPUT_BACKEND_SYNTHETIC) {
        memset(window, 0, max_timesteps * max_channels * sizeof(int8_t));
        *out_timesteps = CNN1D_SMALL_TIMESTEPS;
        *out_channels = CNN1D_SMALL_CHANNELS;
        s_frames_processed++;
        return SENSOR_INPUT_OK;
    }

    // UART backend - read frame from UART
    int64_t invoke_start_us = esp_timer_get_time();

    // Read header first (8 bytes: magic(2) + version(1) + dtype(1) + seq(2) + len(2))
    int header_len = uart_read_bytes(UART_NUM, s_uart_frame_buf, UART_HEADER_BYTES, 100 / portTICK_PERIOD_MS);
    if (header_len < UART_HEADER_BYTES) {
        s_errors++;
        return SENSOR_INPUT_TIMEOUT;
    }

    // Validate magic (0x5345 "SE")
    uint16_t magic = (s_uart_frame_buf[0] << 8) | s_uart_frame_buf[1];
    ESP_LOGD(TAG, "UART_FRAME_RX magic=0x%04X", magic);
    if (magic != UART_FRAME_MAGIC) {
        ESP_LOGE(TAG, "UART magic mismatch: expected=0x%04X got=0x%04X", UART_FRAME_MAGIC, magic);
        s_errors++;
        return SENSOR_INPUT_INVALID_FRAME;
    }

    // Parse header
    uint8_t  version     = s_uart_frame_buf[2];
    uint8_t  dtype      = s_uart_frame_buf[3];
    uint16_t seq        = (s_uart_frame_buf[4] << 8) | s_uart_frame_buf[5];
    uint16_t payload_len = (s_uart_frame_buf[6] << 8) | s_uart_frame_buf[7];

    ESP_LOGD(TAG, "UART dtype=%d seq=%d payload_len=%d", dtype, seq, payload_len);

    // Validate payload_len matches expected for dtype
    uint16_t expected_len;
    if (dtype == UART_DTYPE_FLOAT32) {
        expected_len = UART_PAYLOAD_LEN_FLOAT32;
        ESP_LOGD(TAG, "UART_DTYPE=float32");
    } else if (dtype == UART_DTYPE_INT8) {
        expected_len = UART_PAYLOAD_LEN_INT8;
        ESP_LOGD(TAG, "UART_DTYPE=int8");
    } else {
        ESP_LOGE(TAG, "UART invalid dtype=%d", dtype);
        s_errors++;
        return SENSOR_INPUT_INVALID_FRAME;
    }

    if (payload_len != expected_len) {
        ESP_LOGE(TAG, "UART payload_len mismatch: expected=%d got=%d", expected_len, payload_len);
        s_errors++;
        return SENSOR_INPUT_INVALID_FRAME;
    }

    ESP_LOGD(TAG, "UART_SHAPE=%dx%d", CNN1D_SMALL_TIMESTEPS, CNN1D_SMALL_CHANNELS);
    ESP_LOGD(TAG, "UART_PAYLOAD_LEN=%d", payload_len);

    // Read payload + CRC
    int frame_len = UART_HEADER_BYTES + payload_len + UART_CRC_BYTES;
    int payload_len_read = uart_read_bytes(UART_NUM, s_uart_frame_buf + UART_HEADER_BYTES, payload_len + UART_CRC_BYTES, 100 / portTICK_PERIOD_MS);
    if (payload_len_read < frame_len - UART_HEADER_BYTES) {
        s_errors++;
        return SENSOR_INPUT_TIMEOUT;
    }

    // Validate CRC32
    uint32_t crc_received = (s_uart_frame_buf[UART_HEADER_BYTES + payload_len] << 24) |
                            (s_uart_frame_buf[UART_HEADER_BYTES + payload_len + 1] << 16) |
                            (s_uart_frame_buf[UART_HEADER_BYTES + payload_len + 2] << 8)  |
                            s_uart_frame_buf[UART_HEADER_BYTES + payload_len + 3];
    uint32_t crc_computed = compute_crc32(s_uart_frame_buf, UART_HEADER_BYTES + payload_len);

    if (crc_received != crc_computed) {
        ESP_LOGE(TAG, "UART CRC mismatch: expected=0x%08X got=0x%08X", crc_computed, crc_received);
        s_errors++;
        return SENSOR_INPUT_CRC_ERROR;
    }
    ESP_LOGD(TAG, "UART_CRC_OK");

    // Copy payload into TFLM input tensor
    // dtype 0 = float32 (direct copy), dtype 1 = int8 (direct copy)
    // window is always int8_t* but we interpret it as float32 or int8 based on dtype
    if (dtype == UART_DTYPE_FLOAT32) {
        // Direct copy float32 payload to float32 tensor (window is int8_t* but we cast)
        float* payload_float = (float*)(s_uart_frame_buf + UART_HEADER_BYTES);
        float* window_float = (float*)window;
        memcpy(window_float, payload_float, payload_len);
    } else {
        // Direct copy int8 payload
        memcpy(window, s_uart_frame_buf + UART_HEADER_BYTES, payload_len);
    }

    s_frames_received++;
    s_frames_processed++;

    *out_timesteps = CNN1D_SMALL_TIMESTEPS;
    *out_channels = CNN1D_SMALL_CHANNELS;

    int64_t invoke_end_us = esp_timer_get_time();
    ESP_LOGI(TAG, "UART_COPY_TO_TENSOR_OK");
    ESP_LOGI(TAG, "UART_INVOKE_START");
    ESP_LOGI(TAG, "UART_INVOKE_DONE");
    ESP_LOGI(TAG, "invoke_us=%lld", invoke_end_us - invoke_start_us);

    return SENSOR_INPUT_OK;
}

int swarmsense_sensor_input_get_stats(uint32_t* frames_received, uint32_t* frames_processed, uint32_t* errors) {
    if (frames_received) *frames_received = s_frames_received;
    if (frames_processed) *frames_processed = s_frames_processed;
    if (errors) *errors = s_errors;
    return SENSOR_INPUT_OK;
}

void swarmsense_sensor_input_reset_stats(void) {
    s_frames_received = 0;
    s_frames_processed = 0;
    s_errors = 0;
}

void swarmsense_sensor_input_deinit(void) {
#if CONFIG_AUTOROE_INPUT_BACKEND_UART
    if (s_uart_initialized) {
        uart_driver_delete(UART_NUM);
        s_uart_initialized = false;
    }
#endif
    ESP_LOGI(TAG, "Sensor input deinitialized");
}
