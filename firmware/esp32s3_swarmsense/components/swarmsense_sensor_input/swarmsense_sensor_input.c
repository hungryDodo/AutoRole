#include "swarmsense_sensor_input.h"
#include <string.h>
#include <esp_log.h>
#include <driver/uart.h>

static const char* TAG = "sensor_input";

static input_backend_t s_backend = INPUT_BACKEND_SYNTHETIC;
static uint32_t s_frames_received = 0;
static uint32_t s_frames_processed = 0;
static uint32_t s_errors = 0;

int swarmsense_sensor_input_init(input_backend_t backend) {
    s_backend = backend;
    s_frames_received = 0;
    s_frames_processed = 0;
    s_errors = 0;
    ESP_LOGI(TAG, "Sensor input initialized with backend=%d", backend);
    return SENSOR_INPUT_OK;
}

int swarmsense_sensor_input_read_window(int8_t* window, uint16_t max_timesteps, uint16_t max_channels, uint16_t* out_timesteps, uint16_t* out_channels) {
    if (s_backend == INPUT_BACKEND_SYNTHETIC) {
        // Return synthetic data for testing
        memset(window, 0, max_timesteps * max_channels * sizeof(int8_t));
        *out_timesteps = CNN1D_SMALL_TIMESTEPS;
        *out_channels = CNN1D_SMALL_CHANNELS;
        s_frames_processed++;
        return SENSOR_INPUT_OK;
    }

    // UART backend would read from UART here
    // For now, return not-implemented
    return SENSOR_INPUT_TIMEOUT;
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
    ESP_LOGI(TAG, "Sensor input deinitialized");
}