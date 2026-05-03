#ifndef SWARMSENSE_SENSOR_INPUT_H
#define SWARMSENSE_SENSOR_INPUT_H

#include <stdint.h>
#include <stdbool.h>

// Input backend types
typedef enum {
    INPUT_BACKEND_SYNTHETIC = 0,
    INPUT_BACKEND_UART = 1,
    INPUT_BACKEND_HOST_REPLAY = 2,
} input_backend_t;

// UART wire format constants
#define UART_FRAME_MAGIC 0x5345  // 'SE'
#define UART_FRAME_VERSION 0x01
#define UART_MAX_TIMESTEPS 128
#define UART_MAX_CHANNELS 32

// CNN1D_SMALL input shape
#define CNN1D_SMALL_TIMESTEPS 100
#define CNN1D_SMALL_CHANNELS 27

// Error codes
#define SENSOR_INPUT_OK 0
#define SENSOR_INPUT_TIMEOUT -1
#define SENSOR_INPUT_CRC_ERROR -2
#define SENSOR_INPUT_INVALID_FRAME -3

// Initialize sensor input with backend
int swarmsense_sensor_input_init(input_backend_t backend);

// Read a window for model inference (non-blocking for UART)
int swarmsense_sensor_input_read_window(int8_t* window, uint16_t max_timesteps, uint16_t max_channels, uint16_t* out_timesteps, uint16_t* out_channels);

// Get statistics
int swarmsense_sensor_input_get_stats(uint32_t* frames_received, uint32_t* frames_processed, uint32_t* errors);

// Reset statistics
void swarmsense_sensor_input_reset_stats(void);

// Close/deinitialize
void swarmsense_sensor_input_deinit(void);

#endif // SWARMSENSE_SENSOR_INPUT_H