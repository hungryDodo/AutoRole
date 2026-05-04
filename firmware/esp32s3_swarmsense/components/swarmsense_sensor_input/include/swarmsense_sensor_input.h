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

// UART wire format constants (from tools/autorole_uart_injector.py)
// Frame format: magic(2) + version(1) + dtype(1) + seq(2) + len(2) + payload(N) + crc(4)
#define UART_FRAME_MAGIC   0x5345  // 'SE' — 2-byte magic
#define UART_FRAME_VERSION 0x01        // version byte
#define UART_DTYPE_FLOAT32 0          // payload is float32
#define UART_DTYPE_INT8    1          // payload is int8
#define UART_HEADER_BYTES  8          // magic(2) + version(1) + dtype(1) + seq(2) + len(2)
#define UART_CRC_BYTES     4          // CRC32 at end of frame
#define UART_PAYLOAD_LEN_FLOAT32 10800 // 100 * 27 * 4
#define UART_PAYLOAD_LEN_INT8    2700  // 100 * 27 * 1
#define UART_FRAME_LEN_FLOAT32  (UART_HEADER_BYTES + UART_PAYLOAD_LEN_FLOAT32 + UART_CRC_BYTES) // 10812
#define UART_FRAME_LEN_INT8      (UART_HEADER_BYTES + UART_PAYLOAD_LEN_INT8 + UART_CRC_BYTES)    // 2712

// CNN1D_SMALL input shape
#define CNN1D_SMALL_TIMESTEPS 100
#define CNN1D_SMALL_CHANNELS  27

// Error codes
#define SENSOR_INPUT_OK              0
#define SENSOR_INPUT_TIMEOUT        -1
#define SENSOR_INPUT_CRC_ERROR      -2
#define SENSOR_INPUT_INVALID_FRAME  -3
#define SENSOR_INPUT_DTYPE_MISMATCH  -4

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