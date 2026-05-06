/**
 * @file swarmsense_power_mode.h
 * @brief Power profiling mode enumeration
 */
#ifndef SWARMSENSE_POWER_MODE_H
#define SWARMSENSE_POWER_MODE_H

#include <stdint.h>

/**
 * @brief Power profiling modes for energy characterization
 */
typedef enum {
    POWER_MODE_IDLE_LED_OFF,              // WiFi on, no activity
    POWER_MODE_IDLE_LED_RED,              // WiFi on, red LED
    POWER_MODE_IDLE_LED_WHITE,           // WiFi on, white LED
    POWER_MODE_MODEL_LOOP,                // continuous model inference
    POWER_MODE_ESPNOW_TX_PERIODIC,        // ESP-NOW broadcast at interval
    POWER_MODE_ESPNOW_RX_IDLE,            // ESP-NOW receiver idle
    POWER_MODE_CW_GOSSIP_PERIODIC,        // CW-Gossip at interval
    POWER_MODE_FLASH_REPLAY_MODEL_LOOP,   // embedded sample replay
    POWER_MODE_UDP_REPLAY_RX,             // UDP replay receiver
} power_mode_t;

/**
 * @brief Map power mode enum to string representation
 */
static inline const char* power_mode_to_string(power_mode_t mode)
{
    switch (mode) {
        case POWER_MODE_IDLE_LED_OFF:          return "IDLE_LED_OFF";
        case POWER_MODE_IDLE_LED_RED:           return "IDLE_LED_RED";
        case POWER_MODE_IDLE_LED_WHITE:        return "IDLE_LED_WHITE";
        case POWER_MODE_MODEL_LOOP:            return "MODEL_LOOP";
        case POWER_MODE_ESPNOW_TX_PERIODIC:     return "ESPNOW_TX_PERIODIC";
        case POWER_MODE_ESPNOW_RX_IDLE:         return "ESPNOW_RX_IDLE";
        case POWER_MODE_CW_GOSSIP_PERIODIC:     return "CW_GOSSIP_PERIODIC";
        case POWER_MODE_FLASH_REPLAY_MODEL_LOOP: return "FLASH_REPLAY_MODEL_LOOP";
        case POWER_MODE_UDP_REPLAY_RX:          return "UDP_REPLAY_RX";
        default:                                return "UNKNOWN";
    }
}

#endif /* SWARMSENSE_POWER_MODE_H */