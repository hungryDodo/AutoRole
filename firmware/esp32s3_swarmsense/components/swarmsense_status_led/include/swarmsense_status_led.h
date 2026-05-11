#pragma once
#include <stdint.h>
#include <stdbool.h>

typedef enum {
    ROLE_SENDER = 0,
    ROLE_RECEIVER,
} status_role_t;

typedef enum {
    STATE_BOOT = 0,
    STATE_IDLE,
    STATE_SENDING,
    STATE_RECV,
    STATE_ROUTING,
    STATE_ERROR,
    STATE_WARN,
    STATE_PASS,
    STATE_PURPLE,
} status_state_t;

// Initialize LED hardware. Returns true if LED is available.
bool swarmsense_status_led_init(void);

// Set the current role (affects color mapping).
void swarmsense_status_led_set_role(status_role_t role);

// Set current state (triggers color change).
void swarmsense_status_led_set_state(status_state_t state);

// Convenience: notify send event (brief flash)
void swarmsense_status_led_on_send(void);

// Convenience: notify receive event (brief flash)
void swarmsense_status_led_on_recv(void);

// Convenience: notify router selection event
void swarmsense_status_led_on_router_select(void);

// Convenience: notify error
void swarmsense_status_led_on_error(void);

// Convenience: notify warning (seq gap, degraded, etc.)
void swarmsense_status_led_on_warn(void);

// Deinitialize
void swarmsense_status_led_deinit(void);

// ── Phase 4.23a: explicit RGB LED power-mode control ──
// Direct RGB colour setter (bypasses role/state machine)
void led_set_color(uint8_t r, uint8_t g, uint8_t b);

// Convenience colours
void led_off(void);    // all off
void led_red(void);    // solid red
void led_white(void);  // solid white (r=g=b=255)

// Power-mode entry point — call from app_main when a mode starts.
// Respects AUTOROE_POWER_LED_OFF: if set, calls led_off(); otherwise
// shows the requested colour solid.
void led_power_mode(uint8_t r, uint8_t g, uint8_t b);

// Persistent LED: send colour via RMT and keep channel enabled.
// Bypasses led_strip's rmt_disable to prevent GPIO glitch on ESP32-S3.
void led_set_persistent(uint8_t r, uint8_t g, uint8_t b);
