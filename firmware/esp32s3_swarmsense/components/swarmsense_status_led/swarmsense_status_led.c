/**
 * @file swarmsense_status_led.c
 * @brief RGB status LED driver for SwarmSense nodes
 *
 * Uses WS2812 (NeoPixel) via led_strip component with RMT backend.
 * Compile-time guard: set CONFIG_AUTOROE_STATUS_LED_ENABLE=n to strip out
 * all LED code so the firmware still builds without hardware LED support.
 *
 * Colour palette (Phase 3.9 — simplified RGB primary colours):
 *   BOOT    = white         (solid)
 *   IDLE    = off
 *   SEND    = blue          (50 ms single pulse)
 *   RECV    = green         (50 ms single pulse)
 *   ROUTE   = white         (50 ms single pulse)
 *   WARN    = yellow        (100 ms single pulse, rate-limited)
 *   ERROR   = red           (solid)
 *   PASS    = off
 */

#include "swarmsense_status_led.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <string.h>

#if CONFIG_AUTOROE_STATUS_LED_ENABLE

/* led_strip header — available when the managed component is pulled in */
#include "led_strip.h"
#include "led_strip_interface.h"
#include "driver/rmt_tx.h"

static const char *TAG = "status_led";

/* ── Colour palette constants (simple RGB primary colours) ── */
#define LED_R_WHITE    255
#define LED_G_WHITE    255
#define LED_B_WHITE    255

#define LED_R_BLUE     0
#define LED_G_BLUE     0
#define LED_B_BLUE     255

#define LED_R_GREEN    0
#define LED_G_GREEN    255
#define LED_B_GREEN    0

#define LED_R_RED       255
#define LED_G_RED       0
#define LED_B_RED       0

#define LED_R_YELLOW    255
#define LED_G_YELLOW    255
#define LED_B_YELLOW    0

#define LED_R_DIM_GREEN 0
#define LED_G_DIM_GREEN 64
#define LED_B_DIM_GREEN 0

#define LED_R_OFF       0
#define LED_G_OFF       0
#define LED_B_OFF       0

#define LED_R_MAGENTA  255
#define LED_G_MAGENTA  0
#define LED_B_MAGENTA  200

/* ── state ── */
static led_strip_handle_t s_strip = NULL;
static bool               s_available = false;
static status_role_t      s_role = ROLE_SENDER;   /* role affects colour selection */
static status_state_t     s_state = STATE_BOOT;

/* ── brightness helper ── */
static inline uint8_t apply_brightness(uint8_t c)
{
    return (uint8_t)((uint16_t)c * (uint16_t)CONFIG_AUTOROE_STATUS_LED_BRIGHTNESS / 255);
}

/* ── internal: push a colour to the strip ── */
static void set_color(uint8_t r, uint8_t g, uint8_t b)
{
    if (!s_strip) return;
    uint8_t br = apply_brightness(r);
    uint8_t bg = apply_brightness(g);
    uint8_t bb = apply_brightness(b);
    /* FMT_GRB → pass as G, R, B */
    printf("LED_HW_SET r=%d g=%d b=%d\n", r, g, b);
    led_strip_set_pixel(s_strip, 0, bg, br, bb);
    printf("LED_HW_REFRESH r=%d g=%d b=%d\n", r, g, b);
    led_strip_refresh(s_strip);
}

/* Run a pulse pattern: N blinks of on_ms each, separated by off_ms */
static void pulse_pattern(uint8_t r, uint8_t g, uint8_t b,
                          int count, int on_ms, int off_ms)
{
    for (int i = 0; i < count; i++) {
        set_color(r, g, b);
        vTaskDelay(pdMS_TO_TICKS(on_ms));
        set_color(LED_R_OFF, LED_G_OFF, LED_B_OFF);
        if (i < count - 1) {
            vTaskDelay(pdMS_TO_TICKS(off_ms));
        }
    }
}

/* ── state -> colour mapping ── */
static void apply_state(status_state_t state)
{
    switch (state) {
    case STATE_BOOT:
        set_color(LED_R_WHITE, LED_G_WHITE, LED_B_WHITE);
        break;
    case STATE_IDLE:
        set_color(LED_R_OFF, LED_G_OFF, LED_B_OFF);
        break;
    case STATE_SENDING:
        set_color(LED_R_BLUE, LED_G_BLUE, LED_B_BLUE);
        break;
    case STATE_RECV:
        set_color(LED_R_GREEN, LED_G_GREEN, LED_B_GREEN);
        break;
    case STATE_ROUTING:
        set_color(LED_R_MAGENTA, LED_G_MAGENTA, LED_B_MAGENTA);
        break;
    case STATE_ERROR:
        set_color(LED_R_RED, LED_G_RED, LED_B_RED);
        break;
    case STATE_WARN:
        set_color(LED_R_YELLOW, LED_G_YELLOW, LED_B_YELLOW);
        break;
    case STATE_PASS:
        set_color(LED_R_OFF, LED_G_OFF, LED_B_OFF);
        break;
    case STATE_PURPLE:
        set_color(LED_R_WHITE, LED_G_WHITE, LED_B_WHITE);
        break;
    }
}

/* ── public API ── */

bool swarmsense_status_led_init(void)
{
    ESP_LOGI(TAG, "Initialising status LED on GPIO %d (brightness %d)",
             CONFIG_AUTOROE_STATUS_LED_GPIO,
             CONFIG_AUTOROE_STATUS_LED_BRIGHTNESS);

#if CONFIG_AUTOROE_STATUS_LED_USE_STRIP
    /* WS2812 via led_strip RMT driver */
    led_strip_config_t strip_cfg = {
        .strip_gpio_num = CONFIG_AUTOROE_STATUS_LED_GPIO,
        .max_leds       = 1,
        .color_component_format = LED_STRIP_COLOR_COMPONENT_FMT_GRB,
        .led_model        = LED_MODEL_WS2812,
        .flags.invert_out = false,
    };

    led_strip_rmt_config_t rmt_cfg = {
        .resolution_hz = 10 * 1000 * 1000,   /* 10 MHz — standard for WS2812 */
        .flags.with_dma = false,
    };

    esp_err_t err = led_strip_new_rmt_device(&strip_cfg, &rmt_cfg, &s_strip);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "led_strip_new_rmt_device failed: %s", esp_err_to_name(err));
        s_available = false;
        return false;
    }

    /* Start with strip cleared */
    printf("LED_HW_SET r=0 g=0 b=0 (init_clear)\n");
    printf("LED_HW_REFRESH r=0 g=0 b=0 (init_clear)\n");
    led_strip_clear(s_strip);
    s_available = true;
    ESP_LOGI(TAG, "Status LED ready (WS2812 via RMT)");
    return true;

#else /* !CONFIG_AUTOROE_STATUS_LED_USE_STRIP — simple GPIO toggle stub */
    ESP_LOGW(TAG, "Status LED configured but USE_STRIP=n; no hardware driver");
    s_available = false;
    return false;
#endif /* CONFIG_AUTOROE_STATUS_LED_USE_STRIP */
}

void swarmsense_status_led_set_role(status_role_t role)
{
    s_role = role;
    ESP_LOGI(TAG, "Role set to %s", (role == ROLE_SENDER) ? "SENDER" : "RECEIVER");
}

void swarmsense_status_led_set_state(status_state_t state)
{
    s_state = state;
    if (s_available) {
        apply_state(state);
    }
}

/* Flash helpers — called from tasks (NOT from ESP-NOW callbacks).
 * Each briefly shows a colour pattern and returns. */

void swarmsense_status_led_on_send(void)
{
    if (!s_available) return;
    pulse_pattern(LED_R_BLUE, LED_G_BLUE, LED_B_BLUE, 1, 50, 0);
}

void swarmsense_status_led_on_recv(void)
{
    if (!s_available) return;
    pulse_pattern(LED_R_GREEN, LED_G_GREEN, LED_B_GREEN, 1, 50, 0);
}

void swarmsense_status_led_on_router_select(void)
{
    if (!s_available) return;
    pulse_pattern(LED_R_MAGENTA, LED_G_MAGENTA, LED_B_MAGENTA, 1, 50, 0);
}

void swarmsense_status_led_on_error(void)
{
    if (!s_available) return;
    s_state = STATE_ERROR;
    set_color(LED_R_RED, LED_G_RED, LED_B_RED);
}

void swarmsense_status_led_on_warn(void)
{
    if (!s_available) return;
    pulse_pattern(LED_R_YELLOW, LED_G_YELLOW, LED_B_YELLOW, 1, 100, 0);
}

void swarmsense_status_led_deinit(void)
{
    if (s_strip) {
        led_strip_clear(s_strip);
        led_strip_del(s_strip);
        s_strip = NULL;
    }
    s_available = false;
    ESP_LOGI(TAG, "Status LED deinitialized");
}

/* ── Phase 4.23a: explicit RGB LED power-mode control ── */

void led_set_color(uint8_t r, uint8_t g, uint8_t b)
{
    if (!s_available) return;
    set_color(r, g, b);
}

void led_off(void)
{
    if (!s_available) return;
    set_color(LED_R_OFF, LED_G_OFF, LED_B_OFF);
}

void led_red(void)
{
    if (!s_available) return;
    set_color(LED_R_RED, LED_G_RED, LED_B_RED);
}

void led_white(void)
{
    if (!s_available) return;
    set_color(LED_R_WHITE, LED_G_WHITE, LED_B_WHITE);
}

void led_power_mode(uint8_t r, uint8_t g, uint8_t b)
{
    if (!s_available) return;
#if CONFIG_AUTOROE_POWER_LED_OFF
    (void)r; (void)g; (void)b;   // suppress unused-warning
    led_off();
#else
    set_color(r, g, b);
#endif
}

/*
 * led_set_persistent — send a colour via RMT and keep the channel enabled.
 *
 * The led_strip component calls rmt_disable after every refresh, which
 * releases the GPIO. On ESP32-S3 this can cause a brief glitch that
 * corrupts the WS2812 latch. This function bypasses led_strip and
 * drives RMT directly, leaving the channel enabled so the GPIO stays
 * driven by the peripheral.
 */
void led_set_persistent(uint8_t r, uint8_t g, uint8_t b)
{
    if (!s_strip) return;

    /* We need the RMT channel handle. The led_strip_rmt_obj has it as
     * the second field after the base led_strip_t. This is stable across
     * led_strip v3.x releases. */
    typedef struct {
        led_strip_t base;
        rmt_channel_handle_t rmt_chan;
    } led_strip_minimal;
    led_strip_minimal *obj = (led_strip_minimal *)s_strip;
    rmt_channel_handle_t chan = obj->rmt_chan;

    /* Build a one-shot WS2812 frame: 24 bits of colour + reset.
     * We reuse the led_strip encoder by calling set_pixel + the raw
     * RMT transmit path, but WITHOUT the final rmt_disable. */

    /* Step 1: write pixel into the strip's internal buffer via the public API */
    uint8_t br = apply_brightness(r);
    uint8_t bg = apply_brightness(g);
    uint8_t bb = apply_brightness(b);
    printf("LED_HW_SET r=%d g=%d b=%d (persistent)\n", r, g, b);
    led_strip_set_pixel(s_strip, 0, bg, br, bb);

    /* Step 2: enable RMT channel */
    rmt_enable(chan);

    /* Step 3: build a minimal WS2812 encoder for this one-off transmit */
    rmt_bytes_encoder_config_t bytes_cfg = {
        .bit0 = {
            .level0 = 1, .duration0 = 3,   /* T0H = 0.3 µs @ 10 MHz */
            .level1 = 0, .duration1 = 9,   /* T0L = 0.9 µs */
        },
        .bit1 = {
            .level0 = 1, .duration0 = 9,   /* T1H = 0.9 µs */
            .level1 = 0, .duration1 = 3,   /* T1L = 0.3 µs */
        },
        .flags.msb_first = 1,
    };
    rmt_encoder_handle_t bytes_enc = NULL;
    rmt_new_bytes_encoder(&bytes_cfg, &bytes_enc);

    /* Reset code: 280 µs low */
    rmt_symbol_word_t reset_code = {
        .level0 = 0, .duration0 = 1400,   /* 140 µs @ 10 MHz */
        .level1 = 0, .duration1 = 1400,
    };
    rmt_encoder_handle_t copy_enc = NULL;
    rmt_copy_encoder_config_t copy_cfg = {};
    rmt_new_copy_encoder(&copy_cfg, &copy_enc);

    /* Step 4: transmit colour bytes */
    rmt_transmit_config_t tx_conf = { .loop_count = 0 };
    /* GRB order for WS2812 */
    uint8_t grb[3] = { bg, br, bb };
    printf("LED_HW_REFRESH r=%d g=%d b=%d (persistent)\n", r, g, b);
    rmt_transmit(chan, bytes_enc, grb, 3, &tx_conf);
    rmt_tx_wait_all_done(chan, -1);

    /* Step 5: transmit reset code */
    rmt_transmit(chan, copy_enc, &reset_code, sizeof(reset_code), &tx_conf);
    rmt_tx_wait_all_done(chan, -1);

    /* Step 6: do NOT call rmt_disable — channel stays enabled, GPIO stays driven */
    printf("LED_HW_PERSISTENT_HOLD — RMT channel left enabled\n");

    /* Clean up temporary encoders (NOT the channel) */
    rmt_del_encoder(bytes_enc);
    rmt_del_encoder(copy_enc);
}

#else /* !CONFIG_AUTOROE_STATUS_LED_ENABLE — all stubs */

static const char *TAG = "status_led";

bool swarmsense_status_led_init(void)
{
    ESP_LOGW(TAG, "Status LED disabled (CONFIG_AUTOROE_STATUS_LED_ENABLE=n)");
    return false;
}

void swarmsense_status_led_set_role(status_role_t role)
{
    (void)role;
}

void swarmsense_status_led_set_state(status_state_t state)
{
    (void)state;
}

void swarmsense_status_led_on_send(void)            {}
void swarmsense_status_led_on_recv(void)            {}
void swarmsense_status_led_on_router_select(void)   {}
void swarmsense_status_led_on_error(void)           {}
void swarmsense_status_led_on_warn(void)            {}
void swarmsense_status_led_deinit(void)             {}

/* Phase 4.23a: power-mode stubs when LED is disabled */
void led_set_color(uint8_t r, uint8_t g, uint8_t b) { (void)r; (void)g; (void)b; }
void led_off(void)                                   {}
void led_red(void)                                  {}
void led_white(void)                                {}
void led_power_mode(uint8_t r, uint8_t g, uint8_t b){ (void)r; (void)g; (void)b; }
void led_set_persistent(uint8_t r, uint8_t g, uint8_t b){ (void)r; (void)g; (void)b; }

#endif /* CONFIG_AUTOROE_STATUS_LED_ENABLE */
