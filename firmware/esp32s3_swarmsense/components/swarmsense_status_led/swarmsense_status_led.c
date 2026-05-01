/**
 * @file swarmsense_status_led.c
 * @brief RGB status LED driver for SwarmSense nodes
 *
 * Uses WS2812 (NeoPixel) via led_strip component with RMT backend.
 * Compile-time guard: set CONFIG_AUTOROE_STATUS_LED_ENABLE=n to strip out
 * all LED code so the firmware still builds without hardware LED support.
 */

#include "swarmsense_status_led.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <string.h>

#if CONFIG_AUTOROE_STATUS_LED_ENABLE

/* led_strip header — available when the managed component is pulled in */
#include "led_strip.h"

static const char *TAG = "status_led";

/* ── state ── */
static led_strip_handle_t s_strip = NULL;
static bool               s_available = false;
static status_role_t      s_role = ROLE_SENDER;
static status_state_t     s_state = STATE_BOOT;
static status_state_t     s_prev_state = STATE_IDLE; /* for flash restore */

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
    led_strip_set_pixel(s_strip, 0, bg, br, bb);
    led_strip_refresh(s_strip);
}

/* ── state -> colour mapping ── */
static void apply_state(status_state_t state)
{
    switch (state) {
    case STATE_BOOT:
        set_color(255, 255, 255);   /* white */
        break;
    case STATE_IDLE:
        set_color(0, 0, 0);         /* off */
        break;
    case STATE_SENDING:
        if (s_role == ROLE_SENDER)
            set_color(0, 0, 255);   /* blue */
        else
            set_color(0, 0, 128);   /* dim blue for non-sender */
        break;
    case STATE_RECV:
        if (s_role == ROLE_RECEIVER)
            set_color(0, 255, 0);   /* green */
        else
            set_color(0, 128, 0);   /* dim green */
        break;
    case STATE_ROUTING:
        set_color(0, 255, 255);     /* cyan */
        break;
    case STATE_ERROR:
        set_color(255, 0, 0);       /* red */
        break;
    case STATE_WARN:
        set_color(255, 255, 0);     /* yellow */
        break;
    case STATE_PASS:
        set_color(0, 255, 0);       /* green — boot complete */
        break;
    case STATE_PURPLE:
        set_color(255, 0, 255);     /* purple / magenta */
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
 * They briefly show a colour, then restore the previous state. */

void swarmsense_status_led_on_send(void)
{
    if (!s_available) return;
    s_prev_state = s_state;
    set_color(0, 0, 255);           /* brief blue flash */
    vTaskDelay(pdMS_TO_TICKS(100));
    apply_state(s_prev_state);
}

void swarmsense_status_led_on_recv(void)
{
    if (!s_available) return;
    s_prev_state = s_state;
    set_color(0, 255, 0);           /* brief green flash */
    vTaskDelay(pdMS_TO_TICKS(100));
    apply_state(s_prev_state);
}

void swarmsense_status_led_on_router_select(void)
{
    if (!s_available) return;
    s_prev_state = s_state;
    set_color(0, 255, 255);         /* brief cyan flash */
    vTaskDelay(pdMS_TO_TICKS(100));
    apply_state(s_prev_state);
}

void swarmsense_status_led_on_error(void)
{
    if (!s_available) return;
    s_prev_state = s_state;
    set_color(255, 0, 0);           /* red, stays until next state change */
    s_state = STATE_ERROR;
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

void swarmsense_status_led_on_send(void)    {}
void swarmsense_status_led_on_recv(void)    {}
void swarmsense_status_led_on_router_select(void) {}
void swarmsense_status_led_on_error(void)   {}
void swarmsense_status_led_deinit(void)     {}

#endif /* CONFIG_AUTOROE_STATUS_LED_ENABLE */
