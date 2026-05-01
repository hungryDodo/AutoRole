/**
 * @file swarmsense_profiler.c
 * @brief GPIO and log phase markers for power measurement alignment
 *
 * Phase 4.0b component: inserts lightweight markers at key pipeline points.
 * When disabled (default), all functions are no-ops — zero overhead.
 * When enabled via Kconfig, emits GPIO toggles + log entries per phase.
 */

#include "swarmsense_profiler.h"
#include <esp_log.h>
#include <esp_timer.h>
#include <driver/gpio.h>

/* Kconfig-provided values (default to 0 / disabled when not set) */
#ifndef CONFIG_AUTOROE_PROFILER_ENABLE
#define CONFIG_AUTOROE_PROFILER_ENABLE 0
#endif

#ifndef CONFIG_AUTOROE_PROFILER_GPIO_INFER
#define CONFIG_AUTOROE_PROFILER_GPIO_INFER 39
#endif

#ifndef CONFIG_AUTOROE_PROFILER_GPIO_TX
#define CONFIG_AUTOROE_PROFILER_GPIO_TX 40
#endif

#ifndef CONFIG_AUTOROE_PROFILER_GPIO_ROUTE
#define CONFIG_AUTOROE_PROFILER_GPIO_ROUTE 41
#endif

static const char* TAG = "prof";

/* Map phase enum to GPIO number */
static int prof_phase_gpio(prof_phase_t phase)
{
    switch (phase) {
        case PROF_PHASE_INFER:  return CONFIG_AUTOROE_PROFILER_GPIO_INFER;
        case PROF_PHASE_TX:     return CONFIG_AUTOROE_PROFILER_GPIO_TX;
        case PROF_PHASE_ROUTE:  return CONFIG_AUTOROE_PROFILER_GPIO_ROUTE;
        default:                return -1;  /* SAMPLE, ENCODE, RX, IDLE — no GPIO */
    }
}

/* Phase name strings for logging */
static const char* prof_phase_name(prof_phase_t phase)
{
    switch (phase) {
        case PROF_PHASE_SAMPLE: return "SAMPLE";
        case PROF_PHASE_INFER:  return "INFER";
        case PROF_PHASE_ENCODE: return "ENCODE";
        case PROF_PHASE_ROUTE:  return "ROUTE";
        case PROF_PHASE_TX:     return "TX";
        case PROF_PHASE_RX:     return "RX";
        case PROF_PHASE_IDLE:   return "IDLE";
        default:                return "UNKNOWN";
    }
}

/* Direction name strings for logging */
static const char* prof_mark_name(prof_mark_t direction)
{
    return direction == PROF_MARK_BEGIN ? "BEGIN" : "END";
}

void swarmsense_profiler_init(void)
{
#if CONFIG_AUTOROE_PROFILER_ENABLE
    /* Configure GPIO directions for phases with dedicated pins */
    int gpio_infer = CONFIG_AUTOROE_PROFILER_GPIO_INFER;
    int gpio_tx    = CONFIG_AUTOROE_PROFILER_GPIO_TX;
    int gpio_route = CONFIG_AUTOROE_PROFILER_GPIO_ROUTE;

    gpio_set_direction(gpio_infer, GPIO_MODE_OUTPUT);
    gpio_set_direction(gpio_tx,    GPIO_MODE_OUTPUT);
    gpio_set_direction(gpio_route, GPIO_MODE_OUTPUT);

    /* Initialize all markers to LOW */
    gpio_set_level(gpio_infer, 0);
    gpio_set_level(gpio_tx,    0);
    gpio_set_level(gpio_route, 0);

    ESP_LOGI(TAG, "profiler initialized: INFER=GPIO%d TX=GPIO%d ROUTE=GPIO%d",
             gpio_infer, gpio_tx, gpio_route);
#else
    /* no-op when disabled */
#endif
}

void swarmsense_profiler_mark(prof_phase_t phase, prof_mark_t direction)
{
#if CONFIG_AUTOROE_PROFILER_ENABLE
    int gpio = prof_phase_gpio(phase);

    if (gpio >= 0) {
        gpio_set_level(gpio, (direction == PROF_MARK_BEGIN) ? 1 : 0);
    }

    int64_t ts = esp_timer_get_time_us();
    ESP_LOGI(TAG, "PHASE_%s,%s,%lld",
             prof_mark_name(direction),
             prof_phase_name(phase),
             (long long)ts);
#else
    (void)phase;
    (void)direction;
    /* no-op when disabled */
#endif
}

void swarmsense_profiler_log(prof_phase_t phase, prof_mark_t direction, int64_t timestamp_us)
{
#if CONFIG_AUTOROE_PROFILER_ENABLE
    ESP_LOGI(TAG, "PHASE_%s,%s,%lld",
             prof_mark_name(direction),
             prof_phase_name(phase),
             (long long)timestamp_us);
#else
    (void)phase;
    (void)direction;
    (void)timestamp_us;
    /* no-op when disabled */
#endif
}

int64_t swarmsense_profiler_now_us(void)
{
#if CONFIG_AUTOROE_PROFILER_ENABLE
    return esp_timer_get_time_us();
#else
    return 0;
#endif
}