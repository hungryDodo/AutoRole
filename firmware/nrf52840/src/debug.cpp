#include "debug.h"
#include "autorole_config.h"

#if AUTOROLE_DEBUG_LEDS
#include <zephyr/device.h>
#include <zephyr/devicetree.h>
#include <zephyr/drivers/gpio.h>
#include <zephyr/kernel.h>

namespace {

static const gpio_dt_spec user_leds[] = {
    GPIO_DT_SPEC_GET(DT_ALIAS(led0), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(led1), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(led2), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(led3), gpios),
};

static bool led_ready[4];

// Five unique two-LED codes. The short 1 Hz pulse distinguishes an AutoRole
// identity image from a board that merely happens to have steady LEDs.
constexpr int kIdentityLedPairs[5][2] = {
    {0, 1},  // node 0: LED1 + LED2
    {0, 2},  // node 1: LED1 + LED3
    {0, 3},  // node 2: LED1 + LED4
    {1, 2},  // node 3: LED2 + LED3
    {1, 3},  // node 4: LED2 + LED4
};

static void set_led(int index, bool active) {
  if (index >= 0 && index < 4 && led_ready[index]) {
    (void)gpio_pin_set_dt(&user_leds[index], active ? 1 : 0);
  }
}

static void clear_leds() {
  for (int index = 0; index < 4; ++index) set_led(index, false);
}

}  // namespace
#endif

void debug_init() {
#if AUTOROLE_DEBUG_LEDS
  for (int index = 0; index < 4; ++index) {
    led_ready[index] = device_is_ready(user_leds[index].port) &&
                       gpio_pin_configure_dt(&user_leds[index], GPIO_OUTPUT_INACTIVE) == 0;
  }
#if AUTOROLE_IDENTIFY_LEDS
  debug_identity_tick();
#endif
#endif
}

void debug_identity_tick() {
#if AUTOROLE_DEBUG_LEDS && AUTOROLE_IDENTIFY_LEDS
  clear_leds();
  if (AUTOROLE_NODE_ID < 0 || AUTOROLE_NODE_ID >= 5) return;
  const bool pulse_on =
      (k_uptime_get_32() % kAutoRoleIdentityPeriodMs) < kAutoRoleIdentityOnMs;
  if (!pulse_on) return;
  set_led(kIdentityLedPairs[AUTOROLE_NODE_ID][0], true);
  set_led(kIdentityLedPairs[AUTOROLE_NODE_ID][1], true);
#endif
}

int debug_identity_pattern() {
#if AUTOROLE_DEBUG_LEDS && AUTOROLE_IDENTIFY_LEDS
  if (AUTOROLE_NODE_ID >= 0 && AUTOROLE_NODE_ID < 5) {
    return (kIdentityLedPairs[AUTOROLE_NODE_ID][0] + 1) * 10 +
           (kIdentityLedPairs[AUTOROLE_NODE_ID][1] + 1);
  }
#endif
  return 0;
}

void debug_set_role(Role role) {
#if AUTOROLE_DEBUG_LEDS
#if AUTOROLE_IDENTIFY_LEDS
  (void)role;
  debug_identity_tick();
#else
  clear_leds();
  set_led(static_cast<int>(role) % 4, true);
#endif
#else
  (void)role;
#endif
}

void debug_error_blink() {
#if AUTOROLE_DEBUG_LEDS
  clear_leds();
  for (int index = 0; index < 4; ++index) set_led(index, true);
#endif
}
