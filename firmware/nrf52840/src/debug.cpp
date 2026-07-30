#include "debug.h"
#include "autorole_config.h"

#if AUTOROLE_DEBUG_LEDS
#include <zephyr/device.h>
#include <zephyr/devicetree.h>
#include <zephyr/drivers/gpio.h>

namespace {

static const gpio_dt_spec user_leds[] = {
    GPIO_DT_SPEC_GET(DT_ALIAS(led0), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(led1), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(led2), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(led3), gpios),
};

static bool led_ready[4];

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
  // LED4 is the common "recognized by AutoRole" marker. LED1/2/3 identifies
  // node 0/1/2. Node 3 uses LED4 alone; node 4 uses all four LEDs.
  set_led(3, true);
  if (AUTOROLE_NODE_ID >= 0 && AUTOROLE_NODE_ID <= 2) {
    set_led(AUTOROLE_NODE_ID, true);
  } else if (AUTOROLE_NODE_ID == 4) {
    set_led(0, true);
    set_led(1, true);
    set_led(2, true);
  }
#endif
#endif
}

void debug_set_role(Role role) {
#if AUTOROLE_DEBUG_LEDS
#if AUTOROLE_IDENTIFY_LEDS
  (void)role;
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
