#include "debug.h"
#include "autorole_config.h"

void debug_init() {
  // TODO: bind board LEDs via Zephyr GPIO. Keep disabled in power runs.
}

void debug_set_role(Role role) {
#if AUTOROLE_DEBUG_LEDS
  (void)role;
  // TODO: map role to LED pattern.
#else
  (void)role;
#endif
}

void debug_error_blink() {
#if AUTOROLE_DEBUG_LEDS
  // TODO: fast blink error LED.
#endif
}
