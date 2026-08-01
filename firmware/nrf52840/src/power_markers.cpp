#include "power_markers.h"

#include <zephyr/kernel.h>

#ifndef AUTOROLE_POWER_GPIO_MARKERS
#define AUTOROLE_POWER_GPIO_MARKERS 0
#endif

#if AUTOROLE_POWER_GPIO_MARKERS
#include <zephyr/drivers/gpio.h>
#include <zephyr/sys/util.h>
#endif

namespace {

#if AUTOROLE_POWER_GPIO_MARKERS
static const gpio_dt_spec kMarkerGpios[] = {
    GPIO_DT_SPEC_GET(DT_ALIAS(autorole_marker0), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(autorole_marker1), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(autorole_marker2), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(autorole_marker3), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(autorole_marker4), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(autorole_marker5), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(autorole_marker6), gpios),
    GPIO_DT_SPEC_GET(DT_ALIAS(autorole_marker7), gpios),
};
static_assert(ARRAY_SIZE(kMarkerGpios) == 8, "PPK2 requires eight marker lines");
static bool markers_ready;
#endif

}  // namespace

bool power_markers_init() {
#if AUTOROLE_POWER_GPIO_MARKERS
  for (const gpio_dt_spec &spec : kMarkerGpios) {
    if (!gpio_is_ready_dt(&spec)) {
      return false;
    }
  }

  size_t configured = 0;
  for (const gpio_dt_spec &spec : kMarkerGpios) {
    if (gpio_pin_configure_dt(&spec, GPIO_OUTPUT_INACTIVE) != 0) {
      for (size_t index = 0; index < configured; ++index) {
        (void)gpio_pin_set_dt(&kMarkerGpios[index], 0);
      }
      return false;
    }
    configured++;
  }
  markers_ready = true;
#endif
  return true;
}

bool power_markers_enabled() {
#if AUTOROLE_POWER_GPIO_MARKERS
  return markers_ready;
#else
  return false;
#endif
}

void power_marker_set(PowerMarker marker, bool active) {
#if AUTOROLE_POWER_GPIO_MARKERS
  const size_t index = static_cast<size_t>(marker);
  if (markers_ready && index < ARRAY_SIZE(kMarkerGpios)) {
    (void)gpio_pin_set_dt(&kMarkerGpios[index], active ? 1 : 0);
  }
#else
  (void)marker;
  (void)active;
#endif
}

void power_marker_pulse(PowerMarker marker, uint32_t duration_us) {
  if (!power_markers_enabled()) {
    return;
  }
  power_marker_set(marker, true);
  k_busy_wait(duration_us);
  power_marker_set(marker, false);
}

void power_marker_preamble() {
  if (!power_markers_enabled()) {
    return;
  }
  for (int pulse = 0; pulse < 4; ++pulse) {
    power_marker_pulse(PowerMarker::FRAME_SYNC, 1000U);
    k_busy_wait(1000U);
  }
}
