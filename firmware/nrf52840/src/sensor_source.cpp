#include "sensor_source.h"

#include "autorole_config.h"
#include "sensor_source_quantize.h"

#if AUTOROLE_ONCHIP_TEMP
#include "weights_autorole.h"
#if defined(AUTOROLE_SENSOR_FRONTEND_AFFINE_Q7) && AUTOROLE_SENSOR_FRONTEND_AFFINE_Q7 == 1
#error "Affine Q7 TEMP source requires an explicit model channel and units mapping"
#endif
#include <zephyr/device.h>
#include <zephyr/devicetree.h>
#include <zephyr/drivers/sensor.h>
#endif

namespace {

static_assert(AUTOROLE_SENSOR_DIM > 0, "AutoRole requires at least one sensor dimension");

#if !AUTOROLE_ONCHIP_TEMP
void replay_sensor_sample(uint16_t sample_seq, int8_t* sensor, uint8_t* mask) {
  for (int index = 0; index < AUTOROLE_SENSOR_DIM; ++index) {
    sensor[index] = static_cast<int8_t>((sample_seq + index * 7) % 64 - 32);
    mask[index] = 1U;
  }
}
#endif

#if AUTOROLE_ONCHIP_TEMP
void clear_sensor_frame(int8_t* sensor, uint8_t* mask) {
  for (int index = 0; index < AUTOROLE_SENSOR_DIM; ++index) {
    sensor[index] = 0;
    mask[index] = 0U;
  }
}

const device* const kDieTemperature = DEVICE_DT_GET_ONE(nordic_nrf_temp);
#endif

}  // namespace

bool sensor_source_init() {
#if AUTOROLE_ONCHIP_TEMP
  return device_is_ready(kDieTemperature);
#else
  return true;
#endif
}

bool sensor_source_sample(uint16_t sample_seq, int8_t* sensor, uint8_t* mask) {
  if (sensor == nullptr || mask == nullptr) return false;

#if AUTOROLE_ONCHIP_TEMP
  clear_sensor_frame(sensor, mask);
  if (!device_is_ready(kDieTemperature)) return false;

  sensor_value value = {};
  if (sensor_sample_fetch(kDieTemperature) != 0) return false;
  if (sensor_channel_get(kDieTemperature, SENSOR_CHAN_DIE_TEMP, &value) != 0) {
    return false;
  }

  sensor[0] = sensor_source_quantize_quarter_celsius(value.val1, value.val2);
  mask[0] = 1U;
  return true;
#else
  replay_sensor_sample(sample_seq, sensor, mask);
  return true;
#endif
}

const char* sensor_source_name() {
#if AUTOROLE_ONCHIP_TEMP
  return "nrf52840_die_temp_quarter_celsius_masked_v1";
#else
  return "deterministic_replay_v1";
#endif
}
