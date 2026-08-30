#pragma once

#include <stdint.h>

// Converts Zephyr sensor_value components expressed in Celsius and micro-Celsius
// into a saturated signed int8 count of quarter degrees Celsius. The nRF52840
// TEMP driver reports exact 0.25°C increments, including negative fractions.
constexpr int8_t sensor_source_quantize_quarter_celsius(int32_t celsius,
                                                         int32_t micro_celsius) {
  constexpr int64_t kQuarterCelsiusMicro = 250000;
  constexpr int64_t kInt8Minimum = -128;
  constexpr int64_t kInt8Maximum = 127;
  const int64_t quarter_celsius =
      static_cast<int64_t>(celsius) * 4 + micro_celsius / kQuarterCelsiusMicro;
  if (quarter_celsius < kInt8Minimum) return static_cast<int8_t>(kInt8Minimum);
  if (quarter_celsius > kInt8Maximum) return static_cast<int8_t>(kInt8Maximum);
  return static_cast<int8_t>(quarter_celsius);
}
