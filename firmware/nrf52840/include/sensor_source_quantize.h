#pragma once

#include <stdint.h>
#include <cmath>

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

inline bool sensor_source_quantize_affine_q7(double raw, double mean, double denominator,
                                             int8_t* quantized) {
  if (quantized == nullptr) return false;
  *quantized = 0;
  if (!std::isfinite(raw) || !std::isfinite(mean) || !std::isfinite(denominator) ||
      denominator <= 0.0) return false;
  const double normalized = (raw - mean) / denominator;
  if (normalized >= 127.0 / 128.0) {
    *quantized = 127;
  } else if (normalized <= -1.0) {
    *quantized = -128;
  } else {
    // Preserve reference floating-point operation order, including near-half ties.
    const double scaled = normalized * 128.0;
    *quantized = static_cast<int8_t>(std::copysign(std::floor(std::abs(scaled) + 0.5), scaled));
  }
  return true;
}
