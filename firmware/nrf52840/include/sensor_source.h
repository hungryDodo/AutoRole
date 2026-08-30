#pragma once

#include <stdint.h>

// Initializes the selected input source. In on-chip-temperature mode this
// reports whether the Zephyr nRF temperature device is ready; it does not take
// a measurement.
bool sensor_source_init();

// Fills a complete model input frame. The live source fails closed: a failed
// sample leaves every dimension at zero with an invalid mask, never replaying
// a synthetic frame. Returns true only when the selected source supplied a
// valid frame.
bool sensor_source_sample(uint16_t sample_seq, int8_t* sensor, uint8_t* mask);

// Stable telemetry label for the compiled source selection. This label is not
// an input feature and is never passed to the model.
const char* sensor_source_name();
