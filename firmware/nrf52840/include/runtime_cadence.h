#pragma once

#include <stdint.h>

#include "roles.h"

// One decision for one global base-period tick. Sampling and inference are
// independent cadences; radio receives a held action opportunity every tick.
struct RuntimeCadenceDecision {
  bool sample_due;
  bool inference_due;
  bool radio_due;
};

uint32_t runtime_effective_period(uint16_t period, uint16_t stride = 1U);
RuntimeCadenceDecision runtime_cadence_decision(
    uint32_t tick, const RoleBehavior& behavior, uint16_t inference_stride);
