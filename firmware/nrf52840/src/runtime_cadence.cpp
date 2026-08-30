#include "runtime_cadence.h"

#include <stdint.h>

namespace {

uint16_t nonzero(uint16_t value) {
  return value == 0U ? 1U : value;
}

}  // namespace

uint32_t runtime_effective_period(uint16_t period, uint16_t stride) {
  return static_cast<uint32_t>(nonzero(period)) * nonzero(stride);
}

RuntimeCadenceDecision runtime_cadence_decision(
    uint32_t tick, const RoleBehavior& behavior, uint16_t inference_stride) {
  const uint32_t sample_period = runtime_effective_period(behavior.sample_period);
  const uint32_t inference_period =
      runtime_effective_period(behavior.infer_period, inference_stride);
  return {
      tick % sample_period == 0U,
      tick % inference_period == 0U,
      true,
  };
}
