#include "direct_radio_schedule.h"

#include <stdint.h>

static_assert(AUTOROLE_BASE_PERIOD_MS > 0 && AUTOROLE_BASE_PERIOD_MS <= UINT16_MAX,
              "direct-radio receive window must fit uint16 milliseconds");

DirectRadioPlan direct_radio_plan_step(const RoleLatentAction& action,
                                       bool message_head_active,
                                       DirectRadioScheduleState& state) {
  const uint16_t receive_window_ms = static_cast<uint16_t>(
      (static_cast<uint32_t>(action.communication_q8) * AUTOROLE_BASE_PERIOD_MS +
       kDirectRadioCreditDenominatorQ8 / 2U) /
      kDirectRadioCreditDenominatorQ8);
  const uint16_t total_credit = static_cast<uint16_t>(
      state.transmit_credit_q8 + action.message_q8);
  const bool transmit_slot_selected =
      total_credit >= kDirectRadioCreditDenominatorQ8;
  state.transmit_credit_q8 = static_cast<uint16_t>(
      total_credit -
      (transmit_slot_selected ? kDirectRadioCreditDenominatorQ8 : 0U));
  const bool transmit_enabled = transmit_slot_selected && message_head_active;
  return {
      receive_window_ms,
      static_cast<uint16_t>(transmit_enabled ? kDirectRadioTransmitWindowMs : 0U),
      transmit_slot_selected,
      transmit_enabled,
  };
}
