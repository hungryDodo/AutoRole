#include "roles.h"
#include "autorole_config.h"

namespace {

uint8_t latent_gate(const int8_t* latent, int latent_dim, int index) {
  if (latent == nullptr || latent_dim <= 0) return 128;
  return static_cast<uint8_t>(static_cast<int16_t>(latent[index % latent_dim]) + 128);
}

uint16_t inverse_period(uint8_t gate, uint16_t maximum) {
  const uint16_t reduction = static_cast<uint16_t>(
      (static_cast<uint32_t>(maximum - 1) * gate + 127U) / 255U);
  return static_cast<uint16_t>(maximum - reduction);
}

}  // namespace

const char* role_name(Role role) {
  switch (role) {
    case Role::SLEEP: return "SLEEP";
    case Role::SENTINEL: return "SENTINEL";
    case Role::SCOUT: return "SCOUT";
    case Role::RELAY: return "RELAY";
    case Role::REPORTER: return "REPORTER";
    default: return "UNKNOWN";
  }
}

RoleBehavior role_behavior(Role role) {
  switch (role) {
    case Role::SLEEP: return {16, 16, 0, 0, 0};
    case Role::SENTINEL: return {4, 4, 4, 26, 4};
    case Role::SCOUT: return {1, 1, 8, 205, 8};
    case Role::RELAY: return {4, 2, 14, 154, 8};
    case Role::REPORTER: return {2, 2, 8, 102, 8};
    default: return {4, 4, 4, 26, 4};
  }
}

RoleLatentAction decode_role_latent(const int8_t* latent, int latent_dim) {
  return {
      latent_gate(latent, latent_dim, 0),
      latent_gate(latent, latent_dim, 1),
      latent_gate(latent, latent_dim, 2),
      latent_gate(latent, latent_dim, 3),
      latent_gate(latent, latent_dim, 4),
  };
}

RoleLatentAction legacy_role_action(Role role) {
  const RoleBehavior behavior = role_behavior(role);
  const uint8_t sensing = static_cast<uint8_t>(255U / (behavior.sample_period == 0 ? 1 : behavior.sample_period));
  const uint8_t compute = static_cast<uint8_t>(255U / (behavior.infer_period == 0 ? 1 : behavior.infer_period));
  const uint8_t communication = static_cast<uint8_t>(
      behavior.rx_window_ms >= 16 ? 255 : behavior.rx_window_ms * 255U / 16U);
  const uint8_t message = behavior.tx_probability_q8;
  return {sensing, communication, compute, message, message};
}

RoleBehavior role_behavior(const RoleLatentAction& action) {
  const uint16_t rx_window = static_cast<uint16_t>(
      (static_cast<uint32_t>(action.communication_q8) * 16U + 127U) / 255U);
  const uint8_t payload = static_cast<uint8_t>(
      (static_cast<uint32_t>(action.message_q8) * AUTOROLE_MESSAGE_DIM + 127U) / 255U);
  return {
      inverse_period(action.sensing_q8, 16),
      inverse_period(action.compute_q8, 16),
      rx_window,
      action.message_q8,
      payload,
  };
}
