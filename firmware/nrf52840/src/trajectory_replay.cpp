#include "trajectory_replay.h"

#include <stddef.h>
#include <string.h>
#if defined(AUTOROLE_HOST_REPLAY)
#include <mutex>
#endif

#include "int8_nn.h"
#include "mailbox.h"
#include "trajectory_autorole.h"

static_assert(AUTOROLE_TRAJECTORY_SENSOR_DIM == AUTOROLE_SENSOR_DIM,
              "trajectory sensor dimension differs from model");
static_assert(AUTOROLE_TRAJECTORY_HIDDEN_DIM == AUTOROLE_HIDDEN_DIM,
              "trajectory hidden dimension differs from model");
static_assert(AUTOROLE_TRAJECTORY_MESSAGE_DIM == AUTOROLE_MESSAGE_DIM,
              "trajectory message dimension differs from model");
static_assert(AUTOROLE_TRAJECTORY_TASK_DIM == AUTOROLE_TASK_DIM,
              "trajectory task dimension differs from model");
static_assert(AUTOROLE_TRAJECTORY_ROLE_DIM == AUTOROLE_ROLE_COUNT,
              "trajectory role dimension differs from model");
static_assert(AUTOROLE_TRAJECTORY_MAX_NEIGHBORS == AUTOROLE_MAX_NEIGHBORS,
              "trajectory mailbox dimension differs from model");

namespace {

constexpr uint16_t kNoFailedStep = 0xffffU;

uint16_t read_u16(const uint8_t* bytes) {
  return static_cast<uint16_t>(bytes[0]) |
         static_cast<uint16_t>(static_cast<uint16_t>(bytes[1]) << 8U);
}

void write_u16(uint8_t* bytes, uint16_t value) {
  bytes[0] = static_cast<uint8_t>(value & 0xffU);
  bytes[1] = static_cast<uint8_t>(value >> 8U);
}

uint32_t crc32_update(uint32_t crc, const uint8_t* bytes, size_t size) {
  for (size_t index = 0; index < size; ++index) {
    crc ^= bytes[index];
    for (int bit = 0; bit < 8; ++bit) {
      const uint32_t mask = 0U - (crc & 1U);
      crc = (crc >> 1U) ^ (0xedb88320U & mask);
    }
  }
  return crc;
}

void load_mailbox(const uint8_t* input, Mailbox* mailbox) {
  mailbox_init(mailbox);
  size_t offset = 7U + AUTOROLE_SENSOR_DIM * 2U;
  for (int slot_index = 0; slot_index < AUTOROLE_MAX_NEIGHBORS; ++slot_index) {
    MessageSlot* slot = &mailbox->slots[slot_index];
    slot->valid = input[offset++];
    slot->age = static_cast<uint8_t>(read_u16(input + offset));
    offset += 2U;
    slot->sender_id = slot->valid ? static_cast<uint16_t>(slot_index) : 0xffffU;
    slot->seq = 0U;
    memcpy(slot->payload, input + offset, AUTOROLE_MESSAGE_DIM);
    offset += AUTOROLE_MESSAGE_DIM;
  }
  mailbox_canonicalize(mailbox);
}

uint16_t action_switch_l1(const AutoRoleState& state,
                          const RoleLatentAction* previous,
                          bool reset) {
  if (previous == nullptr || reset) return 0U;
  const uint8_t current[] = {
      state.action.sensing_q8, state.action.communication_q8,
      state.action.compute_q8, state.action.message_q8, state.action.task_q8};
  const uint8_t prior[] = {
      previous->sensing_q8, previous->communication_q8, previous->compute_q8,
      previous->message_q8, previous->task_q8};
  uint16_t total = 0U;
  for (size_t index = 0; index < 5U; ++index) {
    total += current[index] >= prior[index]
                 ? static_cast<uint16_t>(current[index] - prior[index])
                 : static_cast<uint16_t>(prior[index] - current[index]);
  }
  return total;
}

void encode_output(const AutoRoleState& state, const Mailbox& mailbox,
                   const RoleLatentAction* previous, bool reset,
                   uint8_t* output) {
  size_t offset = 0U;
  memcpy(output + offset, state.hidden, AUTOROLE_HIDDEN_DIM);
  offset += AUTOROLE_HIDDEN_DIM;
  memcpy(output + offset, state.role_latent, AUTOROLE_ROLE_COUNT);
  offset += AUTOROLE_ROLE_COUNT;
  output[offset++] = state.action.sensing_q8;
  output[offset++] = state.action.communication_q8;
  output[offset++] = state.action.compute_q8;
  output[offset++] = state.action.message_q8;
  output[offset++] = state.action.task_q8;
  memcpy(output + offset, state.outgoing, AUTOROLE_MESSAGE_DIM);
  offset += AUTOROLE_MESSAGE_DIM;
  memcpy(output + offset, state.task_logits, AUTOROLE_TASK_DIM);
  offset += AUTOROLE_TASK_DIM;
  output[offset++] = static_cast<uint8_t>(state.role);
  output[offset++] = static_cast<uint8_t>(state.message_head_credit_q8);
  output[offset++] = static_cast<uint8_t>(state.task_head_credit_q8);
  output[offset++] = state.message_head_active;
  output[offset++] = state.task_head_active;
  write_u16(output + offset, action_switch_l1(state, previous, reset));
  offset += 2U;
  output[offset++] = mailbox_valid_count(&mailbox);
  output[offset++] = 1U;
  output[offset++] = reset ? 1U : 0U;
  output[offset++] = state.message_head_active;
  output[offset++] = state.task_head_active;
}

}  // namespace

TrajectoryReplayResult autorole_replay_continuous_trajectory() {
  AutoRoleState state;
  Mailbox mailbox;
  RoleLatentAction previous{};
  bool has_previous = false;
  uint32_t crc = 0xffffffffU;
  uint16_t failed_step = kNoFailedStep;

  for (uint16_t step = 0; step < AUTOROLE_TRAJECTORY_STEPS; ++step) {
    const uint8_t* record = autorole_continuous_trajectory +
                            static_cast<size_t>(step) *
                                AUTOROLE_TRAJECTORY_RECORD_SIZE;
    const bool reset = record[6] != 0U;
    if (reset) {
      autorole_init(&state);
      has_previous = false;
    }
    const int8_t* sensor = reinterpret_cast<const int8_t*>(record + 7U);
    const uint8_t* mask = record + 7U + AUTOROLE_SENSOR_DIM;
    load_mailbox(record, &mailbox);
    autorole_step(&state, sensor, mask, &mailbox);

    uint8_t actual[AUTOROLE_TRAJECTORY_OUTPUT_SIZE];
    encode_output(state, mailbox, has_previous ? &previous : nullptr, reset, actual);
    const uint8_t* expected = record + AUTOROLE_TRAJECTORY_INPUT_SIZE;
    if (failed_step == kNoFailedStep &&
        memcmp(actual, expected, AUTOROLE_TRAJECTORY_OUTPUT_SIZE) != 0) {
      failed_step = step;
    }
    crc = crc32_update(crc, actual, sizeof(actual));
    previous = state.action;
    has_previous = true;
  }
  crc ^= 0xffffffffU;
  const bool exact = failed_step == kNoFailedStep &&
                     crc == AUTOROLE_TRAJECTORY_EXPECTED_OUTPUT_CRC32;
  return {crc, failed_step, static_cast<uint8_t>(exact ? 1U : 0U)};
}

#if defined(AUTOROLE_HOST_REPLAY)
// Host-only ABI for Python's ctypes wrapper.  This intentionally shares the
// production step, mailbox and output encoding code above; it is not linked
// into the MCU image.  The production step owns a static activation workspace,
// so this serializes every call from every ctypes instance using this .so.
static std::mutex host_replay_mutex;
static_assert(AUTOROLE_TRAJECTORY_INPUT_SIZE == 75U &&
              AUTOROLE_TRAJECTORY_OUTPUT_SIZE == 47U, "host replay ABI changed");

extern "C" int autorole_host_replay(const uint8_t* inputs,
                                    size_t input_size,
                                    uint8_t* outputs) {
  if (inputs == nullptr || outputs == nullptr ||
      input_size % AUTOROLE_TRAJECTORY_INPUT_SIZE != 0U) {
    return -1;
  }
  const std::lock_guard<std::mutex> lock(host_replay_mutex);

  AutoRoleState state;
  Mailbox mailbox;
  RoleLatentAction previous{};
  bool has_previous = false;
  autorole_init(&state);
  const size_t steps = input_size / AUTOROLE_TRAJECTORY_INPUT_SIZE;
  for (size_t step = 0; step < steps; ++step) {
    const uint8_t* record = inputs + step * AUTOROLE_TRAJECTORY_INPUT_SIZE;
    const bool reset = record[6] != 0U;
    if (reset) {
      autorole_init(&state);
      has_previous = false;
    }
    const int8_t* sensor = reinterpret_cast<const int8_t*>(record + 7U);
    const uint8_t* mask = record + 7U + AUTOROLE_SENSOR_DIM;
    load_mailbox(record, &mailbox);
    autorole_step(&state, sensor, mask, &mailbox);
    encode_output(state, mailbox, has_previous ? &previous : nullptr, reset,
                  outputs + step * AUTOROLE_TRAJECTORY_OUTPUT_SIZE);
    previous = state.action;
    has_previous = true;
  }
  return 0;
}
#endif
