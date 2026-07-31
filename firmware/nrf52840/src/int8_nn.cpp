#include "int8_nn.h"
#include "dense_q7.h"
#include "weights_autorole.h"
#include <string.h>

#if (AUTOROLE_QUANT_CONTRACT_Q7_V1 + AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2) != 1
#error "weights_autorole.h must declare exactly one supported Q7 numerical contract"
#endif

#if AUTOROLE_QUANT_CONTRACT_Q7_V1 && AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7
#error "legacy_q7_v1 requires argmax one-hot message conditioning"
#endif

#if AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2 && !AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7
#error "continuous_q7_v2 requires continuous role-latent message conditioning"
#endif

#if !defined(AUTOROLE_Q7_FRACTION_BITS) || AUTOROLE_Q7_FRACTION_BITS != 7
#error "legacy_q7_v1 requires seven fractional bits"
#endif

static_assert(AUTOROLE_ROLE_COUNT == 5,
              "the current legacy-role enum and continuous action decoder require five latent dimensions");
static_assert(AUTOROLE_STATE_DEPTH >= 2 && AUTOROLE_STATE_DEPTH <= 4,
              "the exported state-update depth must be between two and four");
static_assert(AUTOROLE_CMSIS_MESSAGE_BATCH > 0 &&
                  AUTOROLE_CMSIS_MESSAGE_BATCH <= AUTOROLE_MAX_NEIGHBORS,
              "message batch must fit the mailbox");

namespace {

constexpr int kSensorInputDim = AUTOROLE_SENSOR_DIM * 2;
constexpr int kMessageInputDim = AUTOROLE_MESSAGE_DIM + AUTOROLE_META_DIM;
constexpr int kStateInputDim =
    AUTOROLE_HIDDEN_DIM + AUTOROLE_SENSOR_EMBED_DIM + AUTOROLE_MSG_EMBED_DIM * 2 + 2;
constexpr int kStateHiddenDim = AUTOROLE_HIDDEN_DIM * 2;
constexpr int kMsgHeadInputDim = AUTOROLE_HIDDEN_DIM + AUTOROLE_ROLE_COUNT;
constexpr int kMessageIoDim = kMessageInputDim > AUTOROLE_MSG_EMBED_DIM
                                  ? kMessageInputDim
                                  : AUTOROLE_MSG_EMBED_DIM;

static_assert(AUTOROLE_META_DIM == 4, "Q7 mailbox encoding requires four metadata values");
static_assert(AUTOROLE_MAX_NEIGHBORS > 0, "mailbox must contain at least one slot");

struct SensorScratch {
  int8_t input[kSensorInputDim];
  int8_t hidden[AUTOROLE_SENSOR_EMBED_DIM];
};

struct MailboxScratch {
  int32_t sum[AUTOROLE_MSG_EMBED_DIM];
  int8_t max_value[AUTOROLE_MSG_EMBED_DIM];
  int8_t io[AUTOROLE_CMSIS_MESSAGE_BATCH * kMessageIoDim];
  int8_t hidden[AUTOROLE_CMSIS_MESSAGE_BATCH * AUTOROLE_MSG_EMBED_DIM];
};

struct StateScratch {
  int8_t hidden_a[kStateHiddenDim];
#if AUTOROLE_STATE_DEPTH > 2
  int8_t hidden_b[kStateHiddenDim];
#endif
};

union PrimaryArena {
  int8_t state_input[kStateInputDim];
  int8_t delta[AUTOROLE_HIDDEN_DIM];
  int8_t role_logits[AUTOROLE_ROLE_COUNT];
  int8_t message_input[kMsgHeadInputDim];
};

union SecondaryArena {
  SensorScratch sensor;
  MailboxScratch mailbox;
  StateScratch state;
};

struct ActivationWorkspace {
  PrimaryArena primary;
  SecondaryArena secondary;
};

// autorole_step() has one Zephyr inference-thread owner. Reusing this arena by
// tensor lifetime makes its SRAM cost explicit and avoids reserving every
// intermediate simultaneously on that thread's stack.
static ActivationWorkspace activation_workspace;

static int8_t clamp_s8(int32_t x) {
  if (x > 127) return 127;
  if (x < -128) return -128;
  return static_cast<int8_t>(x);
}

static int8_t q7_fraction(int numerator, int denominator) {
  if (denominator <= 0) return 0;
  return clamp_s8((numerator * 127) / denominator);
}

static Role role_from_index(int index) {
  switch (index) {
    case 0: return Role::SLEEP;
    case 1: return Role::SENTINEL;
    case 2: return Role::SCOUT;
    case 3: return Role::RELAY;
    case 4: return Role::REPORTER;
    default: return Role::SENTINEL;
  }
}

static int argmax_s8(const int8_t* values, int count) {
  int best = 0;
  for (int i = 1; i < count; ++i) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}

static void encode_sensor(const int8_t* sensor,
                          const uint8_t* sensor_mask,
                          int8_t* encoded,
                          SensorScratch* scratch) {
  for (int i = 0; i < AUTOROLE_SENSOR_DIM; ++i) {
    scratch->input[i] = sensor_mask[i] ? sensor[i] : 0;
    scratch->input[AUTOROLE_SENSOR_DIM + i] = sensor_mask[i] ? 127 : 0;
  }
  autorole_dense_q7(scratch->input,
           kSensorInputDim,
           autorole_sensor_encoder_0_weight,
           autorole_sensor_encoder_0_bias,
           AUTOROLE_SENSOR_EMBED_DIM,
           scratch->hidden,
           true);
  autorole_dense_q7(scratch->hidden,
           AUTOROLE_SENSOR_EMBED_DIM,
           autorole_sensor_encoder_2_weight,
           autorole_sensor_encoder_2_bias,
           AUTOROLE_SENSOR_EMBED_DIM,
           encoded,
           true);
}

static void fill_message_input(const MessageSlot& slot,
                               int slot_index,
                               int8_t* input) {
  for (int d = 0; d < AUTOROLE_MESSAGE_DIM; ++d) input[d] = slot.payload[d];
  input[AUTOROLE_MESSAGE_DIM + 0] = slot.valid ? 127 : 0;
  input[AUTOROLE_MESSAGE_DIM + 1] = clamp_s8(static_cast<int32_t>(slot.age) * 8);
  input[AUTOROLE_MESSAGE_DIM + 2] = 127;
  input[AUTOROLE_MESSAGE_DIM + 3] =
      q7_fraction(slot_index + 1, AUTOROLE_MAX_NEIGHBORS);
}

#if AUTOROLE_CMSIS_MESSAGE_BATCH == 1
static void encode_message_slot(const MessageSlot& slot,
                                int slot_index,
                                MailboxScratch* scratch) {
  fill_message_input(slot, slot_index, scratch->io);
  autorole_dense_q7(scratch->io,
                    kMessageInputDim,
                    autorole_message_encoder_0_weight,
                    autorole_message_encoder_0_bias,
                    AUTOROLE_MSG_EMBED_DIM,
                    scratch->hidden,
                    true);
  autorole_dense_q7(scratch->hidden,
                    AUTOROLE_MSG_EMBED_DIM,
                    autorole_message_encoder_2_weight,
                    autorole_message_encoder_2_bias,
                    AUTOROLE_MSG_EMBED_DIM,
                    scratch->io,
                    true);
}
#else
static void queue_message_slot(const MessageSlot& slot,
                               int slot_index,
                               int batch_index,
                               MailboxScratch* scratch) {
  fill_message_input(
      slot, slot_index, scratch->io + batch_index * kMessageInputDim);
}

static void encode_message_batch(int batch_count, MailboxScratch* scratch) {
  autorole_dense_q7_rows(scratch->io,
                         batch_count,
                         kMessageInputDim,
                         autorole_message_encoder_0_weight,
                         autorole_message_encoder_0_bias,
                         AUTOROLE_MSG_EMBED_DIM,
                         scratch->hidden,
                         true);
  autorole_dense_q7_rows(scratch->hidden,
                         batch_count,
                         AUTOROLE_MSG_EMBED_DIM,
                         autorole_message_encoder_2_weight,
                         autorole_message_encoder_2_bias,
                         AUTOROLE_MSG_EMBED_DIM,
                         scratch->io,
                         true);
  for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
    const int8_t* encoded = scratch->io + batch_index * AUTOROLE_MSG_EMBED_DIM;
    for (int d = 0; d < AUTOROLE_MSG_EMBED_DIM; ++d) {
      scratch->sum[d] += encoded[d];
      if (encoded[d] > scratch->max_value[d]) scratch->max_value[d] = encoded[d];
    }
  }
}
#endif

static void aggregate_mailbox(const Mailbox* mailbox,
                              int8_t* aggregate,
                              MailboxScratch* scratch) {
  for (int d = 0; d < AUTOROLE_MSG_EMBED_DIM; ++d) {
    scratch->sum[d] = 0;
    scratch->max_value[d] = -128;
  }

  int degree = 0;
#if AUTOROLE_CMSIS_MESSAGE_BATCH == 1
  for (int slot = 0; slot < AUTOROLE_MAX_NEIGHBORS; ++slot) {
    if (!mailbox->slots[slot].valid) continue;
    encode_message_slot(mailbox->slots[slot], slot, scratch);
    degree++;
    for (int d = 0; d < AUTOROLE_MSG_EMBED_DIM; ++d) {
      scratch->sum[d] += scratch->io[d];
      if (scratch->io[d] > scratch->max_value[d]) {
        scratch->max_value[d] = scratch->io[d];
      }
    }
  }
#else
  int batch_count = 0;
  for (int slot = 0; slot < AUTOROLE_MAX_NEIGHBORS; ++slot) {
    if (!mailbox->slots[slot].valid) continue;
    queue_message_slot(mailbox->slots[slot], slot, batch_count, scratch);
    batch_count++;
    degree++;
    if (batch_count == AUTOROLE_CMSIS_MESSAGE_BATCH) {
      encode_message_batch(batch_count, scratch);
      batch_count = 0;
    }
  }
  if (batch_count > 0) encode_message_batch(batch_count, scratch);
#endif

  for (int d = 0; d < AUTOROLE_MSG_EMBED_DIM; ++d) {
    aggregate[d] = degree > 0 ? clamp_s8(scratch->sum[d] / degree) : 0;
    aggregate[AUTOROLE_MSG_EMBED_DIM + d] = degree > 0 ? scratch->max_value[d] : 0;
  }
  aggregate[AUTOROLE_MSG_EMBED_DIM * 2] = q7_fraction(degree, AUTOROLE_MAX_NEIGHBORS);
  aggregate[AUTOROLE_MSG_EMBED_DIM * 2 + 1] =
      clamp_s8(127 - aggregate[AUTOROLE_MSG_EMBED_DIM * 2]);
}

#if !AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7
static void one_hot_role(Role role, int8_t* role_vec) {
  memset(role_vec, 0, AUTOROLE_ROLE_COUNT);
  int index = static_cast<int>(role);
  if (index >= 0 && index < AUTOROLE_ROLE_COUNT) role_vec[index] = 127;
}
#endif

}  // namespace

const char* autorole_quant_contract_name() {
#if AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2
  return "continuous_q7_v2";
#else
  return "legacy_q7_v1";
#endif
}

int autorole_activation_workspace_bytes() {
  return static_cast<int>(sizeof(activation_workspace));
}

int autorole_inference_scratch_bytes() {
  return autorole_activation_workspace_bytes() + autorole_kernel_scratch_bytes();
}

void autorole_init(AutoRoleState* st) {
  memset(st, 0, sizeof(AutoRoleState));
  st->role = Role::SENTINEL;
  st->action = legacy_role_action(st->role);
}

void autorole_step(AutoRoleState* st, const int8_t* sensor, const uint8_t* sensor_mask, const Mailbox* mailbox) {
  int8_t* state_input = activation_workspace.primary.state_input;
  int offset = 0;
  for (int i = 0; i < AUTOROLE_HIDDEN_DIM; ++i) state_input[offset++] = st->hidden[i];
  encode_sensor(sensor,
                sensor_mask,
                state_input + offset,
                &activation_workspace.secondary.sensor);
  offset += AUTOROLE_SENSOR_EMBED_DIM;
  aggregate_mailbox(mailbox,
                    state_input + offset,
                    &activation_workspace.secondary.mailbox);

  autorole_dense_q7(state_input,
           kStateInputDim,
           autorole_state_update_0_weight,
           autorole_state_update_0_bias,
           kStateHiddenDim,
           activation_workspace.secondary.state.hidden_a,
           true);
#if AUTOROLE_STATE_DEPTH == 2
  autorole_dense_q7(activation_workspace.secondary.state.hidden_a,
           kStateHiddenDim,
           autorole_state_update_2_weight,
           autorole_state_update_2_bias,
           AUTOROLE_HIDDEN_DIM,
           activation_workspace.primary.delta,
           false);
#elif AUTOROLE_STATE_DEPTH == 3
  autorole_dense_q7(activation_workspace.secondary.state.hidden_a,
           kStateHiddenDim,
           autorole_state_update_2_weight,
           autorole_state_update_2_bias,
           kStateHiddenDim,
           activation_workspace.secondary.state.hidden_b,
           true);
  autorole_dense_q7(activation_workspace.secondary.state.hidden_b,
           kStateHiddenDim,
           autorole_state_update_4_weight,
           autorole_state_update_4_bias,
           AUTOROLE_HIDDEN_DIM,
           activation_workspace.primary.delta,
           false);
#elif AUTOROLE_STATE_DEPTH == 4
  autorole_dense_q7(activation_workspace.secondary.state.hidden_a,
           kStateHiddenDim,
           autorole_state_update_2_weight,
           autorole_state_update_2_bias,
           kStateHiddenDim,
           activation_workspace.secondary.state.hidden_b,
           true);
  autorole_dense_q7(activation_workspace.secondary.state.hidden_b,
           kStateHiddenDim,
           autorole_state_update_4_weight,
           autorole_state_update_4_bias,
           kStateHiddenDim,
           activation_workspace.secondary.state.hidden_a,
           true);
  autorole_dense_q7(activation_workspace.secondary.state.hidden_a,
           kStateHiddenDim,
           autorole_state_update_6_weight,
           autorole_state_update_6_bias,
           AUTOROLE_HIDDEN_DIM,
           activation_workspace.primary.delta,
           false);
#endif

  for (int i = 0; i < AUTOROLE_HIDDEN_DIM; ++i) {
    st->hidden[i] =
        clamp_s8(static_cast<int32_t>(st->hidden[i]) + activation_workspace.primary.delta[i]);
  }

  autorole_dense_q7(st->hidden,
           AUTOROLE_HIDDEN_DIM,
           autorole_role_head_weight,
           autorole_role_head_bias,
           AUTOROLE_ROLE_COUNT,
           activation_workspace.primary.role_logits,
           false);
  for (int i = 0; i < AUTOROLE_ROLE_COUNT; ++i) {
    st->role_latent[i] = activation_workspace.primary.role_logits[i];
  }
  st->action = decode_role_latent(st->role_latent, AUTOROLE_ROLE_COUNT);
  st->role = role_from_index(argmax_s8(st->role_latent, AUTOROLE_ROLE_COUNT));

  offset = 0;
  for (int i = 0; i < AUTOROLE_HIDDEN_DIM; ++i) {
    activation_workspace.primary.message_input[offset++] = st->hidden[i];
  }
#if AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7
  for (int i = 0; i < AUTOROLE_ROLE_COUNT; ++i) {
    activation_workspace.primary.message_input[offset + i] = st->role_latent[i];
  }
#else
  one_hot_role(st->role, activation_workspace.primary.message_input + offset);
#endif

  autorole_dense_q7(activation_workspace.primary.message_input,
           kMsgHeadInputDim,
           autorole_msg_head_weight,
           autorole_msg_head_bias,
           AUTOROLE_MESSAGE_DIM,
           st->outgoing,
           false);
  autorole_dense_q7(st->hidden,
           AUTOROLE_HIDDEN_DIM,
           autorole_task_head_weight,
           autorole_task_head_bias,
           AUTOROLE_TASK_DIM,
           st->task_logits,
           false);
}
