#include "int8_nn.h"
#include "weights_autorole.h"
#include <string.h>

#if AUTOROLE_USE_CMSIS_NN || AUTOROLE_USE_DIRECT_DSP
#include <arm_nnsupportfunctions.h>
#endif

static_assert(!(AUTOROLE_USE_CMSIS_NN && AUTOROLE_USE_DIRECT_DSP),
              "select either tiled CMSIS or direct DSP Q7, not both");

#if !defined(AUTOROLE_QUANT_CONTRACT_Q7_V1) || AUTOROLE_QUANT_CONTRACT_Q7_V1 != 1
#error "weights_autorole.h must declare the legacy_q7_v1 numerical contract"
#endif

#if !defined(AUTOROLE_Q7_FRACTION_BITS) || AUTOROLE_Q7_FRACTION_BITS != 7
#error "legacy_q7_v1 requires seven fractional bits"
#endif

static_assert(AUTOROLE_ROLE_COUNT == 5,
              "the current legacy-role enum and continuous action decoder require five latent dimensions");

namespace {

constexpr int kSensorInputDim = AUTOROLE_SENSOR_DIM * 2;
constexpr int kMessageInputDim = AUTOROLE_MESSAGE_DIM + AUTOROLE_META_DIM;
constexpr int kStateInputDim =
    AUTOROLE_HIDDEN_DIM + AUTOROLE_SENSOR_EMBED_DIM + AUTOROLE_MSG_EMBED_DIM * 2 + 2;
constexpr int kStateHiddenDim = AUTOROLE_HIDDEN_DIM * 2;
constexpr int kMsgHeadInputDim = AUTOROLE_HIDDEN_DIM + AUTOROLE_ROLE_COUNT;

#if AUTOROLE_USE_CMSIS_NN
static_assert(AUTOROLE_CMSIS_OUTPUT_TILE > 0, "CMSIS-NN output tile must be positive");
// One inference thread owns this reusable output-row tile. It keeps the int32
// scratch cost fixed as model width grows and makes that SRAM visible in ELF.
static int32_t dense_accumulator[AUTOROLE_CMSIS_OUTPUT_TILE];
#endif

static int8_t clamp_s8(int32_t x) {
  if (x > 127) return 127;
  if (x < -128) return -128;
  return static_cast<int8_t>(x);
}

static int32_t round_shift_q7(int32_t x) {
  // Divide by 128, round half away from zero. Python integer_reference.py mirrors this.
  if (x >= 0) return (x + 64) >> 7;
  return -((-x + 64) >> 7);
}

static void dense_q7(const int8_t* input,
                     int input_dim,
                     const int8_t* weight,
                     const int8_t* bias,
                     int output_dim,
                     int8_t* output,
                     bool relu) {
#if AUTOROLE_USE_DIRECT_DSP
  for (int o = 0; o < output_dim; ++o) {
    int32_t acc = bias ? static_cast<int32_t>(bias[o]) * 128 : 0;
    const int8_t* input_ptr = input;
    const int8_t* weight_ptr = weight + o * input_dim;
    int blocks = input_dim / 4;
    while (blocks-- > 0) {
      int32_t input_0;
      int32_t input_1;
      int32_t weight_0;
      int32_t weight_1;
      read_and_pad(input_ptr, &input_0, &input_1);
      read_and_pad(weight_ptr, &weight_0, &weight_1);
      acc = SMLAD(input_0, weight_0, acc);
      acc = SMLAD(input_1, weight_1, acc);
      input_ptr += 4;
      weight_ptr += 4;
    }
    for (int i = (input_dim / 4) * 4; i < input_dim; ++i) {
      acc += static_cast<int32_t>(input[i]) *
             static_cast<int32_t>(weight[o * input_dim + i]);
    }
    int32_t y = round_shift_q7(acc);
    if (relu && y < 0) y = 0;
    output[o] = clamp_s8(y);
  }
#elif AUTOROLE_USE_CMSIS_NN
  for (int output_base = 0; output_base < output_dim;
       output_base += AUTOROLE_CMSIS_OUTPUT_TILE) {
    const int remaining = output_dim - output_base;
    const int tile_rows = remaining < AUTOROLE_CMSIS_OUTPUT_TILE
                              ? remaining
                              : AUTOROLE_CMSIS_OUTPUT_TILE;
    memset(dense_accumulator, 0, static_cast<size_t>(tile_rows) * sizeof(int32_t));
    (void)arm_nn_mat_mult_nt_t_s8_s32(input,
                                      weight + output_base * input_dim,
                                      dense_accumulator,
                                      1,
                                      input_dim,
                                      tile_rows,
                                      0,
                                      1);
    for (int tile_row = 0; tile_row < tile_rows; ++tile_row) {
      const int output_row = output_base + tile_row;
      int32_t acc = bias ? static_cast<int32_t>(bias[output_row]) * 128 : 0;
      acc += dense_accumulator[tile_row];
      int32_t y = round_shift_q7(acc);
      if (relu && y < 0) y = 0;
      output[output_row] = clamp_s8(y);
    }
  }
#else
  for (int o = 0; o < output_dim; ++o) {
    int32_t acc = bias ? static_cast<int32_t>(bias[o]) * 128 : 0;
    const int8_t* row = weight + o * input_dim;
    for (int i = 0; i < input_dim; ++i) {
      acc += static_cast<int32_t>(input[i]) * static_cast<int32_t>(row[i]);
    }
    int32_t y = round_shift_q7(acc);
    if (relu && y < 0) y = 0;
    output[o] = clamp_s8(y);
  }
#endif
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

static void encode_sensor(const int8_t* sensor, const uint8_t* sensor_mask, int8_t* encoded) {
  int8_t input[kSensorInputDim];
  for (int i = 0; i < AUTOROLE_SENSOR_DIM; ++i) {
    input[i] = sensor_mask[i] ? sensor[i] : 0;
    input[AUTOROLE_SENSOR_DIM + i] = sensor_mask[i] ? 127 : 0;
  }
  int8_t hidden[AUTOROLE_SENSOR_EMBED_DIM];
  dense_q7(input,
           kSensorInputDim,
           autorole_sensor_encoder_0_weight,
           autorole_sensor_encoder_0_bias,
           AUTOROLE_SENSOR_EMBED_DIM,
           hidden,
           true);
  dense_q7(hidden,
           AUTOROLE_SENSOR_EMBED_DIM,
           autorole_sensor_encoder_2_weight,
           autorole_sensor_encoder_2_bias,
           AUTOROLE_SENSOR_EMBED_DIM,
           encoded,
           true);
}

static void encode_message_slot(const MessageSlot& slot, int slot_index, int8_t* encoded) {
  int8_t input[kMessageInputDim];
  for (int d = 0; d < AUTOROLE_MESSAGE_DIM; ++d) input[d] = slot.payload[d];
  input[AUTOROLE_MESSAGE_DIM + 0] = slot.valid ? 127 : 0;
  input[AUTOROLE_MESSAGE_DIM + 1] = clamp_s8(static_cast<int32_t>(slot.age) * 8);
  input[AUTOROLE_MESSAGE_DIM + 2] = 127;
  input[AUTOROLE_MESSAGE_DIM + 3] = q7_fraction(slot_index + 1, AUTOROLE_MAX_NEIGHBORS);

  int8_t hidden[AUTOROLE_MSG_EMBED_DIM];
  dense_q7(input,
           kMessageInputDim,
           autorole_message_encoder_0_weight,
           autorole_message_encoder_0_bias,
           AUTOROLE_MSG_EMBED_DIM,
           hidden,
           true);
  dense_q7(hidden,
           AUTOROLE_MSG_EMBED_DIM,
           autorole_message_encoder_2_weight,
           autorole_message_encoder_2_bias,
           AUTOROLE_MSG_EMBED_DIM,
           encoded,
           true);
}

static void aggregate_mailbox(const Mailbox* mailbox, int8_t* aggregate) {
  int32_t sum[AUTOROLE_MSG_EMBED_DIM] = {};
  int8_t maxv[AUTOROLE_MSG_EMBED_DIM];
  for (int d = 0; d < AUTOROLE_MSG_EMBED_DIM; ++d) maxv[d] = -128;

  int degree = 0;
  for (int s = 0; s < AUTOROLE_MAX_NEIGHBORS; ++s) {
    if (!mailbox->slots[s].valid) continue;
    int8_t encoded[AUTOROLE_MSG_EMBED_DIM];
    encode_message_slot(mailbox->slots[s], s, encoded);
    degree++;
    for (int d = 0; d < AUTOROLE_MSG_EMBED_DIM; ++d) {
      sum[d] += encoded[d];
      if (encoded[d] > maxv[d]) maxv[d] = encoded[d];
    }
  }

  for (int d = 0; d < AUTOROLE_MSG_EMBED_DIM; ++d) {
    aggregate[d] = degree > 0 ? clamp_s8(sum[d] / degree) : 0;
    aggregate[AUTOROLE_MSG_EMBED_DIM + d] = degree > 0 ? maxv[d] : 0;
  }
  aggregate[AUTOROLE_MSG_EMBED_DIM * 2] = q7_fraction(degree, AUTOROLE_MAX_NEIGHBORS);
  aggregate[AUTOROLE_MSG_EMBED_DIM * 2 + 1] =
      clamp_s8(127 - aggregate[AUTOROLE_MSG_EMBED_DIM * 2]);
}

static void one_hot_role(Role role, int8_t* role_vec) {
  memset(role_vec, 0, AUTOROLE_ROLE_COUNT);
  int index = static_cast<int>(role);
  if (index >= 0 && index < AUTOROLE_ROLE_COUNT) role_vec[index] = 127;
}

}  // namespace

const char* autorole_kernel_name() {
#if AUTOROLE_USE_DIRECT_DSP
  return "direct_smlad_q7";
#elif AUTOROLE_USE_CMSIS_NN
  return "cmsis_s8_s32_tile";
#else
  return "scalar_q7";
#endif
}

int autorole_kernel_scratch_bytes() {
#if AUTOROLE_USE_CMSIS_NN
  return AUTOROLE_CMSIS_OUTPUT_TILE * static_cast<int>(sizeof(int32_t));
#else
  return 0;
#endif
}

void autorole_init(AutoRoleState* st) {
  memset(st, 0, sizeof(AutoRoleState));
  st->role = Role::SENTINEL;
  st->action = legacy_role_action(st->role);
}

void autorole_step(AutoRoleState* st, const int8_t* sensor, const uint8_t* sensor_mask, const Mailbox* mailbox) {
  int8_t sensor_encoded[AUTOROLE_SENSOR_EMBED_DIM];
  int8_t mailbox_aggregate[AUTOROLE_MSG_EMBED_DIM * 2 + 2];
  int8_t state_input[kStateInputDim];
  int8_t state_hidden[kStateHiddenDim];
  int8_t delta[AUTOROLE_HIDDEN_DIM];
  int8_t role_logits[AUTOROLE_ROLE_COUNT];
  int8_t role_vec[AUTOROLE_ROLE_COUNT];
  int8_t msg_input[kMsgHeadInputDim];

  encode_sensor(sensor, sensor_mask, sensor_encoded);
  aggregate_mailbox(mailbox, mailbox_aggregate);

  int offset = 0;
  for (int i = 0; i < AUTOROLE_HIDDEN_DIM; ++i) state_input[offset++] = st->hidden[i];
  for (int i = 0; i < AUTOROLE_SENSOR_EMBED_DIM; ++i) state_input[offset++] = sensor_encoded[i];
  for (int i = 0; i < AUTOROLE_MSG_EMBED_DIM * 2 + 2; ++i) state_input[offset++] = mailbox_aggregate[i];

  dense_q7(state_input,
           kStateInputDim,
           autorole_state_update_0_weight,
           autorole_state_update_0_bias,
           kStateHiddenDim,
           state_hidden,
           true);
  dense_q7(state_hidden,
           kStateHiddenDim,
           autorole_state_update_2_weight,
           autorole_state_update_2_bias,
           AUTOROLE_HIDDEN_DIM,
           delta,
           false);

  for (int i = 0; i < AUTOROLE_HIDDEN_DIM; ++i) {
    st->hidden[i] = clamp_s8(static_cast<int32_t>(st->hidden[i]) + delta[i]);
  }

  dense_q7(st->hidden,
           AUTOROLE_HIDDEN_DIM,
           autorole_role_head_weight,
           autorole_role_head_bias,
           AUTOROLE_ROLE_COUNT,
           role_logits,
           false);
  for (int i = 0; i < AUTOROLE_ROLE_COUNT; ++i) st->role_latent[i] = role_logits[i];
  st->action = decode_role_latent(st->role_latent, AUTOROLE_ROLE_COUNT);
  st->role = role_from_index(argmax_s8(role_logits, AUTOROLE_ROLE_COUNT));
  one_hot_role(st->role, role_vec);

  offset = 0;
  for (int i = 0; i < AUTOROLE_HIDDEN_DIM; ++i) msg_input[offset++] = st->hidden[i];
  for (int i = 0; i < AUTOROLE_ROLE_COUNT; ++i) msg_input[offset++] = role_vec[i];

  dense_q7(msg_input,
           kMsgHeadInputDim,
           autorole_msg_head_weight,
           autorole_msg_head_bias,
           AUTOROLE_MESSAGE_DIM,
           st->outgoing,
           false);
  dense_q7(st->hidden,
           AUTOROLE_HIDDEN_DIM,
           autorole_task_head_weight,
           autorole_task_head_bias,
           AUTOROLE_TASK_DIM,
           st->task_logits,
           false);
}
