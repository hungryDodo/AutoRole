#include "dense_q7.h"

#include "autorole_config.h"

#include <string.h>

#if AUTOROLE_USE_CMSIS_NN || AUTOROLE_USE_DIRECT_DSP
#include <arm_nnsupportfunctions.h>
#endif

static_assert(!(AUTOROLE_USE_CMSIS_NN && AUTOROLE_USE_DIRECT_DSP),
              "select either tiled CMSIS or direct DSP Q7, not both");
static_assert(AUTOROLE_CMSIS_MESSAGE_BATCH > 0,
              "CMSIS message batch must be positive");

namespace {

#if AUTOROLE_USE_CMSIS_NN
static_assert(AUTOROLE_CMSIS_OUTPUT_TILE > 0,
              "CMSIS-NN output tile must be positive");
// Message encoding can present several local rows to one CMSIS matrix call.
// Other dense layers use the first row of this same bounded accumulator.
static int32_t dense_accumulator[AUTOROLE_CMSIS_MESSAGE_BATCH *
                                 AUTOROLE_CMSIS_OUTPUT_TILE];
#endif

static int8_t clamp_s8(int32_t value) {
  if (value > 127) return 127;
  if (value < -128) return -128;
  return static_cast<int8_t>(value);
}

static int32_t round_shift_q7(int32_t value) {
  if (value >= 0) return (value + 64) >> 7;
  return -((-value + 64) >> 7);
}

#if AUTOROLE_USE_CMSIS_NN
static void finish_row(const int32_t* accumulators,
                       const int8_t* bias,
                       int output_base,
                       int output_count,
                       int8_t* output,
                       bool relu) {
  for (int index = 0; index < output_count; ++index) {
    const int output_index = output_base + index;
    int32_t accumulator = bias ? static_cast<int32_t>(bias[output_index]) * 128 : 0;
    accumulator += accumulators[index];
    int32_t value = round_shift_q7(accumulator);
    if (relu && value < 0) value = 0;
    output[output_index] = clamp_s8(value);
  }
}
#endif

#if !AUTOROLE_USE_CMSIS_NN && !AUTOROLE_USE_DIRECT_DSP
static void dense_q7_scalar(const int8_t* input,
                            int input_dim,
                            const int8_t* weight,
                            const int8_t* bias,
                            int output_dim,
                            int8_t* output,
                            bool relu) {
  for (int output_index = 0; output_index < output_dim; ++output_index) {
    int32_t accumulator = bias ? static_cast<int32_t>(bias[output_index]) * 128 : 0;
    const int8_t* row = weight + output_index * input_dim;
    for (int input_index = 0; input_index < input_dim; ++input_index) {
      accumulator += static_cast<int32_t>(input[input_index]) * row[input_index];
    }
    int32_t value = round_shift_q7(accumulator);
    if (relu && value < 0) value = 0;
    output[output_index] = clamp_s8(value);
  }
}
#endif

#if AUTOROLE_USE_DIRECT_DSP
static void dense_q7_direct(const int8_t* input,
                            int input_dim,
                            const int8_t* weight,
                            const int8_t* bias,
                            int output_dim,
                            int8_t* output,
                            bool relu) {
  for (int output_index = 0; output_index < output_dim; ++output_index) {
    int32_t accumulator = bias ? static_cast<int32_t>(bias[output_index]) * 128 : 0;
    const int8_t* input_ptr = input;
    const int8_t* weight_ptr = weight + output_index * input_dim;
    int blocks = input_dim / 4;
    while (blocks-- > 0) {
      int32_t input_0;
      int32_t input_1;
      int32_t weight_0;
      int32_t weight_1;
      read_and_pad(input_ptr, &input_0, &input_1);
      read_and_pad(weight_ptr, &weight_0, &weight_1);
      accumulator = SMLAD(input_0, weight_0, accumulator);
      accumulator = SMLAD(input_1, weight_1, accumulator);
      input_ptr += 4;
      weight_ptr += 4;
    }
    for (int input_index = (input_dim / 4) * 4; input_index < input_dim;
         ++input_index) {
      accumulator += static_cast<int32_t>(input[input_index]) *
                     weight[output_index * input_dim + input_index];
    }
    int32_t value = round_shift_q7(accumulator);
    if (relu && value < 0) value = 0;
    output[output_index] = clamp_s8(value);
  }
}
#endif

}  // namespace

void autorole_dense_q7_rows(const int8_t* input,
                            int row_count,
                            int input_dim,
                            const int8_t* weight,
                            const int8_t* bias,
                            int output_dim,
                            int8_t* output,
                            bool relu) {
#if AUTOROLE_USE_CMSIS_NN
  for (int output_base = 0; output_base < output_dim;
       output_base += AUTOROLE_CMSIS_OUTPUT_TILE) {
    const int remaining = output_dim - output_base;
    const int tile_rows = remaining < AUTOROLE_CMSIS_OUTPUT_TILE
                              ? remaining
                              : AUTOROLE_CMSIS_OUTPUT_TILE;
    memset(dense_accumulator,
           0,
           static_cast<size_t>(row_count * tile_rows) * sizeof(int32_t));
    (void)arm_nn_mat_mult_nt_t_s8_s32(input,
                                      weight + output_base * input_dim,
                                      dense_accumulator,
                                      row_count,
                                      input_dim,
                                      tile_rows,
                                      0,
                                      1);
    for (int row = 0; row < row_count; ++row) {
      finish_row(dense_accumulator + row * tile_rows,
                 bias,
                 output_base,
                 tile_rows,
                 output + row * output_dim,
                 relu);
    }
  }
#else
  for (int row = 0; row < row_count; ++row) {
#if AUTOROLE_USE_DIRECT_DSP
    dense_q7_direct(input + row * input_dim,
                    input_dim,
                    weight,
                    bias,
                    output_dim,
                    output + row * output_dim,
                    relu);
#else
    dense_q7_scalar(input + row * input_dim,
                    input_dim,
                    weight,
                    bias,
                    output_dim,
                    output + row * output_dim,
                    relu);
#endif
  }
#endif
}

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
  return AUTOROLE_CMSIS_MESSAGE_BATCH * AUTOROLE_CMSIS_OUTPUT_TILE *
         static_cast<int>(sizeof(int32_t));
#else
  return 0;
#endif
}
